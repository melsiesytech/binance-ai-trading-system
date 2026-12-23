"""GateInputs from a schema-3 report and the trial registry (validate and promotion)."""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.research import ParityCheck, ResearchTrial
from trading_system.evidence.gate import load_gate
from trading_system.evidence.inputs import (
    LEGACY_REPORT,
    ReportRefused,
    candidate_daily_r,
    daily_csv,
    gate_inputs_from,
    has_live,
    latest_parity,
    perturbations,
    read_daily,
    report_spec_hash,
    window_bounds,
)
from trading_system.evidence.trials import spec_hash
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
CFG = load_gate(ROOT / "config/intelligence/gate.yaml")
RISK_DD = Decimal("0.05")
T0 = datetime(2026, 12, 12, tzinfo=UTC)
H = "c" * 64
PARAMS = {"a": 10.0, "b": 4.0}
PAIRS = ["BTC/USDT"]  # the parity checks below are over exactly this allowlist
SIZE = float(CFG.robustness.perturbation)


def _rows(n: int, start: datetime) -> list[dict[str, Any]]:
    return [
        {
            "pair": f"P{i % 4}/USDT",
            "closed": (start + timedelta(days=3 * i, hours=5)).isoformat(),
            "r": -1.0 if i % 3 == 2 else 2.0,
        }
        for i in range(n)
    ]


def _report(**over: Any) -> dict[str, Any]:
    base = _rows(40, datetime(2024, 1, 1, tzinfo=UTC))
    return {
        "schema": 3,
        "strategy": "trend-pullback",
        "version": "1.0.0",
        "config_hash": H,
        "code_hash": H,
        "in_sample": "20240101-20240601",
        "trades_r": {"base": base, "stressed": base, "holdout_stressed": None},
        "missing_r_share": 0.025,
        "daily_r_sha256": "d" * 64,
        "perturbations": [
            {"params": p, "bound": None if i == 1 else 0.2}
            for i, p in enumerate(perturbations(PARAMS, SIZE))
        ],
        "one_slot": {"max_drawdown": 0.01, "typical_year_drawdown": 0.008, "trades": 40},
        "windows": [{"expectancy_r": 99.0}],  # old field: never read
    } | over


def _sqlite(tmp_path: Path) -> str:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    return url


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    engine = make_engine(_sqlite(tmp_path))
    yield Ledger(engine)
    engine.dispose()


def _series(seed: int) -> pd.Series:
    index = pd.date_range("2023-12-01", periods=150, freq="D", tz="UTC")
    steps = pd.Series(range(150), index=index, dtype=float)
    return steps * seed % 7 - 3.0


def _trial(
    ledger: Ledger,
    tmp_path: Path,
    name: str,
    *,
    family: str = "trend-pullback",
    series: pd.Series | None = None,
    sha: str | None = None,
    selecting: bool = True,
    engine: str = "freqtrade",
) -> ResearchTrial:
    path, digest = None, None
    if series is not None:
        file = tmp_path / f"{name}.csv"
        file.write_bytes(daily_csv(series))
        path, digest = str(file), sha or hashlib.sha256(file.read_bytes()).hexdigest()
    return ledger.record(
        ResearchTrial(
            recorded_at=T0,
            spec_hash=spec_hash(name, "1.0.0", H, H),
            strategy_key="trend-pullback",
            version="1.0.0",
            config_hash=H,
            family=family,
            data_from=T0 - timedelta(days=300),
            data_to=T0,
            engine=engine,  # type: ignore[arg-type]
            selecting=selecting,
            metrics={},
            daily_r_path=path,
            daily_r_sha256=digest,
        )
    )


@pytest.mark.parametrize("report", [{"strategy": "x"}, {"schema": 2, "strategy": "x"}])
def test_legacy_report_is_refused(report: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"predates the current gate \(schema 3\)"):
        gate_inputs_from(
            report,
            None,  # type: ignore[arg-type]
            CFG,
            RISK_DD,
            params=PARAMS,
            allowlist=PAIRS,
        )
    assert LEGACY_REPORT == "report predates the current gate (schema 3): run validate again"


def test_inputs_come_from_the_raw_report(ledger: Ledger) -> None:
    report = _report(in_sample="20240101-20240701")
    inputs = gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS)
    candidate = report_spec_hash(report)
    assert inputs.candidate == candidate == spec_hash("trend-pullback", "1.0.0", H, H)
    assert len(inputs.in_sample) == 40 and inputs.in_sample[0].r == 2.0
    assert inputs.holdout_stressed is None
    # windows recomputed from the base trades over the in-sample range (3-month windows)
    rs = [t.r for t in inputs.in_sample]
    first = [t.r for t in inputs.in_sample if t.closed < datetime(2024, 4, 1, tzinfo=UTC)]
    second = rs[len(first) :]
    assert inputs.windows_r == [
        pytest.approx(sum(first) / len(first)),
        pytest.approx(sum(second) / len(second)),
    ]
    assert inputs.perturbation_bounds[0] == 0.2 and math.isnan(inputs.perturbation_bounds[1])
    assert inputs.one_slot.max_drawdown == 0.01
    assert inputs.one_slot.typical_year_drawdown == 0.008
    assert inputs.one_slot.trades == inputs.in_sample
    assert inputs.baseline is None and inputs.missing_r_share == 0.025
    assert list(inputs.all_selecting_daily.columns) == [candidate]
    assert inputs.family_size == 1 and inputs.extra_independent_trials == 0
    own = candidate_daily_r(report)
    assert own.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert own.index[-1] == pd.Timestamp("2024-06-30", tz="UTC")
    assert own.sum() == pytest.approx(sum(t.r for t in inputs.in_sample))


def test_selecting_trials_become_columns_or_extra_trials(ledger: Ledger, tmp_path: Path) -> None:
    same_family = _trial(ledger, tmp_path, "s1", series=_series(3))
    other_family = _trial(ledger, tmp_path, "s2", family="vol-breakout", series=_series(5))
    _trial(ledger, tmp_path, "legacy", engine="imported")  # no series
    _trial(ledger, tmp_path, "tampered", series=_series(2), sha="e" * 64)
    _trial(ledger, tmp_path, "moved", series=_series(4))
    (tmp_path / "moved.csv").unlink()
    _trial(ledger, tmp_path, "not-selecting", series=_series(6), selecting=False)
    report = _report()
    inputs = gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS)
    candidate = report_spec_hash(report)
    every = inputs.all_selecting_daily
    assert set(every.columns) == {candidate, str(same_family.id), str(other_family.id)}
    assert set(inputs.family_daily.columns) == {candidate, str(same_family.id)}
    assert inputs.family_size == 2
    assert inputs.extra_independent_trials == 3  # legacy, tampered, moved
    # one common daily index, zero-filled
    assert every.index[0] == pd.Timestamp("2023-12-01", tz="UTC")
    assert not every.isna().any().any()
    assert every.loc[pd.Timestamp("2023-12-01", tz="UTC"), candidate] == 0.0
    assert every[str(same_family.id)].sum() == pytest.approx(_series(3).sum())


def test_the_runs_own_trial_is_the_candidate_column(ledger: Ledger, tmp_path: Path) -> None:
    report = _report()
    own = candidate_daily_r(report)
    file = tmp_path / "own.csv"
    file.write_bytes(daily_csv(own))
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    ledger.record(
        ResearchTrial(
            recorded_at=T0,
            spec_hash=report_spec_hash(report),
            strategy_key="trend-pullback",
            version="1.0.0",
            config_hash=H,
            family="trend-pullback",
            data_from=T0 - timedelta(days=300),
            data_to=T0,
            engine="freqtrade",
            selecting=True,
            metrics={},
            daily_r_path=str(file),
            daily_r_sha256=sha,
        )
    )
    inputs = gate_inputs_from(
        _report(daily_r_sha256=sha), ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS
    )
    assert list(inputs.all_selecting_daily.columns) == [report_spec_hash(report)]
    assert inputs.extra_independent_trials == 0


def test_daily_csv_round_trips_exactly(tmp_path: Path) -> None:
    series = _series(3) / 7.0
    file = tmp_path / "d.csv"
    file.write_bytes(daily_csv(series))
    back = read_daily(str(file), hashlib.sha256(file.read_bytes()).hexdigest())
    assert back is not None
    pd.testing.assert_series_equal(back, series, check_freq=False, check_names=False)
    assert read_daily(str(file), "0" * 64) is None
    assert read_daily(None, None) is None
    file.write_text("day,r\n2024-01-01,1.0\n")
    assert read_daily(str(file), hashlib.sha256(file.read_bytes()).hexdigest()) is None


@pytest.mark.parametrize("status", [StrategyStatus.PAPER, StrategyStatus.VALIDATED])
def test_live_strategy_raises_phase_11(ledger: Ledger, status: StrategyStatus) -> None:
    item = load_registry(ROOT / "config/strategies")["range-reversion"]
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
    row = item.definition.model_copy(
        update={"recorded_at": T0, "config_version_id": cv.id, "status": status}
    )
    ledger.record(row)
    with pytest.raises(NotImplementedError, match="D-44"):
        gate_inputs_from(_report(), ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS)
    assert has_live(ledger)
    # validate (never promotion) may build in-sample inputs while the comparison is pending
    pending = gate_inputs_from(
        _report(),
        ledger,
        CFG,
        RISK_DD,
        params=PARAMS,
        allowlist=PAIRS,
        system_comparison_pending=True,
    )
    assert pending.baseline is None
    # a later non-live row of that strategy lifts it
    ledger.record(
        row.model_copy(
            update={
                "id": uuid.uuid4(),
                "recorded_at": T0 + timedelta(seconds=1),
                "status": StrategyStatus.SUSPENDED,
            }
        )
    )
    assert (
        gate_inputs_from(_report(), ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS).baseline
        is None
    )
    assert not has_live(ledger)


@pytest.mark.parametrize("field", ["max_drawdown", "typical_year_drawdown"])
@pytest.mark.parametrize("dd", [-0.01, float("nan")])
def test_one_slot_drawdown_must_be_a_positive_fraction(
    ledger: Ledger, dd: float, field: str
) -> None:
    slot = {"max_drawdown": 0.01, "typical_year_drawdown": 0.01, "trades": 1} | {field: dd}
    with pytest.raises(ValueError, match="positive fraction"):
        gate_inputs_from(
            _report(one_slot=slot),
            ledger,
            CFG,
            RISK_DD,
            params=PARAMS,
            allowlist=PAIRS,
        )


def test_naive_close_time_is_rejected(ledger: Ledger) -> None:
    rows = [{"pair": "P/USDT", "closed": "2024-01-02T00:00:00", "r": 1.0}]
    raw = {"base": rows, "stressed": rows, "holdout_stressed": None}
    with pytest.raises(ValueError, match="timezone"):
        gate_inputs_from(
            _report(trades_r=raw), ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS
        )


def test_windows_follow_the_gate_window_months(ledger: Ledger) -> None:
    one_month = CFG.model_copy(
        update={"robustness": CFG.robustness.model_copy(update={"window_months": 1})}
    )
    inputs = gate_inputs_from(_report(), ledger, one_month, RISK_DD, params=PARAMS, allowlist=PAIRS)
    assert len(inputs.windows_r) == 5  # 2024-01 .. 2024-05


def test_leftover_days_join_the_window_before_them() -> None:
    def at(*day: int) -> datetime:
        return datetime(*day, tzinfo=UTC)  # type: ignore[misc, arg-type]

    q1, q2 = (at(2024, 1, 1), at(2024, 4, 1)), (at(2024, 4, 1), at(2024, 7, 1))
    assert window_bounds(q1[0], q2[1], 3) == [q1, q2]
    for end in (at(2024, 7, 4), at(2024, 9, 30)):  # three days, and one day short of a quarter
        assert window_bounds(q1[0], end, 3) == [q1, (q2[0], end)]
    assert window_bounds(q1[0], at(2024, 10, 1), 3) == [q1, q2, (q2[1], at(2024, 10, 1))]
    assert window_bounds(q1[0], at(2024, 2, 1), 3) == [(q1[0], at(2024, 2, 1))]  # under one
    assert window_bounds(q1[0], q1[0], 3) == []


def test_empty_window_is_none(ledger: Ledger) -> None:
    rows = [{"pair": "P/USDT", "closed": "2024-01-05T00:00:00+00:00", "r": 1.0}]
    raw = {"base": rows, "stressed": rows, "holdout_stressed": None}
    inputs = gate_inputs_from(
        _report(trades_r=raw, in_sample="20240101-20240701"),
        ledger,
        CFG,
        RISK_DD,
        params=PARAMS,
        allowlist=PAIRS,
    )
    assert inputs.windows_r == [1.0, None]


@pytest.mark.parametrize("which", ["base", "stressed"])
@pytest.mark.parametrize("closed", ["2023-12-31T23:00:00+00:00", "2024-06-01T00:00:00+00:00"])
def test_in_sample_trades_outside_the_range_are_refused(
    ledger: Ledger, which: str, closed: str
) -> None:
    report = _report()
    report["trades_r"] = dict(report["trades_r"])
    report["trades_r"][which] = [
        *report["trades_r"][which],
        {"pair": "P/USDT", "closed": closed, "r": 1.0},
    ]
    with pytest.raises(ReportRefused, match="outside the in-sample range"):
        gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS)


@pytest.mark.parametrize(
    "rows",
    [
        [],  # empty: all([]) would pass the robustness check
        "truncated",
        "duplicated",
        "other values",
    ],
)
def test_perturbations_must_be_exactly_the_expected_set(ledger: Ledger, rows: Any) -> None:
    expected = [{"params": p, "bound": 0.2} for p in perturbations(PARAMS, SIZE)]
    if rows == "truncated":
        rows = expected[:-1]
    elif rows == "duplicated":
        rows = [*expected[:-1], expected[0]]
    elif rows == "other values":
        rows = [*expected[:-1], {"params": {"a": 1.0, "b": 1.0}, "bound": 0.2}]
    with pytest.raises(ReportRefused, match="perturbations"):
        gate_inputs_from(
            _report(perturbations=rows), ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS
        )
    # the same report for other strategy parameters is refused too
    with pytest.raises(ReportRefused, match="perturbations"):
        gate_inputs_from(
            _report(), ledger, CFG, RISK_DD, params={"a": 11.0, "b": 4.0}, allowlist=PAIRS
        )


def test_reordered_perturbations_are_accepted(ledger: Ledger) -> None:
    rows = [{"params": p, "bound": 0.2} for p in reversed(perturbations(PARAMS, SIZE))]
    inputs = gate_inputs_from(
        _report(perturbations=rows), ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS
    )
    assert len(inputs.perturbation_bounds) == 2 * 2 + 1 * 4


def test_a_strategy_without_parameters_is_refused(ledger: Ledger) -> None:
    with pytest.raises(ReportRefused, match="no parameters"):
        gate_inputs_from(
            _report(perturbations=[]), ledger, CFG, RISK_DD, params={}, allowlist=PAIRS
        )


def _parity_check(ledger: Ledger, spec: str, *, at: datetime = T0, **metrics: Any) -> ParityCheck:
    base: dict[str, Any] = {
        "screener_trades": 40,
        "freqtrade_trades": 41,
        "matched": 39,
        "match_share": 39 / 41,
        "expectancy_screener_r": 0.30,
        "expectancy_freqtrade_r": 0.28,
        "expectancy_diff_r": 0.02,
        "thresholds": {
            "min_trade_match": "0.95",
            "max_expectancy_diff_r": "0.05",
            "min_trades": 30,
        },
        "pairs": ["BTC/USDT"],
        "screener_version": "x",
        "freqtrade_version": "2026.11",
    }
    return ledger.record(
        ParityCheck(
            recorded_at=at,
            spec_hash=spec,
            strategy_key="trend-pullback",
            version="1.0.0",
            data_from=T0 - timedelta(days=100),
            data_to=T0 - timedelta(days=1),
            passed=True,  # the stored flag is never trusted
            metrics=base | metrics,
            report_path="/nowhere/p.json",
            report_sha256="e" * 64,
        )
    )


def test_latest_parity_matches_exact_spec_hash(ledger: Ledger) -> None:
    spec = report_spec_hash(_report())
    assert latest_parity(ledger, spec) is None
    _parity_check(ledger, spec_hash("other", "1.0.0", H, "d" * 64))  # another code hash
    assert latest_parity(ledger, spec) is None
    _parity_check(ledger, spec)
    got = latest_parity(ledger, spec)
    assert got is not None
    assert (got.screener_trades, got.freqtrade_trades, got.matched) == (40, 41, 39)
    assert got.match_share == 39 / 41 and got.expectancy_diff_r == 0.02
    assert got.expectancy_screener_r == 0.30 and got.expectancy_freqtrade_r == 0.28
    assert got.unmatched_screener == [] and got.unmatched_freqtrade == []


def test_latest_parity_takes_the_newest_check(ledger: Ledger) -> None:
    spec = report_spec_hash(_report())
    _parity_check(ledger, spec, at=T0, matched=10)
    _parity_check(ledger, spec, at=T0 + timedelta(hours=1), matched=20)
    got = latest_parity(ledger, spec)
    assert got is not None and got.matched == 20


def test_latest_parity_recomputes_the_match_share(ledger: Ledger) -> None:
    spec = report_spec_hash(_report())
    _parity_check(ledger, spec, matched=10, match_share=1.0)  # the stored share is not read
    got = latest_parity(ledger, spec)
    assert got is not None and got.match_share == 10 / 41
    _parity_check(ledger, spec, at=T0 + timedelta(hours=1), screener_trades=0,
                  freqtrade_trades=0, matched=0, match_share=1.0)  # fmt: skip
    got = latest_parity(ledger, spec)
    assert got is not None and got.match_share == 0.0
    _parity_check(ledger, spec, at=T0 + timedelta(hours=2), match_share="garbage")
    got = latest_parity(ledger, spec)
    assert got is not None and got.match_share == 39 / 41


@pytest.mark.parametrize("matched", [41, 100])
def test_latest_parity_refuses_more_matches_than_the_smaller_side(
    ledger: Ledger, matched: int
) -> None:
    spec = report_spec_hash(_report())
    _parity_check(ledger, spec, matched=matched)  # 40 screener trades, 41 Freqtrade trades
    with pytest.raises(ValueError, match="matched"):
        latest_parity(ledger, spec)


def test_latest_parity_of_a_refused_check_is_none(ledger: Ledger) -> None:
    spec = report_spec_hash(_report())
    ledger.record(
        ParityCheck(
            recorded_at=T0,
            spec_hash=spec,
            strategy_key="trend-pullback",
            version="1.0.0",
            data_from=T0 - timedelta(days=100),
            data_to=T0 - timedelta(days=1),
            passed=False,
            metrics={"reason": "not confirmable"},
            report_path="/nowhere/p.json",
            report_sha256="e" * 64,
        )
    )
    assert latest_parity(ledger, spec) is None


def test_gate_inputs_carry_the_latest_parity(ledger: Ledger) -> None:
    report = _report()
    assert (
        gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS).parity
        is None
    )
    _parity_check(ledger, report_spec_hash(report))
    parity = gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=PAIRS).parity
    assert parity is not None and parity.matched == 39


def test_gate_inputs_judge_only_the_full_allowlist_parity(ledger: Ledger) -> None:
    """Final review F4: the gate's parity item is the newest check over exactly the full
    allowlist; a newer narrowed check is ignored, and an unknown allowlist judges none."""
    report = _report()
    spec = report_spec_hash(report)
    _parity_check(ledger, spec, pairs=["BTC/USDT", "ETH/USDT"])  # the full allowlist
    _parity_check(ledger, spec, at=T0 + timedelta(hours=1), matched=20)  # narrowed, newer
    full = ["ETH/USDT", "BTC/USDT"]
    parity = gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=full).parity
    assert parity is not None and parity.matched == 39
    unknown = gate_inputs_from(report, ledger, CFG, RISK_DD, params=PARAMS, allowlist=None)
    assert unknown.parity is None

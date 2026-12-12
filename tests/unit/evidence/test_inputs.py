"""GateInputs from a schema-2 report and the trial registry (validate and promotion)."""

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
from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import load_gate
from trading_system.evidence.inputs import (
    LEGACY_REPORT,
    candidate_daily_r,
    daily_csv,
    gate_inputs_from,
    read_daily,
    report_spec_hash,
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
        "schema": 2,
        "strategy": "trend-pullback",
        "version": "1.0.0",
        "config_hash": H,
        "code_hash": H,
        "in_sample": "20240101-20240601",
        "trades_r": {"base": base, "stressed": base, "holdout_stressed": None},
        "missing_r_share": 0.025,
        "daily_r_sha256": "d" * 64,
        "perturbations": [
            {"params": {"a": 1.0}, "bound": 0.2},
            {"params": {"a": 2.0}, "bound": None},
        ],
        "one_slot": {"max_drawdown": 0.01, "trades": 40},
        "windows": [{"expectancy_r": 0.5}, {"expectancy_r": None}],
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


def test_legacy_report_is_refused() -> None:
    with pytest.raises(ValueError, match=r"report predates the Phase 8 gate \(schema 1\)"):
        gate_inputs_from({"strategy": "x"}, None, CFG, RISK_DD)  # type: ignore[arg-type]
    assert LEGACY_REPORT == "report predates the Phase 8 gate (schema 1)"


def test_inputs_come_from_the_raw_report(ledger: Ledger) -> None:
    report = _report()
    inputs = gate_inputs_from(report, ledger, CFG, RISK_DD)
    candidate = report_spec_hash(report)
    assert inputs.candidate == candidate == spec_hash("trend-pullback", "1.0.0", H, H)
    assert len(inputs.in_sample) == 40 and inputs.in_sample[0].r == 2.0
    assert inputs.holdout_stressed is None
    assert inputs.windows_r == [0.5, None]
    assert inputs.perturbation_bounds[0] == 0.2 and math.isnan(inputs.perturbation_bounds[1])
    assert inputs.one_slot.max_drawdown == 0.01 and inputs.one_slot.trades == inputs.in_sample
    assert inputs.baseline is None and inputs.missing_r_share == 0.025
    assert list(inputs.all_selecting_daily.columns) == [candidate]
    assert inputs.family_size == 1 and inputs.extra_independent_trials == 0
    own = candidate_daily_r(report)
    assert own.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert own.index[-1] == pd.Timestamp("2024-05-31", tz="UTC")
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
    inputs = gate_inputs_from(report, ledger, CFG, RISK_DD)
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
    inputs = gate_inputs_from(_report(daily_r_sha256=sha), ledger, CFG, RISK_DD)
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


def test_validated_strategy_raises_phase_11(ledger: Ledger) -> None:
    item = load_registry(ROOT / "config/strategies")["range-reversion"]
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
    row = item.definition.model_copy(
        update={"recorded_at": T0, "config_version_id": cv.id, "status": StrategyStatus.VALIDATED}
    )
    ledger.record(row)
    with pytest.raises(NotImplementedError, match="Phase 11"):
        gate_inputs_from(_report(), ledger, CFG, RISK_DD)
    # a later non-VALIDATED row of that strategy lifts it
    ledger.record(
        row.model_copy(
            update={
                "id": uuid.uuid4(),
                "recorded_at": T0 + timedelta(seconds=1),
                "status": StrategyStatus.SUSPENDED,
            }
        )
    )
    assert gate_inputs_from(_report(), ledger, CFG, RISK_DD).baseline is None


@pytest.mark.parametrize("dd", [-0.01, float("nan")])
def test_one_slot_drawdown_must_be_a_positive_fraction(ledger: Ledger, dd: float) -> None:
    with pytest.raises(ValueError, match="positive fraction"):
        gate_inputs_from(_report(one_slot={"max_drawdown": dd, "trades": 1}), ledger, CFG, RISK_DD)


def test_naive_close_time_is_rejected(ledger: Ledger) -> None:
    rows = [{"pair": "P/USDT", "closed": "2024-01-02T00:00:00", "r": 1.0}]
    raw = {"base": rows, "stressed": rows, "holdout_stressed": None}
    with pytest.raises(ValueError, match="timezone"):
        gate_inputs_from(_report(trades_r=raw), ledger, CFG, RISK_DD)

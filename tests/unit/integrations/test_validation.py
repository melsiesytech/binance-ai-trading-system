from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import shutil
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from trading_system.domain.enums import RegimeLabel
from trading_system.domain.research import HoldoutAccess, ResearchTrial
from trading_system.evidence.gate import GateConfig, load_gate
from trading_system.evidence.inputs import gate_inputs_from, trades_r
from trading_system.evidence.regime_cells import cell_trades
from trading_system.evidence.stats import TradeR, expectancy_lower_bound
from trading_system.evidence.trials import spec_hash
from trading_system.integrations.freqtrade import validation as v
from trading_system.intelligence.selection import Candidate, load_evidence, rank
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.grammar.model import family_key, library
from trading_system.strategies.registry import load_registry, with_params

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def tr(
    day: int,
    profit: float,
    regime: str = "TREND_UP",
    risk: float = 0.25,
    hours: float = 10.0,
    stake: float = 20.0,
) -> v.TradeResult:
    opened = T0 + timedelta(days=day)
    return v.TradeResult(
        pair="BTC/USDT",
        strategy_key="trend-pullback",
        regime=regime,
        opened=opened,
        closed=opened + timedelta(hours=hours),
        profit_abs=profit,
        stake=stake,
        fees=0.04,
        risk_usdt=risk,
        exit_reason="target" if profit > 0 else "stop_loss",
    )


TRADES = [tr(1, 0.5), tr(5, -0.25), tr(40, 0.5, "BREAKOUT"), tr(45, -0.25), tr(70, 0.3)]
END = T0 + timedelta(days=90)


def test_metrics_has_every_required_field() -> None:
    m = v.compute_metrics(
        TRADES, 100.0, T0, END, btc=(60000.0, 66000.0), rejected=Counter({"SPREAD": 3})
    )
    for key in v.REQUIRED_METRICS:
        assert key in m, key
    assert m["trades"] == 5
    assert m["net_return"] == pytest.approx(0.008)
    assert m["profit_factor"] == pytest.approx(1.3 / 0.5)
    assert m["expectancy_usdt"] == pytest.approx(0.16)
    assert m["expectancy_r"] == pytest.approx((2 - 1 + 2 - 1 + 1.2) / 5)
    assert m["win_loss"]["wins"] == 3 and m["win_loss"]["losses"] == 2
    assert m["max_drawdown"] == pytest.approx(0.25 / 100.5)
    assert m["benchmarks"] == {"cash": 0.0, "buy_and_hold_btc": pytest.approx(0.1)}
    assert m["rejected_by_check"] == {"SPREAD": 3}
    assert m["per_regime"]["BREAKOUT"]["trades"] == 1
    assert m["max_trade_share"] == pytest.approx(0.5 / 0.8)  # of net profit
    assert m["share_positive_months"] == pytest.approx(1.0)
    mc = m["monte_carlo_drawdown"]
    assert mc["p50"] <= mc["p95"] <= mc["p99"]
    assert m["avg_duration_hours"] == pytest.approx(10.0)
    assert m["exposure"] == pytest.approx(50 / (90 * 24))


def test_metrics_without_trades() -> None:
    m = v.compute_metrics([], 100.0, T0, END, btc=None, rejected=Counter())
    assert m["trades"] == 0 and m["profit_factor"] is None and m["expectancy_r"] is None
    assert m["benchmarks"]["buy_and_hold_btc"] is None


def test_slippage_only_makes_things_worse() -> None:
    worse = v.apply_slippage(TRADES, 0.0015)
    assert all(w.profit_abs < t.profit_abs for w, t in zip(worse, TRADES, strict=True))
    assert worse[0].profit_abs == pytest.approx(0.5 - 2 * 0.0015 * 20.0)
    assert worse[0].slippage == pytest.approx(2 * 0.0015 * 20.0)
    assert v.compute_metrics(worse, 100.0, T0, END, None, Counter())["slippage"] > 0


def test_windows_split_by_calendar_quarter_length() -> None:
    w = v.windows(TRADES, T0, END, months=1)
    assert [x["trades"] for x in w] == [2, 2, 1]
    assert w[0]["start"] == T0.isoformat()


def test_gate_is_provisional_and_checks_each_threshold() -> None:
    base = v.compute_metrics(TRADES, 100.0, T0, END, btc=None, rejected=Counter())
    checks = v.gate(base, base, v.windows(TRADES, T0, END, months=1))
    names = {c["check"] for c in checks}
    assert names == {
        "profit_factor_stressed",
        "max_drawdown",
        "min_trades",
        "positive_periods",
        "max_trade_share",
    }
    assert all(c["status"] == "provisional, owner to approve" for c in checks)
    assert {c["check"]: c["passed"] for c in checks}["min_trades"] is False  # 5 < 50


def test_evidence_round_trips_into_rank(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    v.write_evidence(path, TRADES, basis="in-sample")
    ev = load_evidence(path)
    assert ev.lookup("trend-pullback", RegimeLabel.TREND_UP) is not None
    c = Candidate(
        pair="BTC/USDT",
        strategy_key="trend-pullback",
        regime=RegimeLabel.TREND_UP,
        regime_confidence=1.0,
        quote_vol_24h=1e9,
        entry_price=100.0,
        stop=98.0,
        min_quote_volume_24h=5e6,
    )
    (r,) = rank([c], ev, research=False)
    assert r.basis == "evidence" and r.components["expected_edge"] > 0
    # merging keeps other strategies' entries and replaces this one's
    other = dataclasses.replace(tr(1, 1.0, regime="RANGE"), strategy_key="range-reversion")
    v.write_evidence(path, [other], basis="in-sample")
    data = json.loads(path.read_text())
    assert {e["strategy_key"] for e in data["entries"]} == {"trend-pullback", "range-reversion"}


def test_cli_fails_closed_without_a_ledger(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trading_system.__main__ import main
    from trading_system.config import settings

    def broken(**_: object) -> None:
        raise settings.ConfigurationError("no database")

    monkeypatch.setattr(settings, "load_app_settings", broken)
    args = ["validate", "--strategy", "trend-pullback", "--datadir", "x", "--end", "20260101"]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"] == "ledger unavailable: ConfigurationError"


def test_cli_reports_a_missing_or_invalid_gate_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trading_system.__main__ import main

    cfg = tmp_path / "config"
    shutil.copytree(v._config_dir() / "strategies", cfg / "strategies")
    monkeypatch.setattr(v, "_config_dir", lambda: cfg)
    args = ["validate", "--strategy", "trend-pullback", "--datadir", "x", "--end", "20260101"]
    assert main(args) == 1  # missing file
    assert "gate.yaml" in json.loads(capsys.readouterr().out)["error"]
    (cfg / "intelligence").mkdir()
    (cfg / "intelligence" / "gate.yaml").write_text("holdout: [not, a, mapping]\n")
    assert main(args) == 1  # invalid file
    assert "gate.yaml" in json.loads(capsys.readouterr().out)["error"]


def test_markdown_states_the_disclaimer() -> None:
    m = v.compute_metrics(TRADES, 100.0, T0, END, btc=None, rejected=Counter())
    md = v.render_markdown(
        {
            "strategy": "trend-pullback",
            "version": "1.0.0",
            "base": m,
            "stressed": m,
            "gate": v.gate(m, m, []),
            "windows": [],
            "sensitivity": [],
            "holdout": None,
            "generated_at": "x",
            "fundamentals": {"macro": "partly covered (2026-01-01 to 2027-12-31)"},
        }
    )
    assert "not evidence of future profit" in md
    assert "| macro | partly covered (2026-01-01 to 2027-12-31) |" in md
    assert "provisional, owner to approve" in md


def test_cli_refuses_an_unknown_strategy(capsys: pytest.CaptureFixture[str]) -> None:
    from trading_system.__main__ import main

    assert main(["validate", "--strategy", "grid-x", "--datadir", "x", "--end", "20260101"]) == 1
    assert "unknown strategy" in json.loads(capsys.readouterr().out)["error"]


def test_daily_ratios_work_when_data_starts_mid_day() -> None:
    start = T0 + timedelta(hours=14)
    m = v.compute_metrics(TRADES, 100.0, start, END + timedelta(hours=14), None, Counter())
    assert m["sharpe"] is not None and m["sortino"] is not None


def test_run_without_a_research_ledger_fails_loudly() -> None:
    with pytest.raises(RuntimeError):
        v.require_ledger(None)


def test_evidence_skips_trades_without_a_regime(tmp_path: Path) -> None:
    unknown = dataclasses.replace(tr(1, 0.5), regime="UNKNOWN")
    ev = v.write_evidence(tmp_path / "e.json", [unknown, tr(2, 0.5)], basis="in-sample")
    assert [e.regime.value for e in ev.entries] == ["TREND_UP"]


# --- Phase 8: schema-2 report, trial registry, gate v2 ---------------------------------------

NOW = datetime(2026, 12, 12, 15, 30, tzinfo=UTC)
DATA_END = datetime(2026, 12, 12, tzinfo=UTC)
FIRST = datetime(2024, 1, 1, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[3]


def _sqlite(tmp_path: Path) -> str:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    return url


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    engine = make_engine(_sqlite(tmp_path))
    yield Ledger(engine)
    engine.dispose()


@pytest.fixture
def gate_cfg() -> GateConfig:
    return load_gate(ROOT / "config" / "intelligence" / "gate.yaml")


def _sample_trades(lo: datetime, n: int) -> list[v.TradeResult]:
    """Weekly trades over four pairs; the last one has no recorded risk (no R)."""
    out = []
    for i in range(n):
        opened = lo + timedelta(days=7 * i + 1)
        out.append(
            v.TradeResult(
                pair=f"P{i % 4}/USDT",
                strategy_key="trend-pullback",
                regime="TREND_UP",
                opened=opened,
                closed=opened + timedelta(hours=10),
                profit_abs=0.5 if i % 3 else -0.25,
                stake=20.0,
                fees=0.04,
                risk_usdt=None if i == n - 1 else 0.25,
                exit_reason="target",
            )
        )
    return out


Call = tuple[str, dict[str, float] | None, float]


def _fake_backtests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    short: dict[str, float] | None = None,
) -> tuple[dict[str, Any], list[Call]]:
    """``run_backtest`` replaced: 20 weekly trades in any range (2 for params ``short``)."""
    calls: list[Call] = []

    def fake(
        _cfg: dict[str, Any],
        _key: str,
        timerange: str,
        *,
        params: dict[str, float] | None = None,
        fee: float = v.BASE_FEE,
    ) -> v.RunOutput:
        calls.append((timerange, params, fee))
        lo = datetime.strptime(timerange.split("-")[0], "%Y%m%d").replace(tzinfo=UTC)
        n = 2 if short is not None and params == short else 20
        return v.RunOutput(trades=_sample_trades(lo, n), rejected=Counter(), ledger_url=None)

    monkeypatch.setattr(v, "run_backtest", fake)
    monkeypatch.setattr(v, "_first_date", lambda *_: FIRST)
    cfg = {
        "datadir": str(tmp_path / "data"),
        "user_data_dir": str(tmp_path / "user_data"),
        "exchange": {"pair_whitelist": ["BTC/USDT"]},
    }
    return cfg, calls


def _validate(
    cfg: dict[str, Any], ledger: Ledger, gate_cfg: GateConfig, tmp_path: Path, holdout: bool
) -> dict[str, Any]:
    return v.run_validation(
        cfg,
        "trend-pullback",
        DATA_END,
        holdout=holdout,
        out_dir=tmp_path / "out",
        registry=load_registry(ROOT / "config" / "strategies"),
        ledger=ledger,
        gate=gate_cfg,
        now=NOW,
    )


def _trials(ledger: Ledger) -> list[ResearchTrial]:
    return list(reversed(ledger.recorded_since(ResearchTrial, datetime(1970, 1, 1, tzinfo=UTC))))


def test_report_schema_3_contains_raw_trades(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    assert report["schema"] == 3
    raw = report["trades_r"]
    assert set(raw) == {"base", "stressed", "holdout_stressed"}
    # trades without R are left out of the R lists and counted
    assert len(raw["base"]) == len(raw["stressed"]) == len(raw["holdout_stressed"]) == 19
    assert report["missing_r_share"] == pytest.approx(1 / 20)
    first = raw["base"][0]
    assert set(first) == {"pair", "closed", "r", "regime", "volatility"}
    assert datetime.fromisoformat(first["closed"]).tzinfo is not None
    assert first["r"] == pytest.approx((-0.25 - 2 * v.BASE_SLIPPAGE * 20.0) / 0.25)
    stressed_slip = v.BASE_SLIPPAGE * float(gate_cfg.in_sample.stress_slippage_multiplier)
    assert raw["stressed"][0]["r"] == pytest.approx((-0.25 - 2 * stressed_slip * 20.0) / 0.25)
    assert raw["holdout_stressed"][0]["r"] == raw["stressed"][0]["r"]
    # the stress runs use the gate's fee multiplier
    stress_fee = v.BASE_FEE * float(gate_cfg.in_sample.stress_fee_multiplier)
    # stressed in-sample, every perturbation (32) and the stressed holdout
    assert sum(1 for _, _, fee in calls if fee == pytest.approx(stress_fee)) == 2 + 32
    # the candidate's base daily R over in-sample, next to the report, with its hash
    daily = Path(report["daily_r_path"])
    assert daily.parent == tmp_path / "out" and daily.is_file()
    assert hashlib.sha256(daily.read_bytes()).hexdigest() == report["daily_r_sha256"]
    lines = daily.read_text().splitlines()
    assert lines[0] == "date,r" and lines[1].startswith("2024-01-01,")
    assert report["one_slot"] == {
        "max_drawdown": report["stressed"]["max_drawdown"],
        "typical_year_drawdown": 0.0,
        "trades": report["stressed"]["trades"],
    }
    # all 20 trades close in the first five months: most 12-month windows hold none
    assert report["one_slot"]["typical_year_drawdown"] == 0.0 < report["one_slot"]["max_drawdown"]
    assert report["gate_v2"]["verdict"] in {"PASS", "FAIL", "INSUFFICIENT"}
    assert report["gate_v2"]["verdict"] == "INSUFFICIENT"  # 19 trades < 600
    assert {c["check"] for c in report["gate_v2"]["checks"]} >= {"dsr", "perturbations"}
    # old fields stay for the markdown report
    assert {"base", "stressed", "windows", "sensitivity", "gate"} <= set(report)
    on_disk = json.loads(Path(report["paths"][0]).read_text())
    assert on_disk["schema"] == 3 and on_disk["trades_r"] == raw


def test_typical_year_drawdown_sorts_the_trades_by_close() -> None:
    trades = _sample_trades(FIRST, 20)  # five months: one window, the plain drawdown
    end = FIRST + timedelta(days=200)
    expected = v._max_drawdown([t.profit_abs for t in trades], 100.0)
    assert expected > 0
    for given in (trades, trades[::-1]):
        assert v._typical_year_drawdown(given, 100.0, FIRST, end) == pytest.approx(expected)
    assert v._typical_year_drawdown([], 100.0, FIRST, end) == 0.0


def test_holdout_stressed_is_null_without_holdout(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    assert report["trades_r"]["holdout_stressed"] is None
    holdout_present = next(
        c for c in report["gate_v2"]["checks"] if c["check"] == "holdout_present"
    )
    assert holdout_present["passed"] is False


def test_pairwise_perturbations_present(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    params = load_registry(ROOT / "config" / "strategies")["trend-pullback"].params
    assert len(params) == 4
    perturbations = report["perturbations"]
    assert len(perturbations) == 4 * 2 + 6 * 4
    singles = [p for p in perturbations if len(p["params"]) == 1]
    pairs = [p for p in perturbations if len(p["params"]) == 2]
    assert len(singles) == 8 and len(pairs) == 24
    size = float(gate_cfg.robustness.perturbation)
    expected = {
        (name, round(value * f, 9)) for name, value in params.items() for f in (1 - size, 1 + size)
    }
    assert {(n, round(x, 9)) for p in singles for n, x in p["params"].items()} == expected
    for a, b in itertools.combinations(sorted(params), 2):
        combos = {
            (round(p["params"][a] / params[a], 9), round(p["params"][b] / params[b], 9))
            for p in pairs
            if set(p["params"]) == {a, b}
        }
        assert combos == {
            (round(x, 9), round(y, 9)) for x in (1 - size, 1 + size) for y in (1 - size, 1 + size)
        }
    # each perturbation runs at the stress fee (spec 6.4 item 5: the item-2 stress level);
    # its bound is at stressed slippage, gate bootstrap
    stress_fee = v.BASE_FEE * float(gate_cfg.in_sample.stress_fee_multiplier)
    perturbed_calls = [c for c in calls if c[1]]
    assert len(perturbed_calls) == 32
    assert all(fee == pytest.approx(stress_fee) for _, _, fee in perturbed_calls)
    stressed = [
        TradeR(t["pair"], datetime.fromisoformat(t["closed"]), t["r"])
        for t in report["trades_r"]["stressed"]
    ]
    expected_bound = expectancy_lower_bound(
        stressed,
        float(gate_cfg.in_sample.lower_bound_confidence),
        n_boot=gate_cfg.bootstrap.samples,
        seed=gate_cfg.bootstrap.seed,
    )
    assert all(p["bound"] == pytest.approx(expected_bound) for p in perturbations)
    # old sensitivity table: the single perturbations, at stressed costs (the fake runs
    # return the same trades for every spec, so each row equals the stressed run)
    assert len(report["sensitivity"]) == 8
    assert all(
        s["net_return"] == pytest.approx(report["stressed"]["net_return"])
        and s["trades"] == report["stressed"]["trades"]
        for s in report["sensitivity"]
    )
    assert "stressed costs" in Path(report["paths"][1]).read_text()


def test_perturbation_specs_use_the_stress_fee(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    seen: list[list[v.BacktestSpec]] = []
    real = v.run_backtests

    def spy(
        base: dict[str, Any], key: str, specs: list[v.BacktestSpec], jobs: int = 1
    ) -> list[v.RunOutput]:
        seen.append(list(specs))
        return real(base, key, specs, jobs)

    monkeypatch.setattr(v, "run_backtests", spy)
    _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    stress_fee = v.BASE_FEE * float(gate_cfg.in_sample.stress_fee_multiplier)
    perturbed = [s for batch in seen for s in batch if s.params]
    assert len(perturbed) == 32
    assert all(s.fee == pytest.approx(stress_fee) for s in perturbed)


def test_insufficient_perturbation_bound_is_null_and_fails_closed(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    params = load_registry(ROOT / "config" / "strategies")["trend-pullback"].params
    short = {"atr_mult": params["atr_mult"] * 0.8}
    cfg, _ = _fake_backtests(monkeypatch, tmp_path, short=short)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    (entry,) = [p for p in report["perturbations"] if p["params"] == short]
    assert entry["bound"] is None
    inputs = gate_inputs_from(
        report, ledger, gate_cfg, Decimal("0.05"), params=params, allowlist=None
    )
    assert sum(1 for b in inputs.perturbation_bounds if math.isnan(b)) == 1
    check = next(c for c in report["gate_v2"]["checks"] if c["check"] == "perturbations")
    assert check["passed"] is False and check["measured"] is None  # NaN written as null


def test_every_backtest_registers_a_trial(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    trials = _trials(ledger)
    assert len(calls) == 1 + 1 + 32 + 2
    assert len(trials) == len(calls)
    family = family_key(library()["trend-pullback"])  # filed under the grammar family
    assert all(t.engine == "freqtrade" and t.family == family for t in trials)
    (selecting,) = [t for t in trials if t.selecting]
    item = load_registry(ROOT / "config" / "strategies")["trend-pullback"]
    base_spec = spec_hash(
        "trend-pullback",
        item.definition.version,
        item.config_version.config_hash,
        item.definition.code_hash,
    )
    assert selecting.spec_hash == base_spec == report["spec_hash"]
    assert selecting.config_hash == item.config_version.config_hash
    assert selecting.daily_r_path == report["daily_r_path"]
    assert selecting.daily_r_sha256 == report["daily_r_sha256"]
    report_name = Path(report["paths"][0]).name
    assert selecting.metrics == {
        "trades": 20,
        "expectancy_r": pytest.approx(report["base"]["expectancy_r"]),
        "report": report_name,
    }
    assert (selecting.data_from, selecting.data_to) == (
        FIRST,
        NOW.replace(hour=0, minute=0) - timedelta(days=364),
    )
    others = [t for t in trials if not t.selecting]
    assert all(t.daily_r_path is None and t.daily_r_sha256 is None for t in others)
    perturbed = [t for t in others if t.config_hash != item.config_version.config_hash]
    assert len(perturbed) == 32
    expected = set()
    for p in report["perturbations"]:
        cv = with_params(item, p["params"]).config_version.config_hash
        code = item.definition.code_hash
        expected.add((spec_hash("trend-pullback", item.definition.version, cv, code), cv))
    assert {(t.spec_hash, t.config_hash) for t in perturbed} == expected
    same_spec = [t for t in others if t.spec_hash == base_spec]
    assert len(same_spec) == 3  # stressed, holdout, holdout stressed
    holdout_trials = [t for t in same_spec if t.data_to == NOW.replace(hour=0, minute=0)]
    assert len(holdout_trials) == 2


def test_reruns_on_the_same_day_keep_every_daily_r_file(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    first = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    second = v.run_validation(
        cfg,
        "trend-pullback",
        DATA_END,
        holdout=False,
        out_dir=tmp_path / "out",
        registry=load_registry(ROOT / "config" / "strategies"),
        ledger=ledger,
        gate=gate_cfg,
        now=NOW + timedelta(seconds=5),
    )
    assert first["daily_r_path"] != second["daily_r_path"]
    files = sorted((tmp_path / "out").glob("*-daily-r.csv"))
    assert len(files) == 2
    # the JSON and markdown reports are per run too: the first one is not overwritten
    assert first["paths"] != second["paths"]
    assert Path(first["paths"][0]).name == "trend-pullback-1.0.0-20261212T153000.json"
    assert Path(second["paths"][1]).name == "trend-pullback-1.0.0-20261212T153005.md"
    assert json.loads(Path(first["paths"][0]).read_text())["generated_at"] == NOW.isoformat()
    for report in (first, second):
        path = Path(report["daily_r_path"])
        assert path.name.startswith("trend-pullback-")
        assert report["spec_hash"][:8] in path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == report["daily_r_sha256"]
    selecting = [t for t in _trials(ledger) if t.selecting]
    assert len(selecting) == 2
    for t in selecting:
        assert t.daily_r_path is not None and t.daily_r_sha256 is not None
        assert hashlib.sha256(Path(t.daily_r_path).read_bytes()).hexdigest() == t.daily_r_sha256


def _record_paper(ledger: Ledger) -> None:
    from trading_system.domain.enums import StrategyStatus

    item = load_registry(ROOT / "config" / "strategies")["range-reversion"]
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": NOW}))
    ledger.record(
        item.definition.model_copy(
            update={
                "recorded_at": NOW,
                "config_version_id": cv.id,
                "status": StrategyStatus.PAPER,
            }
        )
    )


def _accesses(ledger: Ledger) -> list[HoldoutAccess]:
    return ledger.recorded_since(HoldoutAccess, datetime(1970, 1, 1, tzinfo=UTC))


def test_validate_holdout_refuses_while_a_strategy_is_paper(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    _record_paper(ledger)
    with pytest.raises(NotImplementedError, match="D-44"):
        _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    # refused before anything ran and before the holdout look was requested
    assert calls == [] and _trials(ledger) == [] and _accesses(ledger) == []


def test_validate_without_holdout_runs_while_a_strategy_is_paper(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    _record_paper(ledger)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    assert len(calls) == 1 + 1 + 32 and _accesses(ledger) == []
    gate_v2 = report["gate_v2"]
    assert gate_v2["verdict"] == "INSUFFICIENT"
    assert "D-44" in gate_v2["reason"]
    baseline = next(c for c in gate_v2["checks"] if c["check"] == "one_slot_vs_baseline")
    assert baseline["passed"] is False and "D-44" in baseline["measured"]
    on_disk = json.loads(Path(report["paths"][0]).read_text())
    assert on_disk["gate_v2"] == gate_v2
    assert "D-44" in Path(report["paths"][1]).read_text()


def test_a_failed_in_sample_pool_spends_no_holdout_look(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    real = v.run_backtest

    def crash_on_stress(*args: Any, **kwargs: Any) -> v.RunOutput:
        if kwargs.get("fee", v.BASE_FEE) != v.BASE_FEE:
            raise RuntimeError("backtest crashed")
        return real(*args, **kwargs)

    monkeypatch.setattr(v, "run_backtest", crash_on_stress)
    with pytest.raises(RuntimeError, match="crashed"):
        _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    assert _accesses(ledger) == []


def test_holdout_access_is_requested_after_the_in_sample_pool(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    events: list[tuple[str, Any]] = []
    real_runs, real_access = v.run_backtests, v.request_access

    def runs(
        base: dict[str, Any], key: str, specs: list[v.BacktestSpec], jobs: int = 1
    ) -> list[v.RunOutput]:
        events.append(("pool", [s.timerange for s in specs]))
        return real_runs(base, key, specs, jobs)

    def access(*args: Any, **kwargs: Any) -> HoldoutAccess:
        events.append(("access", None))
        return real_access(*args, **kwargs)

    monkeypatch.setattr(v, "run_backtests", runs)
    monkeypatch.setattr(v, "request_access", access)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    assert [kind for kind, _ in events] == ["pool", "access", "pool"]
    insample, holdout_ranges = events[0][1], events[2][1]
    assert len(insample) == 34 and set(insample) == {report["in_sample"]}
    assert holdout_ranges == [report["holdout"]["range"]] * 2
    (granted,) = _accesses(ledger)
    assert granted.granted


def test_a_spent_spec_is_refused_before_any_backtest_runs(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from trading_system.evidence.holdout import HoldoutRefused

    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    calls.clear()
    with pytest.raises(HoldoutRefused, match="already used"):
        _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    assert calls == []
    assert sorted(a.granted for a in _accesses(ledger)) == [False, True]  # refusal recorded


def test_a_strategy_that_used_the_window_is_refused_before_any_backtest_runs(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Another version of the strategy was developed on data inside the window (D-42)."""
    from trading_system.evidence.holdout import HoldoutRefused

    cfg, calls = _fake_backtests(monkeypatch, tmp_path)
    ledger.record(
        ResearchTrial(
            recorded_at=NOW - timedelta(days=1),
            spec_hash="e" * 64,
            strategy_key="trend-pullback",
            version="0.9.0",
            config_hash="a" * 64,
            family="trend-pullback",
            data_from=FIRST,
            data_to=NOW - timedelta(days=200),
            engine="freqtrade",
            selecting=True,
            metrics={},
        )
    )
    with pytest.raises(HoldoutRefused, match="already used data inside the holdout window"):
        _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    assert calls == []
    assert [a.granted for a in _accesses(ledger)] == [False]


def test_an_in_sample_run_does_not_block_its_own_holdout_look(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    _validate(cfg, ledger, gate_cfg, tmp_path, holdout=True)
    assert [a.granted for a in _accesses(ledger)] == [True]


def test_in_sample_checks_summary_leaves_out_the_holdout_checks(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    summary = report["in_sample_checks"]
    names = {c["check"] for c in report["gate_v2"]["checks"]}
    holdout_checks = {
        "holdout_trades",
        "holdout_present",
        "holdout_expectancy",
    }
    assert set(summary["passed"]) | set(summary["failed"]) == names - holdout_checks
    assert not set(summary["passed"]) & set(summary["failed"])
    assert "in_sample_trades" in summary["failed"]  # 19 trades < 600
    assert summary["all_passed"] is False
    assert "In-sample checks" in Path(report["paths"][1]).read_text()


def test_in_sample_checks_summary_passes_when_only_holdout_checks_fail() -> None:
    checks = [
        {"check": "in_sample_trades", "passed": True},
        {"check": "dsr", "passed": True},
        {"check": "holdout_present", "passed": False},
        {"check": "holdout_trades", "passed": False},
    ]
    summary = v.in_sample_summary(checks)
    assert summary == {
        "all_passed": True,
        "passed": ["in_sample_trades", "dsr"],
        "failed": [],
    }
    assert v.in_sample_summary([])["all_passed"] is False  # nothing evaluated


def test_cli_prints_the_gate_v2_verdict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from trading_system.__main__ import main

    class _Engine:
        def dispose(self) -> None:
            pass

    monkeypatch.setattr(v, "_open_ledger", lambda: (object(), _Engine()))
    monkeypatch.setattr(v, "base_config", lambda *_: {})
    monkeypatch.setattr(
        v,
        "run_validation",
        lambda *_, **__: {
            "paths": ["a.json", "a.md"],
            "holdout": None,
            "gate": [{"passed": False}],
            "gate_v2": {"verdict": "INSUFFICIENT", "checks": []},
            "in_sample_checks": {"all_passed": False, "passed": [], "failed": ["dsr"]},
        },
    )
    args = ["validate", "--strategy", "trend-pullback", "--datadir", "x", "--end", "20260101"]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "INSUFFICIENT"
    assert out["in_sample_checks_passed"] is False and out["in_sample_failed"] == ["dsr"]


def test_windows_use_the_gate_window_months_and_match_promotion(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    six = gate_cfg.model_copy(
        update={"robustness": gate_cfg.robustness.model_copy(update={"window_months": 6})}
    )
    report = _validate(cfg, ledger, six, tmp_path, holdout=False)
    # 2024-01-01 .. 2025-12-13 in 6-month windows; the unfinished fourth joins the third
    assert len(report["windows"]) == 3
    item = load_registry(ROOT / "config" / "strategies")["trend-pullback"]
    inputs = gate_inputs_from(
        report, ledger, six, Decimal("0.05"), params=item.params, allowlist=None
    )
    assert inputs.windows_r == [w["expectancy_r"] for w in report["windows"]]


def test_in_sample_starts_at_the_utc_day_of_the_first_candle(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)
    monkeypatch.setattr(v, "_first_date", lambda *_: FIRST + timedelta(hours=4))
    report = _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    assert report["windows"][0]["start"] == FIRST.isoformat()
    assert report["in_sample"].startswith("20240101-")


def test_report_is_written_even_when_the_gate_evaluation_fails(
    ledger: Ledger, gate_cfg: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, _ = _fake_backtests(monkeypatch, tmp_path)

    def broken(*_: Any, **__: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(v, "gate_inputs_from", broken)
    with pytest.raises(ValueError, match="boom"):
        _validate(cfg, ledger, gate_cfg, tmp_path, holdout=False)
    (json_path,) = (tmp_path / "out").glob("trend-pullback-*.json")
    on_disk = json.loads(json_path.read_text())
    assert on_disk["schema"] == 3 and on_disk["trades_r"]["base"]
    assert on_disk["gate_v2"] == {"verdict": "ERROR", "error": "ValueError: boom", "checks": []}
    assert "ERROR" in json_path.with_suffix(".md").read_text()
    # the trials it registered point at the report that is on disk
    assert {t.metrics["report"] for t in _trials(ledger)} == {json_path.name}


def test_broken_research_backtest_is_refused() -> None:
    """Owner's run, 2026-12-12: trading silently stopped after 3 of 30 months. An error
    caught by fail_closed, or any ledger/Freqtrade disagreement, now refuses the run."""
    from collections import Counter

    from trading_system.integrations.freqtrade import validation as val

    val._refuse_broken_run("20240101-20240201", {}, Counter({"MAX_OPEN_TRADES": 3}))
    with pytest.raises(val.ResearchRunBroken, match="disagreed on 339 decisions"):
        val._refuse_broken_run("r", {}, Counter({"STATE_CONSISTENT": 339}))
    with pytest.raises(val.ResearchRunBroken, match=r"record_snapshot failed 2x"):
        val._refuse_broken_run("r", {"record_snapshot": 2}, Counter())


def test_money_scale_matches_the_ledger() -> None:
    from decimal import Decimal

    from trading_system.domain.types import MONEY_DECIMALS, fit_scale
    from trading_system.persistence.types import DECIMAL_SCALE

    assert MONEY_DECIMALS == DECIMAL_SCALE
    assert fit_scale(Decimal("0.0070465200000000006")) == Decimal("0.007046520000000001")
    assert fit_scale(Decimal("1.5")) == Decimal("1.5")
    assert fit_scale(Decimal("1E+3")) == Decimal("1E+3")


def _md_with_parity(measured: object, passed: bool) -> str:
    m = v.compute_metrics(TRADES, 100.0, T0, END, btc=None, rejected=Counter())
    return v.render_markdown(
        {
            "strategy": "trend-pullback",
            "version": "1.0.0",
            "base": m,
            "stressed": m,
            "gate": v.gate(m, m, []),
            "windows": [],
            "sensitivity": [],
            "holdout": None,
            "generated_at": "x",
            "gate_v2": {
                "verdict": "FAIL",
                "checks": [
                    {
                        "check": "parity",
                        "threshold": "≥ 0.95 trade match, |Δ expectancy| < 0.05 R, ≥ 30 trades",
                        "measured": measured,
                        "passed": passed,
                    }
                ],
            },
        }
    )


def test_markdown_shows_the_parity_command_when_not_run() -> None:
    md = _md_with_parity("not run", False)
    assert "| parity |" in md and "not run" in md
    assert "python -m trading_system research parity --strategy trend-pullback" in md


def test_markdown_shows_parity_row_without_command_when_measured() -> None:
    md = _md_with_parity({"match_share": 1.0, "expectancy_diff_r": 0.0}, True)
    assert "| parity |" in md
    assert "research parity" not in md


def test_r_rows_carry_regime_and_volatility() -> None:
    labelled = dataclasses.replace(tr(1, 0.5), volatility="HIGH_VOLATILITY")
    rows = v._r_rows([labelled, tr(2, -0.25, "RANGE"), tr(3, 0.5, risk=0.0)])
    assert [(r["regime"], r["volatility"]) for r in rows] == [
        ("TREND_UP", "HIGH_VOLATILITY"),
        ("RANGE", "UNCERTAIN"),
    ]
    assert [t.r for t in trades_r(rows)] == [2.0, -1.0]  # the gate ignores the extra keys
    assert [c.volatility.value for c in cell_trades(rows)] == ["HIGH_VOLATILITY", "UNCERTAIN"]

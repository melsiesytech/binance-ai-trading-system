"""Contract test: ``validate`` end to end on the real backtester with synthetic data."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from trading_system.domain.enums import (
    VOLATILITY_LABELS,
    RegimeLabel,  # noqa: E402
)
from trading_system.domain.research import HoldoutAccess, ResearchTrial  # noqa: E402
from trading_system.evidence.gate import load_gate  # noqa: E402
from trading_system.evidence.holdout import HoldoutRefused  # noqa: E402
from trading_system.evidence.regime_cells import cell_trades
from trading_system.integrations.freqtrade import validation as v  # noqa: E402
from trading_system.intelligence.selection import Candidate, load_evidence, rank  # noqa: E402
from trading_system.persistence.db import make_engine, run_migrations  # noqa: E402
from trading_system.persistence.ledger import Ledger  # noqa: E402
from trading_system.strategies.registry import load_registry  # noqa: E402

from .test_pipeline_contract import research_config  # noqa: E402, F401

pytestmark = pytest.mark.contract
ROOT = Path(__file__).resolve().parents[2]


def test_validate_writes_a_complete_report(
    research_config: dict[str, Any],  # noqa: F811
    tmp_path: Path,
) -> None:
    registry = load_registry(ROOT / "config" / "strategies")
    out = tmp_path / "reports"
    end = datetime(2025, 3, 12, tzinfo=UTC)
    url = f"sqlite:///{tmp_path / 'project-ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    ledger = Ledger(engine)
    gate_cfg = load_gate(ROOT / "config" / "intelligence" / "gate.yaml")
    gate_cfg = gate_cfg.model_copy(
        update={
            "holdout": gate_cfg.holdout.model_copy(update={"span_days": 7}),
            "robustness": gate_cfg.robustness.model_copy(update={"window_months": 1}),
        }
    )
    kw: dict[str, Any] = {
        "out_dir": out,
        "registry": registry,
        "ledger": ledger,
        "gate": gate_cfg,
    }
    # first use anchors the holdout at 2025-03-12: window 2025-03-05 .. 2025-03-12
    first = v.run_validation(
        research_config,
        "trend-pullback",
        end,
        holdout=True,
        now=datetime(2025, 3, 12, 18, tzinfo=UTC),
        **kw,
    )
    for key in v.REQUIRED_METRICS:
        assert key in first["base"] and key in first["stressed"], key
    assert first["base"]["trades"] >= 1
    # stress is at least as bad as the base on costs
    assert first["stressed"]["fees"] > first["base"]["fees"]
    assert first["stressed"]["slippage"] > first["base"]["slippage"]
    assert first["stressed"]["net_return"] <= first["base"]["net_return"]
    assert {g["status"] for g in first["gate"]} == {"provisional, owner to approve"}
    assert len(first["sensitivity"]) == 2 * len(registry["trend-pullback"].params)
    assert first["holdout"]["label"] == "holdout (first use)"
    assert first["code_hash"] == registry["trend-pullback"].definition.code_hash
    hold = first["holdout"]
    assert {"profit_factor", "max_drawdown"} <= set(hold["stressed"])
    assert hold["stressed"]["fees"] > hold["metrics"]["fees"]
    assert hold["evidence"] and {e["strategy_key"] for e in hold["evidence"]} == {"trend-pullback"}
    # schema 3: raw per-trade R, the gate inputs, and every backtest in the trial registry
    assert first["schema"] == 3
    assert first["trades_r"]["base"] and first["trades_r"]["stressed"]
    assert first["trades_r"]["holdout_stressed"] is not None
    assert 0.0 <= first["one_slot"]["typical_year_drawdown"] <= first["one_slot"]["max_drawdown"]
    assert set(first["trades_r"]["base"][0]) == {"pair", "closed", "r", "regime", "volatility"}
    assert Path(first["daily_r_path"]).is_file()
    assert first["gate_v2"]["verdict"] in {"PASS", "FAIL", "INSUFFICIENT"}
    assert set(first["in_sample_checks"]) == {"all_passed", "passed", "failed"}
    n_params = len(registry["trend-pullback"].params)
    n_perturbations = 2 * n_params + 4 * n_params * (n_params - 1) // 2
    assert len(first["perturbations"]) == n_perturbations
    trials = ledger.recorded_since(ResearchTrial, datetime(1970, 1, 1, tzinfo=UTC))
    assert len(trials) == 2 + n_perturbations + 2
    assert [t.spec_hash for t in trials if t.selecting] == [first["spec_hash"]]
    # the promotion check reads every field it needs from a real report
    from decimal import Decimal

    from trading_system.domain.enums import StrategyStatus
    from trading_system.evidence.regime_cells import CellParams
    from trading_system.strategies.promotion import NO_CELLS, check_promotion

    current = registry["trend-pullback"].definition.model_copy(
        update={"status": StrategyStatus.BACKTESTED}
    )
    reasons = check_promotion(
        first,
        current,
        first["config_hash"],
        gate_cfg,
        ledger,
        Decimal("0.05"),
        Decimal("0.0025"),
        allowlist=research_config["exchange"]["pair_whitelist"],
        cell_params=CellParams(Decimal("0.95"), 30),
        min_reference_trades=30,
    )
    assert NO_CELLS not in reasons, reasons
    assert not any("malformed" in r or "does not match" in r for r in reasons), reasons
    assert not any("holdout access" in r for r in reasons), reasons
    # a real report holds exactly the expected perturbations, in-range trades, the granted
    # holdout window
    assert not any("not exactly" in r or "outside the" in r for r in reasons), reasons
    assert not any("granted window" in r for r in reasons), reasons
    # 2025 data: the macro calendar covers it since Phase 9 (from 2023); the other
    # fundamentals sources do not, and the report says so
    assert first["fundamentals"] == {
        "exchange_events": "not covered",
        "token_unlocks": "not covered",
        "macro": "covered",
    }
    md, js = Path(first["paths"][1]), Path(first["paths"][0])
    assert md.name == "trend-pullback-1.0.0-20250312T180000.md"
    assert "not evidence of future profit" in md.read_text()
    assert "Fundamentals coverage" in md.read_text()
    assert json.loads(js.read_text())["base"]["trades"] == first["base"]["trades"]
    assert first["holdout"]["range"] == "20250305-20250312"
    assert first["in_sample"].endswith("-20250305")
    # the in-sample base run for the dashboard, with the report's own figures
    (display,) = (out.parent / "runs").glob("*-validation-trend-pullback-*.json")
    shown = json.loads(display.read_text())["summary"]
    for name in ("trades", "net_return", "max_drawdown", "fees", "slippage"):
        assert shown[name] == pytest.approx(first["base"][name]), name
    accesses = ledger.recorded_since(HoldoutAccess, datetime(1970, 1, 1, tzinfo=UTC))
    assert [a.granted for a in accesses] == [True]
    assert not (out / "holdout-log.jsonl").exists()

    ev = load_evidence(out / "evidence.json")
    entry = ev.lookup("trend-pullback", RegimeLabel.TREND_UP)
    assert entry is not None and entry.trades >= 1 and ev.basis == "holdout"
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
    (ranked,) = rank([c], ev, research=False)
    assert ranked.basis == "evidence" and ranked.components["expected_edge"] != 0

    # the same spec again: refused and recorded; a run without --holdout is in-sample
    later = datetime(2025, 3, 13, tzinfo=UTC)
    with pytest.raises(HoldoutRefused):
        v.run_validation(research_config, "trend-pullback", end, holdout=True, now=later, **kw)
    accesses = ledger.recorded_since(HoldoutAccess, datetime(1970, 1, 1, tzinfo=UTC))
    assert sorted(a.granted for a in accesses) == [False, True]
    second = v.run_validation(
        research_config, "trend-pullback", end, holdout=False, now=later, **kw
    )
    assert second["holdout"] is None
    assert load_evidence(out / "evidence.json").basis == "in-sample"


def test_validate_rows_have_regime_and_volatility(
    research_config: dict[str, Any],  # noqa: F811
    tmp_path: Path,
) -> None:
    out = v.run_backtest(research_config, "trend-pullback", "20250201-20250312")
    assert out.trades
    rows = v._r_rows(out.trades)
    trades = cell_trades(rows)  # refuses a missing or unknown label
    assert len(trades) == len(rows) > 0
    assert {t.volatility for t in trades} & VOLATILITY_LABELS


def test_parallel_backtests_give_the_same_report(
    research_config: dict[str, Any],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--jobs`` only changes how many backtests run at once, never the numbers."""
    # Forked workers inherit the offline-markets patch; spawned ones (the default) would
    # reach for Binance. The real runs use spawn with the network.
    monkeypatch.setattr(v, "_START_METHOD", "fork")
    registry = load_registry(ROOT / "config" / "strategies")
    url = f"sqlite:///{tmp_path / 'project-ledger.db'}"
    run_migrations(url)
    gate_cfg = load_gate(ROOT / "config" / "intelligence" / "gate.yaml")
    gate_cfg = gate_cfg.model_copy(
        update={
            "holdout": gate_cfg.holdout.model_copy(update={"span_days": 7}),
            "robustness": gate_cfg.robustness.model_copy(update={"window_months": 1}),
        }
    )
    kw: dict[str, Any] = {
        "registry": registry,
        "ledger": Ledger(make_engine(url)),
        "gate": gate_cfg,
        "now": datetime(2025, 3, 12, 18, tzinfo=UTC),
        "holdout": False,
    }
    end = datetime(2025, 3, 12, tzinfo=UTC)
    serial = v.run_validation(
        research_config, "trend-pullback", end, out_dir=tmp_path / "a", jobs=1, **kw
    )
    parallel = v.run_validation(
        research_config, "trend-pullback", end, out_dir=tmp_path / "b", jobs=3, **kw
    )
    keys = ("in_sample", "base", "stressed", "windows", "sensitivity", "gate", "trades_r")
    for key in (*keys, "perturbations", "missing_r_share", "one_slot", "daily_r_sha256"):
        assert parallel[key] == serial[key], key
    assert serial["base"]["trades"] >= 1

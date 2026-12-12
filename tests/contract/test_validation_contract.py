"""Contract test: ``validate`` end to end on the real backtester with synthetic data."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from trading_system.domain.enums import RegimeLabel  # noqa: E402
from trading_system.integrations.freqtrade import validation as v  # noqa: E402
from trading_system.intelligence.selection import Candidate, load_evidence, rank  # noqa: E402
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
    kw: dict[str, Any] = {
        "out_dir": out,
        "registry": registry,
        "holdout_span": timedelta(days=7),
        "window_months": 1,
    }
    first = v.run_validation(
        research_config,
        "trend-pullback",
        end,
        holdout=True,
        now=datetime(2026, 12, 11, tzinfo=UTC),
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
    # the promotion check reads every field it needs from a real report
    from trading_system.domain.enums import StrategyStatus
    from trading_system.strategies.promotion import check_promotion, load_promotion

    current = registry["trend-pullback"].definition.model_copy(
        update={"status": StrategyStatus.BACKTESTED}
    )
    cfg = load_promotion(ROOT / "config/intelligence/promotion.yaml")
    reasons = check_promotion(first, current, first["config_hash"], cfg)
    assert not any("malformed" in r or "does not match" in r for r in reasons), reasons
    # 2025 data: no fundamentals source covers it, and the report says so
    assert first["fundamentals"] == {
        "exchange_events": "not covered",
        "token_unlocks": "not covered",
        "macro": "not covered",
    }
    md, js = Path(first["paths"][1]), Path(first["paths"][0])
    assert md.name == "trend-pullback-1.0.0-20261211.md"
    assert "not evidence of future profit" in md.read_text()
    assert "Fundamentals coverage" in md.read_text()
    assert json.loads(js.read_text())["base"]["trades"] == first["base"]["trades"]
    log = (out / "holdout-log.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["strategy"] == "trend-pullback"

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

    second = v.run_validation(
        research_config,
        "trend-pullback",
        end,
        holdout=True,
        now=datetime(2026, 12, 12, tzinfo=UTC),
        **kw,
    )
    assert second["holdout"]["label"].startswith("in-sample (holdout used")
    assert len((out / "holdout-log.jsonl").read_text().splitlines()) == 2
    assert load_evidence(out / "evidence.json").basis == "in-sample"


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
    kw: dict[str, Any] = {
        "registry": registry,
        "holdout_span": timedelta(days=7),
        "window_months": 1,
        "now": datetime(2026, 12, 11, tzinfo=UTC),
        "holdout": False,
    }
    end = datetime(2025, 3, 12, tzinfo=UTC)
    serial = v.run_validation(
        research_config, "trend-pullback", end, out_dir=tmp_path / "a", jobs=1, **kw
    )
    parallel = v.run_validation(
        research_config, "trend-pullback", end, out_dir=tmp_path / "b", jobs=3, **kw
    )
    for key in ("in_sample", "base", "stressed", "windows", "sensitivity", "gate"):
        assert parallel[key] == serial[key], key
    assert serial["base"]["trades"] >= 1

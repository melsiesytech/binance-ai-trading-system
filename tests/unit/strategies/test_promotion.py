"""The promotion gate check: every refusal reason, and the happy path."""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from trading_system.domain.enums import StrategyStatus
from trading_system.strategies.promotion import PromotionConfig, check_promotion, load_promotion
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
ITEM = load_registry(ROOT / "config/strategies")["trend-pullback"]
T0 = datetime(2026, 12, 11, tzinfo=UTC)
SHIPPED = load_promotion(ROOT / "config/intelligence/promotion.yaml")
APPROVED = SHIPPED.model_copy(update={"approved_sha256": SHIPPED.thresholds_sha256()})


def report(**over: Any) -> dict[str, Any]:
    r: dict[str, Any] = {
        "strategy": "trend-pullback",
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "code_hash": ITEM.definition.code_hash,
        "base": {"trades": 80, "max_trade_share": 0.1, "max_drawdown": 0.02, "profit_factor": 1.6},
        "stressed": {"profit_factor": 1.3, "max_drawdown": 0.03},
        "windows": [{"expectancy_r": 0.2}, {"expectancy_r": 0.1}, {"expectancy_r": -0.1}],
        "holdout": {
            "label": "holdout (first use)",
            "metrics": {"trades": 20, "expectancy_r": 0.15, "max_drawdown": 0.02},
            "stressed": {"profit_factor": 1.25, "max_drawdown": 0.025},
            "evidence": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 0.15,
                    "trades": 20,
                }
            ],
        },
    }
    for path, value in over.items():
        target = r
        *parents, leaf = path.split("__")
        for p in parents:
            target = target[p]
        target[leaf] = value
    return r


def current(status: StrategyStatus = StrategyStatus.BACKTESTED) -> Any:
    return ITEM.definition.model_copy(update={"status": status, "recorded_at": T0})


def refusals(r: dict[str, Any], cfg: PromotionConfig = APPROVED, **kw: Any) -> list[str]:
    return check_promotion(
        r, kw.get("cur", current()), kw.get("config_hash", ITEM.config_version.config_hash), cfg
    )


def test_a_passing_report_may_be_promoted() -> None:
    assert refusals(report()) == []


def test_repository_thresholds_ship_unapproved() -> None:
    shipped = load_promotion(ROOT / "config/intelligence/promotion.yaml")
    assert shipped.approved_sha256 is None and shipped.owner_approved is False
    assert any("not approved" in r for r in refusals(report(), shipped))


def test_thresholds_loosened_after_approval_are_refused() -> None:
    looser = APPROVED.in_sample.model_copy(update={"min_trades": 5})
    changed = APPROVED.model_copy(update={"in_sample": looser})
    assert changed.owner_approved is False
    assert any("not approved" in r for r in refusals(report(), changed))
    assert refusals(report(), APPROVED) == []


def test_thresholds_hash_ignores_formatting_but_not_values() -> None:
    same = PromotionConfig.model_validate(
        {**SHIPPED.model_dump(mode="json"), "approved_sha256": None}
    )
    assert same.thresholds_sha256() == SHIPPED.thresholds_sha256()
    assert len(SHIPPED.thresholds_sha256()) == 64


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"config_hash": "0" * 64}, "config hash"),
        ({"code_hash": "1" * 64}, "code hash"),
        ({"version": "9.9.9"}, "version"),
        ({"strategy": "range-reversion"}, "strategy"),
        ({"stressed__profit_factor": 1.1}, "profit_factor_stressed"),
        ({"stressed__profit_factor": None}, "profit_factor_stressed"),
        ({"stressed__max_drawdown": 0.06}, "max_drawdown"),
        ({"base__trades": 49}, "min_trades"),
        ({"windows": [{"expectancy_r": 0.2}, {"expectancy_r": None}]}, "positive_windows"),
        ({"base__max_trade_share": 0.3}, "max_trade_share"),
        ({"holdout": None}, "holdout"),
        ({"holdout__label": "in-sample (holdout used 2026-01-01)"}, "first use"),
        ({"holdout__stressed__profit_factor": 1.0}, "holdout profit_factor_stressed"),
        ({"holdout__stressed__max_drawdown": 0.07}, "holdout max_drawdown"),
        ({"holdout__metrics__expectancy_r": 0.0}, "holdout expectancy"),
        ({"holdout__evidence": []}, "evidence"),
    ],
)
def test_each_refusal(override: dict[str, Any], fragment: str) -> None:
    reasons = refusals(report(**override))
    assert any(fragment in r for r in reasons), reasons


def test_wrong_status_refused() -> None:
    for status in (StrategyStatus.DRAFT, StrategyStatus.VALIDATED, StrategyStatus.RETIRED):
        assert any("BACKTESTED" in r for r in refusals(report(), cur=current(status)))


def test_ledger_config_hash_must_match() -> None:
    assert any("config hash" in r for r in refusals(report(), config_hash="2" * 64))


def test_malformed_report_is_refused_not_crashed() -> None:
    broken = copy.deepcopy(report())
    del broken["stressed"]
    assert any("malformed" in r for r in refusals(broken))

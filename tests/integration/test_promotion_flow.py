"""Owner promotion flow on a real ledger: refused until everything matches, then dry-run
ranking uses exactly the holdout evidence stored with the promotion."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import StrategyDefinition, revise
from trading_system.domain.versions import ConfigVersion
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion as pr
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
ITEM = load_registry(ROOT / "config/strategies")["trend-pullback"]
CFG = pr.load_promotion(ROOT / "config/intelligence/promotion.yaml")
APPROVED = CFG.model_copy(update={"approved_sha256": CFG.thresholds_sha256()})
T0 = datetime(2026, 12, 11, 12, tzinfo=UTC)
S = timedelta(seconds=1)


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def seed(ledger: Ledger) -> StrategyDefinition:
    cv = ledger.record(ITEM.config_version.model_copy(update={"recorded_at": T0}))
    return ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )


def write_report(tmp_path: Path, **over: Any) -> Path:
    r: dict[str, Any] = {
        "strategy": "trend-pullback",
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "code_hash": ITEM.definition.code_hash,
        "base": {"trades": 80, "max_trade_share": 0.1, "max_drawdown": 0.02},
        "stressed": {"profit_factor": 1.3, "max_drawdown": 0.03},
        "windows": [{"expectancy_r": 0.2}, {"expectancy_r": 0.1}],
        "holdout": {
            "label": "holdout (first use)",
            "metrics": {"expectancy_r": 0.15},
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
    } | over
    path = tmp_path / "trend-pullback-1.0.0-20261211.json"
    path.write_text(json.dumps(r))
    return path


def test_full_flow(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused, match="BACKTESTED"):
        pr.promote(ledger, "trend-pullback", report, "looks good", APPROVED, T0 + S)
    pr.mark_backtested(ledger, "trend-pullback", report, "first report", T0 + S)
    with pytest.raises(pr.PromotionRefused, match="not approved"):
        pr.promote(ledger, "trend-pullback", report, "looks good", CFG, T0 + 2 * S)
    with pytest.raises(pr.PromotionRefused, match="reason"):
        pr.promote(ledger, "trend-pullback", report, "  ", APPROVED, T0 + 2 * S)
    row = pr.promote(ledger, "trend-pullback", report, "holdout passed", APPROVED, T0 + 2 * S)
    assert row.status is StrategyStatus.VALIDATED
    event = ledger.latest_event([pr.PROMOTED])
    assert event is not None and event.payload["definition_id"] == str(row.id)
    assert event.payload["reason"] == "holdout passed" and len(event.payload["report_sha256"]) == 64

    ev = pr.evidence_for(ledger, [row])
    assert ev.basis == "holdout"
    assert ev.lookup("trend-pullback", RegimeLabel.TREND_UP).trades == 20  # type: ignore[union-attr]

    suspended = pr.suspend(ledger, "trend-pullback", "drift", T0 + 3 * S)
    assert pr.evidence_for(ledger, [suspended]).entries == ()  # not eligible: no evidence
    from trading_system.domain.intelligence import transition

    back = ledger.record(transition(suspended, StrategyStatus.VALIDATED, T0 + 4 * S))
    assert pr.evidence_for(ledger, [back]).entries == ev.entries  # same version keeps it

    edited = ledger.record(revise(back, T0 + 5 * S, parameters={"changed": True}))
    assert edited.status is StrategyStatus.DRAFT
    assert pr.evidence_for(ledger, [edited]).entries == ()
    assert [e.kind for e in ledger.recorded_since(SystemEvent, T0)] == [
        "strategy.suspended",
        "strategy.promoted",
        "strategy.backtested",
    ]


def test_report_for_another_config_cannot_mark_or_promote(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    stale = write_report(tmp_path, config_hash="0" * 64)
    with pytest.raises(pr.PromotionRefused, match="config_hash"):
        pr.mark_backtested(ledger, "trend-pullback", stale, "x", T0 + S)
    good = write_report(tmp_path)
    pr.mark_backtested(ledger, "trend-pullback", good, "x", T0 + S)
    stale = write_report(tmp_path, config_hash="0" * 64)
    with pytest.raises(pr.PromotionRefused, match="config hash"):
        pr.promote(ledger, "trend-pullback", stale, "x", APPROVED, T0 + 2 * S)


def test_unknown_strategy_and_bad_report(ledger: Ledger, tmp_path: Path) -> None:
    bad = tmp_path / "r.json"
    bad.write_text("[1, 2]")
    with pytest.raises(pr.PromotionRefused, match="unknown strategy"):
        pr.suspend(ledger, "trend-pullback", "x", T0)
    seed(ledger)
    with pytest.raises(pr.PromotionRefused, match="JSON object"):
        pr.mark_backtested(ledger, "trend-pullback", bad, "x", T0 + S)
    bad.write_text("{nope")
    with pytest.raises(pr.PromotionRefused, match="not valid JSON"):
        pr.mark_backtested(ledger, "trend-pullback", bad, "x", T0 + S)
    with pytest.raises(pr.PromotionRefused, match="not allowed"):
        pr.suspend(ledger, "trend-pullback", "x", T0 + S)  # DRAFT cannot be suspended
    assert pr.retire(ledger, "trend-pullback", "x", T0 + S).status is StrategyStatus.RETIRED


def test_missing_config_version_refuses(ledger: Ledger, tmp_path: Path) -> None:
    cv = ConfigVersion(
        recorded_at=T0, kind="strategy", config_hash="9" * 64, content={"other": True}
    )
    ledger.record(cv)
    ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused, match="config_hash"):
        pr.mark_backtested(ledger, "trend-pullback", report, "x", T0 + S)


def test_cli_strategy_commands(
    ledger_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from trading_system.__main__ import main

    engine = make_engine(ledger_url)
    seed(Ledger(engine))
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    report = write_report(tmp_path)
    assert main(["strategy", "status"]) == 0
    assert json.loads(capsys.readouterr().out)["trend-pullback"]["status"] == "DRAFT"
    args = ["--report", str(report), "--reason", "ok"]
    assert main(["strategy", "mark-backtested", "trend-pullback", *args]) == 0
    capsys.readouterr()
    assert main(["strategy", "promote", "trend-pullback", *args]) == 1  # not approved
    assert "not approved" in json.loads(capsys.readouterr().out)["refused"][0]
    assert main(["strategy", "thresholds-hash"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown == {"thresholds_sha256": CFG.thresholds_sha256(), "approved": False}
    assert main(["strategy", "suspend", "trend-pullback", "--reason", "x"]) == 1
    assert main(["strategy", "retire", "trend-pullback", "--reason", "done"]) == 0

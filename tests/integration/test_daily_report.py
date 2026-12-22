"""The daily paper-trading report: exact numbers for one owner (Cairo) day."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from models import modelkit
from test_ledger import T0, build_chain
from test_promotion_flow import APPROVED, STAMP, promote, write_report
from test_promotion_flow import T0 as PROMOTION_T0
from test_promotion_flow import seed as seed_confirmed

from trading_system.config.safety import SafetySettings
from trading_system.domain.decisions import RiskCheckResult, RiskDecision
from trading_system.domain.enums import ModelStatus, PositionStatus, RiskOutcome
from trading_system.domain.events import SystemEvent
from trading_system.governance import models as gm
from trading_system.governance import owner
from trading_system.governance.library import LibraryRow
from trading_system.governance.states import RuleStamp
from trading_system.ops.alerts import Alerter, CheckState, LogSink
from trading_system.ops.config import load_ops_config
from trading_system.ops.report import daily_report, render_markdown, telegram_summary
from trading_system.ops.service import Layout, build
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger

ROOT = Path(__file__).resolve().parents[2]
CAIRO = ZoneInfo("Africa/Cairo")
DAY = date(2026, 1, 1)  # Cairo day: 2025-12-31 22:00Z .. 2026-01-01 22:00Z
OPEN_HEADER = {"signed": True, "frozen": [], "kill_switch": False, "rules_sha256": "a" * 64}


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def seed(ledger: Ledger) -> None:
    chain = build_chain()
    for r in chain.records():
        ledger.record(r)
    risk = (chain.proposal.entry_price - chain.proposal.stop_price) * chain.position.amount
    ledger.record(
        chain.position.model_copy(
            update={
                "id": uuid.uuid4(),
                "recorded_at": T0 + timedelta(hours=5),
                "status": PositionStatus.CLOSED,
                "exit_price": Decimal("61200"),
                "realised_pnl": risk * 2,
            }
        )
    )
    for hours, equity in ((6, "101"), (11, "150")):  # 11 h = 23:00Z: the next Cairo day
        ledger.record(
            chain.snapshot.model_copy(
                update={
                    "id": uuid.uuid4(),
                    "recorded_at": T0 + timedelta(hours=hours),
                    "as_of": T0 + timedelta(hours=hours),
                    "cash": Decimal(equity),
                    "equity": Decimal(equity),
                    "available_cash": Decimal(equity),
                    "peak_equity": max(Decimal("102"), Decimal(equity)),
                }
            )
        )
    ledger.record(
        RiskDecision(
            recorded_at=T0 + timedelta(minutes=1),
            proposal_id=chain.proposal.id,
            config_version_id=chain.config.id,
            engine_version="1.0.0",
            outcome=RiskOutcome.REJECTED,
            checks=[
                RiskCheckResult(code="FUNDAMENTAL_BLOCK", passed=False, detail="x"),
                RiskCheckResult(code="SPREAD", passed=True, detail="ok"),
            ],
        )
    )
    ledger.record(
        chain.fundamentals.model_copy(
            update={
                "id": uuid.uuid4(),
                "recorded_at": T0 + timedelta(minutes=1),
                "pair": "ETH/USDT",
                "flags": {**chain.fundamentals.flags, "macro": "BLOCK"},
                "reasons": {**chain.fundamentals.reasons, "macro": "US CPI release"},
            }
        )
    )


def test_numbers_for_one_cairo_day(ledger: Ledger) -> None:
    seed(ledger)
    r = daily_report(
        ledger,
        DAY,
        CAIRO,
        strategy_keys=["trend-pullback"],
        health={"health.backups": CheckState("warning", "no ledger backup")},
        library=[],
        governance=OPEN_HEADER,
        now=T0 + timedelta(hours=12),
    )
    assert r.equity_start == Decimal("100") and r.equity_end == Decimal("101")
    assert r.day_pnl == Decimal("1")
    assert r.drawdown_pct == pytest.approx(Decimal("0.98"), abs=Decimal("0.01"))
    assert [(t["pair"], round(t["r"], 6)) for t in r.closed_trades] == [("BTC/USDT", 2.0)]
    assert r.decisions == {"APPROVED": 1, "REJECTED": 1}
    assert r.top_rejections == [("FUNDAMENTAL_BLOCK", 1)]
    assert r.fundamentals_blocks == {"ETH/USDT": "macro: US CPI release"}
    assert r.health == {"health.backups": "warning: no ledger backup"}
    md = render_markdown(r)
    assert "2026-01-01" in md and "not evidence of future profit" in md
    summary = telegram_summary(r)
    assert len(summary) <= 1000 and "+1.00 USDT" in summary


def test_empty_day_still_reports(ledger: Ledger) -> None:
    r = daily_report(
        ledger, DAY, CAIRO, strategy_keys=[], health={}, library=[], governance=OPEN_HEADER, now=T0
    )
    assert r.equity_start is None and r.decisions == {}
    md = render_markdown(r)
    assert "No decisions" in md and "paper trading only" in md.lower()
    assert "No PAPER strategy" in md and "dry-run clock not started" in md


def test_dry_run_clock_starts_at_paper(ledger: Ledger, tmp_path: Path) -> None:
    seed_confirmed(ledger)
    report = write_report(tmp_path)
    at = PROMOTION_T0 + timedelta(days=1)
    promote(ledger, report, "ok", APPROVED, at)

    def clock(now: datetime) -> tuple[object, str]:
        r = daily_report(
            ledger,
            DAY,
            CAIRO,
            strategy_keys=["trend-pullback"],
            health={},
            library=[],
            governance=OPEN_HEADER,
            now=now,
        )
        return r.strategies["trend-pullback"]["dry_run_day"], render_markdown(r)

    day, md = clock(at + timedelta(days=2))
    assert day == 3 and "dry-run day 3 of 56" in md
    owner.demote(ledger, "trend-pullback", "SUSPENDED", "x", at + timedelta(days=3), STAMP)
    day, md = clock(at + timedelta(days=4))
    assert day is None and "No PAPER strategy" in md


def test_report_job_wires_the_library(ledger: Ledger, ledger_url: str, tmp_path: Path) -> None:
    seed_confirmed(ledger)
    cfg = load_ops_config(ROOT / "config/ops/ops.yaml")
    engine = make_engine(ledger_url)
    layout = Layout(
        ROOT / "config",
        tmp_path / "user_data",
        tmp_path / "backups",
        tmp_path / "daily",
        tmp_path / "marketdata",
        reports_root=tmp_path,
    )
    safety = SafetySettings()
    scheduler = build(
        cfg,
        engine,
        ledger,
        layout,
        safety,
        Alerter(LogSink(), cfg.alert_repeat),
        ping=lambda url: True,
    )
    job = next(j for j in scheduler._jobs if j.name == "daily_report")
    result = job.run(datetime(2026, 1, 2, 6, tzinfo=CAIRO))
    engine.dispose()
    assert result.ok and "Governance: frozen" in result.alerts[0].text
    [md] = (tmp_path / "daily").glob("*.md")
    text = md.read_text()
    assert "## Governance" in text and "| trend-pullback |" in text


def test_daily_report_models_section(ledger: Ledger, tmp_path: Path) -> None:
    built = modelkit.ladder(ledger, tmp_path / "models", at=T0)
    art = built.artefacts["linear"]
    for hours, to in ((1, ModelStatus.CANDIDATE), (25, ModelStatus.RETIRED)):  # 25 h: next day
        gm.apply_model_transition(
            ledger,
            built.versions["linear"],
            art,
            to,
            trigger="rules",
            rule="model.test",
            reason="test  reason",
            evidence={},
            stamp=RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None),
            now=T0 + timedelta(hours=hours),
        )
    events = [
        (1, True, None),
        (2, False, None),
        (3, False, None),
        (4, False, "ArtefactError: gone"),
        (5, False, "inputs: a model input is missing or not finite"),
        (6, False, "boom"),
        (25, True, None),  # next Cairo day
    ]
    for hours, kept, fallback in events:
        ledger.record(
            SystemEvent(
                recorded_at=T0 + timedelta(hours=hours),
                kind="model.filter",
                payload={"kept": kept, "fallback": fallback},
            )
        )

    def build_report(library: list[LibraryRow]) -> str:
        r = daily_report(
            ledger,
            DAY,
            CAIRO,
            strategy_keys=[],
            health={},
            library=library,
            governance=OPEN_HEADER,
            now=T0 + timedelta(hours=12),
        )
        assert r.model_filter == {"kept": 1, "vetoed": 2, "blocked": 3}
        assert [t["to"] for t in r.model_changes] == ["CANDIDATE"]
        r.to_json()
        return render_markdown(r)

    pooled = {"group": "pooled", "lower_bound_r": -0.05}
    row = LibraryRow(
        key="trend-pullback",
        cells=[
            {"trend": "RANGE", "volatility": "LOW_VOLATILITY", **pooled},
            {
                "trend": "TREND_UP",
                "volatility": "LOW_VOLATILITY",
                "group": "TREND_UP/LOW_VOLATILITY",
                "lower_bound_r": 0.12,
            },
            {"trend": "TREND_UP", "volatility": "HIGH_VOLATILITY", **pooled},
        ],
        model={
            "name": art.name,
            "version": art.version,
            "rung": "linear",
            "status": "CANDIDATE",
            "raised_folds": None,
        },
    )
    md = build_report([row, LibraryRow(key="other")])
    assert "## Models today" in md
    assert (
        f"- 15:00 trend-pullback {art.name} {art.version}: RESEARCH → CANDIDATE (model.test): "
        "test reason"
    ) in md
    assert "- Model filter: kept 1, vetoed 2, blocked (model failed) 3" in md
    assert "| TREND_UP/LOW_VOLATILITY +0.120 R; pooled -0.050 R |" in md
    assert f"| {art.name} {art.version} (linear) CANDIDATE, raised folds n/a |" in md
    assert md.count("| n/a | n/a |\n") >= 1


def test_daily_report_without_models(ledger: Ledger) -> None:
    r = daily_report(
        ledger, DAY, CAIRO, strategy_keys=[], health={}, library=[], governance=OPEN_HEADER, now=T0
    )
    md = render_markdown(r)
    assert "- No model changes" in md
    assert "- Model filter: kept 0, vetoed 0, blocked (model failed) 0" in md

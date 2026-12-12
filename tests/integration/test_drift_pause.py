"""Drift pause: the job pauses only the drifting strategy, the pause survives restarts,
and only the owner clears it, with a reason."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from test_promotion_flow import APPROVED, RISK, T0, S, seed, write_report

from trading_system.domain.intelligence import StrategyDefinition
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.ops import drift
from trading_system.ops.config import load_ops_config
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion as pr

ROOT = Path(__file__).resolve().parents[2]
CFG = load_ops_config(ROOT / "config/ops/ops.yaml").drift
KEY = "trend-pullback"


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def promoted(ledger: Ledger, tmp_path: Path) -> StrategyDefinition:
    seed(ledger)
    report = write_report(tmp_path)
    pr.mark_backtested(ledger, KEY, report, "r", T0 + S)
    return pr.promote(ledger, KEY, report, "ok", APPROVED, *RISK, T0 + 2 * S)


def losses(row: StrategyDefinition, n: int, start: int = 1, key: str = KEY) -> list[TradeOutcome]:
    return [
        TradeOutcome(
            score=1.0,
            r_multiple=-1.0,
            strategy_key=key,
            regime="TREND_UP",
            version=row.version,
            closed_at=T0 + timedelta(hours=i),
        )
        for i in range(start, start + n)
    ]


def run_job(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, trades: list[TradeOutcome], at_hours: int
) -> Any:
    monkeypatch.setattr(drift, "trade_outcomes", lambda _l: trades)
    job = drift.drift_job(ledger, lambda: [KEY, "range-reversion"], CFG, Decimal("0.0025"))
    return job(T0 + timedelta(hours=at_hours))


def test_promotion_stores_holdout_metrics(ledger: Ledger, tmp_path: Path) -> None:
    row = promoted(ledger, tmp_path)
    event = pr._promotion_event(ledger, row)
    assert event is not None and event.payload["holdout_metrics"] == {"expectancy_r": 0.15}


def test_pause_clear_and_repause(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    row = promoted(ledger, tmp_path)
    assert run_job(ledger, monkeypatch, losses(row, 9), 10).alerts == []  # too few
    result = run_job(ledger, monkeypatch, losses(row, 10), 11)
    assert [a.key for a in result.alerts] == [f"drift.{KEY}"]
    assert "below the backtest" in drift.active_pauses(ledger, [row])[KEY]
    # still paused: the job does not pause again
    assert run_job(ledger, monkeypatch, losses(row, 11), 12).alerts == []
    # status untouched
    current = ledger.latest(StrategyDefinition, strategy_key=KEY)
    assert current is not None and current.status.value == "VALIDATED"
    with pytest.raises(pr.PromotionRefused, match="reason"):
        drift.clear_pause(ledger, KEY, " ", T0 + timedelta(hours=13))
    drift.clear_pause(ledger, KEY, "reviewed the trades", T0 + timedelta(hours=13))
    assert drift.active_pauses(ledger, [row]) == {}
    with pytest.raises(pr.PromotionRefused, match="not paused"):
        drift.clear_pause(ledger, KEY, "again", T0 + timedelta(hours=13))
    # After a clear the test starts over on trades closed after it: a few more losses
    # do not re-pause; a fresh window of ten does.
    assert run_job(ledger, monkeypatch, losses(row, 11), 14).alerts == []
    assert run_job(ledger, monkeypatch, losses(row, 15), 20).alerts == []  # 2 new trades
    assert run_job(ledger, monkeypatch, losses(row, 23), 24).alerts != []  # 10 new trades


def test_other_strategy_and_other_version_unaffected(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = promoted(ledger, tmp_path)
    run_job(ledger, monkeypatch, losses(row, 10), 11)
    other = row.model_copy(update={"strategy_key": "range-reversion"})
    assert drift.active_pauses(ledger, [other]) == {}
    newer = row.model_copy(update={"version": "1.1.0"})
    assert drift.active_pauses(ledger, [newer]) == {}


def test_trades_before_promotion_or_other_versions_are_ignored(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = promoted(ledger, tmp_path)
    old = [
        o.__class__(**{**o.__dict__, "closed_at": T0 - timedelta(days=1)}) for o in losses(row, 10)
    ]
    other = losses(row.model_copy(update={"version": "0.9.0"}), 10)
    assert run_job(ledger, monkeypatch, old + other, 11).alerts == []


def test_cli_clear_pause(
    ledger_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from trading_system.__main__ import main

    engine = make_engine(ledger_url)
    ledger = Ledger(engine)
    row = promoted(ledger, tmp_path)
    run_job(ledger, monkeypatch, losses(row, 10), 1)  # before the real "now" of the CLI
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    assert main(["strategy", "clear-pause", KEY, "--reason", "checked"]) == 0
    assert json.loads(capsys.readouterr().out) == {"strategy": KEY, "pause_cleared": True}
    assert main(["strategy", "clear-pause", KEY, "--reason", "checked"]) == 1
    assert "not paused" in json.loads(capsys.readouterr().out)["refused"][0]


def test_daily_report_shows_the_dry_run_clock_and_pause(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zoneinfo import ZoneInfo

    from trading_system.ops.report import daily_report, render_markdown, telegram_summary

    row = promoted(ledger, tmp_path)
    run_job(ledger, monkeypatch, losses(row, 10), 11)
    r = daily_report(
        ledger,
        (T0 + timedelta(days=3)).date(),
        ZoneInfo("Africa/Cairo"),
        strategy_keys=[KEY],
        health={},
        pauses=drift.active_pauses(ledger, [row]),
        now=T0 + timedelta(days=3, hours=1),
    )
    assert r.strategies[KEY]["dry_run_day"] == 4
    md = render_markdown(r)
    assert "dry-run day 4 of 56" in md and "PAUSED" in md
    assert "Paused by drift: trend-pullback" in telegram_summary(r)

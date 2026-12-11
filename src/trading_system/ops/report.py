"""Daily paper-trading report for the owner's day (Africa/Cairo by default). It reads the
ledger and changes nothing. Every report says it is paper trading and not evidence of
future profit."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, tzinfo
from decimal import Decimal
from typing import Any

from trading_system.domain.decisions import RiskDecision
from trading_system.domain.enums import PositionStatus, RiskOutcome, StrategyStatus
from trading_system.domain.execution import Position
from trading_system.domain.fundamentals import FundamentalAssessment
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.intelligence.evaluation.ledger_view import outcome_of
from trading_system.ops.alerts import CheckState
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.promotion import promoted_at

DISCLAIMER = (
    "Paper trading only (Binance Spot dry-run, simulated 100 USDT wallet). "
    "Results are not evidence of future profit."
)
DRY_RUN_WEEKS = 8


@dataclass(frozen=True)
class DailyReport:
    day: date
    tz: str
    equity_start: Decimal | None
    equity_end: Decimal | None
    day_pnl: Decimal | None
    week_pnl: Decimal | None
    drawdown_pct: Decimal | None
    open_positions: list[dict[str, Any]]
    closed_trades: list[dict[str, Any]]
    decisions: dict[str, int]
    top_rejections: list[tuple[str, int]]
    fundamentals_blocks: dict[str, str]
    strategies: dict[str, dict[str, Any]]
    health: dict[str, str]
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            k: (str(v) if isinstance(v, Decimal | date) else v) for k, v in asdict(self).items()
        }


def _bounds(day: date, tz: tzinfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(0), tzinfo=tz)
    return start, datetime.combine(day + timedelta(days=1), time(0), tzinfo=tz)


def _within(rows: Sequence[Any], end: datetime) -> list[Any]:
    return [r for r in rows if r.recorded_at < end]


def daily_report(
    ledger: Ledger,
    day: date,
    tz: tzinfo,
    *,
    strategy_keys: Sequence[str],
    health: Mapping[str, CheckState],
    pauses: Mapping[str, str],
    now: datetime,
) -> DailyReport:
    start, end = _bounds(day, tz)
    snaps = list(reversed(_within(ledger.recorded_since(PortfolioSnapshot, start), end)))
    before = [
        s
        for s in ledger.recorded_since(PortfolioSnapshot, start - timedelta(days=7))
        if s.recorded_at < start
    ]
    first = before[0] if before else (snaps[0] if snaps else None)
    last = snaps[-1] if snaps else first
    eq0 = first.equity if first else None
    eq1 = last.equity if last else None
    drawdown = (
        (last.peak_equity - last.equity) / last.peak_equity * 100
        if last and last.peak_equity > 0
        else None
    )
    closed = []
    for p in _within(ledger.recorded_since(Position, start), end):
        if p.status is not PositionStatus.CLOSED:
            continue
        o = outcome_of(ledger, p)
        closed.append(
            {
                "pair": p.pair,
                "pnl": str(p.realised_pnl),
                "r": None if o is None else o.r_multiple,
                "strategy": None if o is None else o.strategy_key,
            }
        )
    open_positions = [
        {
            "pair": p.pair,
            "amount": str(p.amount),
            "entry": str(p.avg_entry_price),
            "stop": str(p.stop_price),
        }
        for p in ledger.current_positions()
        if p.status is PositionStatus.OPEN and p.recorded_at < end
    ]
    decisions = _within(ledger.recorded_since(RiskDecision, start), end)
    outcomes = Counter(d.outcome.value for d in decisions)
    rejections: Counter[str] = Counter()
    for d in decisions:
        if d.outcome is not RiskOutcome.APPROVED:
            rejections.update(c.code for c in d.checks if not c.passed)
    blocks: dict[str, str] = {}
    for a in reversed(_within(ledger.recorded_since(FundamentalAssessment, start), end)):
        if a.blocking:
            blocks[a.pair] = "; ".join(f"{k}: {a.reasons.get(k, a.flags[k])}" for k in a.blocking)
    strategies: dict[str, dict[str, Any]] = {}
    for key in strategy_keys:
        row = ledger.latest(StrategyDefinition, strategy_key=key)
        if row is None:
            continue
        since = promoted_at(ledger, row) if row.status is StrategyStatus.VALIDATED else None
        strategies[key] = {
            "status": row.status.value,
            "version": row.version,
            "paused": pauses.get(key),
            "dry_run_day": None if since is None else (now - since).days + 1,
        }
    return DailyReport(
        day=day,
        tz=str(tz),
        equity_start=eq0,
        equity_end=eq1,
        day_pnl=None if eq0 is None or eq1 is None else eq1 - eq0,
        week_pnl=None if last is None else last.equity - last.week_start_equity,
        drawdown_pct=drawdown,
        open_positions=open_positions,
        closed_trades=closed,
        decisions=dict(outcomes),
        top_rejections=rejections.most_common(5),
        fundamentals_blocks=blocks,
        strategies=strategies,
        health={k: f"{v.level}: {v.detail}" for k, v in sorted(health.items()) if v.level != "ok"},
    )


def _money(v: Decimal | None) -> str:
    return "n/a" if v is None else f"{v:+.2f} USDT"


def _clock(r: DailyReport) -> list[str]:
    running = {k: v for k, v in r.strategies.items() if v["dry_run_day"] is not None}
    if not running:
        return ["No VALIDATED strategy — dry-run clock not started (no entries are possible)."]
    weeks = DRY_RUN_WEEKS * 7
    return [
        f"{k} {v['version']}: dry-run day {v['dry_run_day']} of {weeks}"
        for k, v in sorted(running.items())
    ]


def render_markdown(r: DailyReport) -> str:
    lines = [
        f"# Paper-trading report {r.day} ({r.tz})",
        "",
        f"_{DISCLAIMER}_",
        "",
        "## Wallet",
        f"- Equity: {r.equity_start if r.equity_start is not None else 'n/a'} → "
        f"{r.equity_end if r.equity_end is not None else 'n/a'} USDT "
        f"(day {_money(r.day_pnl)}, week {_money(r.week_pnl)})",
        f"- Drawdown from peak: {'n/a' if r.drawdown_pct is None else f'{r.drawdown_pct:.2f}%'}",
        f"- Open positions: {len(r.open_positions)}",
        *[
            f"  - {p['pair']}: {p['amount']} at {p['entry']}, stop {p['stop']}"
            for p in r.open_positions
        ],
        "",
        "## Trades closed",
        *(
            [
                f"- {t['pair']} ({t['strategy'] or '?'}): {t['pnl']} USDT"
                + ("" if t["r"] is None else f", {t['r']:+.2f} R")
                for t in r.closed_trades
            ]
            or ["- None"]
        ),
        "",
        "## Decisions",
        *([f"- {k}: {v}" for k, v in sorted(r.decisions.items())] or ["- No decisions"]),
        *(
            ["- Top refusal reasons: " + ", ".join(f"{c} ({n})" for c, n in r.top_rejections)]
            if r.top_rejections
            else []
        ),
        "",
        "## Fundamentals blocks",
        *([f"- {p}: {why}" for p, why in sorted(r.fundamentals_blocks.items())] or ["- None"]),
        "",
        "## Strategies",
        *(
            [
                f"- {k} {v['version']}: {v['status']}"
                + (f", PAUSED ({v['paused']})" if v["paused"] else "")
                for k, v in sorted(r.strategies.items())
            ]
            or ["- None recorded"]
        ),
        *[f"- {line}" for line in _clock(r)],
        "",
        "## Health",
        *([f"- {k}: {v}" for k, v in r.health.items()] or ["- All checks ok"]),
        "",
    ]
    return "\n".join(lines)


def telegram_summary(r: DailyReport) -> str:
    parts = [
        f"Daily paper report {r.day}: equity {r.equity_end if r.equity_end is not None else 'n/a'}"
        f" USDT, day {_money(r.day_pnl)}, week {_money(r.week_pnl)}.",
        f"Trades closed: {len(r.closed_trades)}. Open: {len(r.open_positions)}.",
        "Decisions: "
        + (", ".join(f"{k} {v}" for k, v in sorted(r.decisions.items())) or "none")
        + ".",
        *_clock(r),
    ]
    paused = [k for k, v in r.strategies.items() if v["paused"]]
    if paused:
        parts.append("Paused by drift: " + ", ".join(paused) + ".")
    if r.health:
        parts.append(f"Health issues: {len(r.health)} (see report).")
    parts.append("Paper trading only.")
    return " ".join(parts)[:1000]

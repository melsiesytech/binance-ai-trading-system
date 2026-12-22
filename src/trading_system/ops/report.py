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
from trading_system.domain.enums import PositionStatus, RiskOutcome
from trading_system.domain.events import SystemEvent
from trading_system.domain.execution import Position
from trading_system.domain.fundamentals import FundamentalAssessment
from trading_system.domain.governance import StrategyTransition
from trading_system.domain.intelligence import LIVE_STATUSES, StrategyDefinition
from trading_system.domain.models import ModelTransition
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.governance.library import LibraryRow
from trading_system.intelligence.evaluation.ledger_view import outcome_of
from trading_system.ops.alerts import CheckState
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.promotion import promoted_at

DISCLAIMER = (
    "Paper trading only (Binance Spot dry-run, simulated 100 USDT wallet). "
    "Results are not evidence of future profit."
)
DRY_RUN_WEEKS = 8
# the event the trading pipeline records when it applies an ACTIVE model to a candidate
_FILTER_EVENT = "model.filter"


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
    library: list[dict[str, Any]]
    governance: dict[str, Any]
    transitions: list[dict[str, str]]
    model_changes: list[dict[str, str]]
    model_filter: dict[str, int]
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


def _model_changes(ledger: Ledger, start: datetime, end: datetime, tz: tzinfo) -> list[Any]:
    return [
        {
            "time": f"{t.recorded_at.astimezone(tz):%H:%M}",
            "strategy": t.strategy_key,
            "model": t.name,
            "version": t.version,
            "from": t.from_status.value,
            "to": t.to_status.value,
            "rule": t.rule,
            "reason": " ".join(t.reason.split()),
        }
        for t in reversed(_within(ledger.recorded_since(ModelTransition, start), end))
    ]


def _model_filter(ledger: Ledger, start: datetime, end: datetime) -> dict[str, int]:
    """The day's ``model.filter`` events. A dropped candidate with a ``fallback`` reason was
    blocked because the model failed (D-95); without one the model vetoed it. Anything but
    ``kept: true`` counts as dropped."""
    counts = {"kept": 0, "vetoed": 0, "blocked": 0}
    for e in _within(ledger.recorded_since(SystemEvent, start, kind=_FILTER_EVENT), end):
        if e.payload.get("kept") is True:
            counts["kept"] += 1
        else:
            counts["blocked" if e.payload.get("fallback") else "vetoed"] += 1
    return counts


def daily_report(
    ledger: Ledger,
    day: date,
    tz: tzinfo,
    *,
    strategy_keys: Sequence[str],
    health: Mapping[str, CheckState],
    library: Sequence[LibraryRow],
    governance: Mapping[str, Any],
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
        since = promoted_at(ledger, row) if row.status in LIVE_STATUSES else None
        strategies[key] = {
            "status": row.status.value,
            "version": row.version,
            "dry_run_day": None if since is None else (now - since).days + 1,
        }
    transitions = [
        {
            "time": f"{t.recorded_at.astimezone(tz):%H:%M}",
            "strategy": t.strategy_key,
            "from": t.from_status.value,
            "to": t.to_status.value,
            "rule": t.rule,
            "reason": " ".join(t.reason.split()),
        }
        for t in reversed(_within(ledger.recorded_since(StrategyTransition, start), end))
    ]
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
        library=[row.to_json() for row in library],
        governance=dict(governance),
        transitions=transitions,
        model_changes=_model_changes(ledger, start, end, tz),
        model_filter=_model_filter(ledger, start, end),
    )


def _money(v: Decimal | None) -> str:
    return "n/a" if v is None else f"{v:+.2f} USDT"


def _clock(r: DailyReport) -> list[str]:
    running = {k: v for k, v in r.strategies.items() if v["dry_run_day"] is not None}
    if not running:
        return ["No PAPER strategy — dry-run clock not started (no entries are possible)."]
    weeks = DRY_RUN_WEEKS * 7
    return [
        f"{k} {v['version']}: dry-run day {v['dry_run_day']} of {weeks}"
        for k, v in sorted(running.items())
    ]


def _text(value: Any) -> str:
    return "n/a" if value is None else str(value)


def _r(value: Any) -> str:
    return f"{value:+.3f} R" if isinstance(value, int | float) else "n/a"


def _governance_lines(g: Mapping[str, Any]) -> list[str]:
    promotion = (
        ["- Promotion: FROZEN", *[f"  - {why}" for why in g["frozen"]]]
        if g["frozen"]
        else ["- Promotion: open"]
    )
    return [
        f"- Rules: {'signed' if g['signed'] else 'not signed'}",
        *promotion,
        f"- Kill switch: {'ON' if g['kill_switch'] else 'off'}",
    ]


def _regime_cells(cells: Sequence[Mapping[str, Any]] | None) -> str:
    """``<trend>/<vol> <bound> R`` per cell with its own bound; the pooled cells once."""
    if not cells:
        return "n/a"
    shown: dict[str, str] = {}
    for c in sorted(cells, key=lambda c: c["group"] == "pooled"):  # pooled last
        name = "pooled" if c["group"] == "pooled" else f"{c['trend']}/{c['volatility']}"
        shown[name] = f"{name} {_r(c['lower_bound_r'])}"
    return "; ".join(shown.values())


def _model_text(model: Mapping[str, Any] | None) -> str:
    if model is None:
        return "n/a"
    return (
        f"{model['name']} {model['version']} ({model['rung']}) {model['status']}, "
        f"raised folds {_text(model['raised_folds'])}"
    )


def _library_cells(row: Mapping[str, Any]) -> list[str]:
    status = _text(row["status"]) + (" (owner-forced)" if row["owner_forced"] else "")
    trial, parity = row["latest_trial"], row["parity"]
    return [
        row["key"],
        _text(row["version"]),
        status,
        "n/a" if row["since"] is None else row["since"][:10],
        _text(row["last_rule"]),
        _text(row["suspensions"]),
        f"{_text(row['family'])} ({_text(row['family_selecting_trials'])})",
        "n/a"
        if trial is None
        else f"{trial['engine']}: {_text(trial['trades'])} trades, "
        f"{_r(trial['expectancy_r'])}, lower {_r(trial['lower_bound_r'])}, "
        f"{trial['data_from']} to {trial['data_to']}",
        "n/a"
        if parity is None
        else f"{'pass' if parity['passed'] else 'FAIL'} "
        f"(match {_text(parity['match_share'])}, diff {_text(parity['expectancy_diff_r'])} R, "
        f"{parity['at'][:10]})",
        _text(row["gate_verdict"]),
        _text(row["reference_trades"]),
        f"{_text(row['dry_run_trades'])} trades, mean {_r(row['dry_run_mean_r'])}",
        _regime_cells(row["cells"]),
        _model_text(row["model"]),
    ]


_COLUMNS = (
    "Strategy",
    "Version",
    "Status",
    "Since",
    "Last rule",
    "Suspensions",
    "Family (trials)",
    "Latest trial",
    "Parity",
    "Gate",
    "Reference trades",
    "Dry-run",
    "Cells",
    "Model",
)


def _table_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"


def _library_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["- None recorded"]
    lines = [_table_row(_COLUMNS), _table_row(["---"] * len(_COLUMNS))]
    lines += [_table_row(_library_cells(row)) for row in rows]
    lines += [f"- {row['key']}: {note}" for row in rows for note in row["notes"]]
    states = [row for row in rows if row["by_market_state"]]
    if states:
        lines += ["", "### Results by market state", ""]
        lines += [
            f"- {row['key']}, {state}: {_text(v.get('trades'))} trades, "
            f"expectancy {_r(v.get('expectancy_r'))}"
            for row in states
            for state, v in sorted(row["by_market_state"].items())
        ]
    return lines


def _model_lines(r: DailyReport) -> list[str]:
    changes = [
        f"- {t['time']} {t['strategy']} {t['model']} {t['version']}: {t['from']} → {t['to']} "
        f"({t['rule']}): {t['reason']}"
        for t in r.model_changes
    ]
    counts = r.model_filter
    return [
        *(changes or ["- No model changes"]),
        f"- Model filter: kept {counts['kept']}, vetoed {counts['vetoed']}, "
        f"blocked (model failed) {counts['blocked']}",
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
        "## Governance",
        *_governance_lines(r.governance),
        "",
        "## Strategy changes today",
        *(
            [
                f"- {t['time']} {t['strategy']}: {t['from']} → {t['to']} ({t['rule']}): "
                f"{t['reason']}"
                for t in r.transitions
            ]
            or ["- None"]
        ),
        "",
        "## Models today",
        *_model_lines(r),
        "",
        "## Strategies",
        *(
            [f"- {k} {v['version']}: {v['status']}" for k, v in sorted(r.strategies.items())]
            or ["- None recorded"]
        ),
        *[f"- {line}" for line in _clock(r)],
        "",
        "## Strategy library",
        *_library_lines(r.library),
        "",
        "## Health",
        *([f"- {k}: {v}" for k, v in r.health.items()] or ["- All checks ok"]),
        "",
    ]
    return "\n".join(lines)


_TELEGRAM_CHANGES = 3
_RISK_REDUCING = frozenset({"SUSPENDED", "RETIRED"})


def telegram_summary(r: DailyReport) -> str:
    frozen = r.governance["frozen"]
    state = (
        f"frozen ({len(frozen)} reason{'' if len(frozen) == 1 else 's'})" if frozen else "signed"
    )
    # suspensions and retirements first (in time order), so the cut never drops one
    ordered = sorted(r.transitions, key=lambda t: t["to"] not in _RISK_REDUCING)
    changes = [f"{t['strategy']} {t['from']} → {t['to']} ({t['rule']})" for t in ordered]
    if len(changes) > _TELEGRAM_CHANGES:
        changes = [*changes[:_TELEGRAM_CHANGES], f"{len(changes) - _TELEGRAM_CHANGES} more"]
    parts = [
        f"Daily paper report {r.day}: equity {r.equity_end if r.equity_end is not None else 'n/a'}"
        f" USDT, day {_money(r.day_pnl)}, week {_money(r.week_pnl)}.",
        f"Governance: {state}." + (" KILL SWITCH ON." if r.governance["kill_switch"] else ""),
        *(["Changes: " + "; ".join(changes) + "."] if changes else []),
        f"Trades closed: {len(r.closed_trades)}. Open: {len(r.open_positions)}.",
        "Decisions: "
        + (", ".join(f"{k} {v}" for k, v in sorted(r.decisions.items())) or "none")
        + ".",
        *_clock(r),
    ]
    if r.health:
        parts.append(f"Health issues: {len(r.health)} (see report).")
    parts.append("Paper trading only.")
    return " ".join(parts)[:1000]

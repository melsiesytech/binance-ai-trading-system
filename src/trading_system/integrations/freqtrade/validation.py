"""``python -m trading_system validate``: research backtests and the validation report
(BACKTESTING_AND_VALIDATION.md).

For one strategy: an in-sample run (everything before the holdout), its trades split into
rolling 3-month windows, a stress run (fee and slippage multipliers from gate.yaml),
single and pairwise parameter perturbations (gate.yaml size, at the stress fee and
slippage), and — only with ``--holdout``, after every in-sample backtest succeeded — the
guarded holdout window (``evidence.holdout``: one access per spec hash, a capped
number per window, every request recorded in the ledger). Every backtest is registered as a
research trial. The report (schema 3) carries the raw per-trade R the Phase 8 evidence gate
is computed from, and that gate's verdict (``gate_v2``); ``strategy promote`` recomputes it
and never trusts the report's own. The report is not evidence of future profit, and every
gate threshold is provisional until the owner signs it. It never changes a strategy's
status.

Metrics, the gate and the report are plain functions over ``TradeResult`` values; only
``run_backtest`` touches Freqtrade.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

from trading_system.domain.enums import RegimeLabel
from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import PARITY_NOT_RUN, evaluate_gate
from trading_system.evidence.holdout import (
    anchor_end,
    current_window,
    refusal_reason,
    request_access,
)
from trading_system.evidence.inputs import (
    PHASE_11,
    SCHEMA,
    candidate_daily_r,
    daily_csv,
    gate_inputs_from,
    has_live,
    perturbations,
    window_bounds,
)
from trading_system.evidence.stats import (
    Insufficient,
    TradeR,
    expectancy_lower_bound,
    typical_year_drawdown,
)
from trading_system.evidence.trials import family_of, register_trial, spec_hash
from trading_system.intelligence.selection import Evidence, EvidenceEntry
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.registry import with_params

if TYPE_CHECKING:
    from sqlalchemy import Engine

    from trading_system.evidence.gate import GateConfig

BASE_FEE = 0.001  # Binance taker, per side (STRATEGY_BASELINES.md)
BASE_SLIPPAGE = 0.0005  # per side
FEE_STRESS = 2.0  # markdown fallback for reports without "costs"; runs use gate.yaml
SLIPPAGE_STRESS = 3.0
MONTE_CARLO_RUNS = 1000
DISCLAIMER = (
    "This report is research output. A backtest is not evidence of future profit. "
    "Gate thresholds are provisional, owner to approve; promotion is a manual, logged "
    "owner decision."
)
PROVISIONAL = "provisional, owner to approve"
# gate_v2 checks that need the holdout; every other check is an in-sample check
HOLDOUT_CHECKS = frozenset({"holdout_trades", "holdout_present", "holdout_expectancy"})
BASELINE_CHECK = "one_slot_vs_baseline"
SYSTEM_COMPARISON_PENDING = (
    f"{PHASE_11}: a strategy is PAPER or VALIDATED and is not compared with this one, "
    "so this verdict cannot be PASS"
)
REQUIRED_METRICS = (
    "trades",
    "net_return",
    "max_drawdown",
    "profit_factor",
    "expectancy_r",
    "expectancy_usdt",
    "sharpe",
    "sortino",
    "win_loss",
    "avg_duration_hours",
    "trades_per_month",
    "exposure",
    "turnover",
    "fees",
    "slippage",
    "share_positive_months",
    "per_regime",
    "rejected_by_check",
    "monte_carlo_drawdown",
    "max_trade_share",
    "benchmarks",
)


@dataclass(frozen=True)
class TradeResult:
    pair: str
    strategy_key: str
    regime: str
    opened: datetime
    closed: datetime
    profit_abs: float  # net of fees and of any slippage applied
    stake: float
    fees: float
    risk_usdt: float | None  # amount × (entry − stop) at entry: 1 R
    exit_reason: str
    slippage: float = 0.0
    volatility: str = "UNCERTAIN"  # the volatility label at entry (regime cells)
    # fill prices and coin amount, for the dashboard's trade list; no metric reads them
    entry_price: float | None = None
    exit_price: float | None = None
    amount: float | None = None

    @property
    def r_multiple(self) -> float | None:
        if self.risk_usdt is None or self.risk_usdt <= 0:
            return None
        return self.profit_abs / self.risk_usdt


def apply_slippage(trades: Iterable[TradeResult], per_side: float) -> list[TradeResult]:
    """Freqtrade fills at the candle price; charge ``per_side`` of the stake on entry and
    again on exit."""
    out = []
    for t in trades:
        cost = 2 * per_side * t.stake
        out.append(
            dataclasses.replace(t, profit_abs=t.profit_abs - cost, slippage=t.slippage + cost)
        )
    return out


def _max_drawdown(profits: Sequence[float], start_equity: float) -> float:
    equity = start_equity + np.cumsum(np.asarray(profits, dtype=float))
    peaks = np.maximum.accumulate(np.concatenate([[start_equity], equity]))[1:]
    return float(np.max((peaks - equity) / peaks)) if len(equity) else 0.0


def _typical_year_drawdown(
    trades: Sequence[TradeResult], start_equity: float, start: datetime, end: datetime
) -> float:
    ordered = sorted(trades, key=lambda t: t.closed)
    equity = start_equity + np.cumsum([t.profit_abs for t in ordered])
    closes = [t.closed for t in ordered]
    return typical_year_drawdown(closes, equity.tolist(), start_equity, start, end)


def _ratio(mean: float, spread: float) -> float | None:
    return None if spread <= 0 or not math.isfinite(spread) else mean / spread * math.sqrt(365)


def _daily_returns(
    trades: Sequence[TradeResult], start_equity: float, start: datetime, end: datetime
) -> pd.Series:
    # midnight-aligned: trades are bucketed by UTC day, and data may start mid-day
    first = pd.Timestamp(start).floor("1D")
    last = pd.Timestamp(end).ceil("1D")
    days = pd.date_range(first, last, freq="1D", inclusive="left")
    pnl = pd.Series(0.0, index=days)
    for t in trades:
        day = pd.Timestamp(t.closed).floor("1D")
        if day in pnl.index:
            pnl[day] += t.profit_abs
    equity = start_equity + pnl.cumsum()
    previous = equity.shift(1).fillna(start_equity)
    return pnl / previous


def compute_metrics(
    trades: Sequence[TradeResult],
    start_equity: float,
    start: datetime,
    end: datetime,
    btc: tuple[float, float] | None,
    rejected: Counter[str],
    seed: int = 0,
) -> dict[str, Any]:
    ordered = sorted(trades, key=lambda t: (t.closed, t.opened))
    profits = [t.profit_abs for t in ordered]
    wins = [p for p in profits if p > 0]
    losses = [p for p in profits if p <= 0]
    gross_win, gross_loss = sum(wins), -sum(losses)
    net = sum(profits)
    rs = [t.r_multiple for t in ordered if t.r_multiple is not None]
    hours = max((end - start).total_seconds() / 3600, 1.0)
    months = max(hours / (24 * 30.44), 1e-9)
    daily = _daily_returns(ordered, start_equity, start, end)
    downside = daily[daily < 0]
    month_index = pd.period_range(start, end - timedelta(seconds=1), freq="M")
    by_month = {m: 0.0 for m in month_index}
    for t in ordered:
        m = pd.Period(t.closed.replace(tzinfo=None), freq="M")
        if m in by_month:
            by_month[m] += t.profit_abs
    rng = np.random.default_rng(seed)
    mc = (
        [
            _max_drawdown(rng.permutation(profits).tolist(), start_equity)
            for _ in range(MONTE_CARLO_RUNS)
        ]
        if profits
        else [0.0]
    )
    per_regime: dict[str, dict[str, Any]] = {}
    for regime in sorted({t.regime for t in ordered}):
        group = [t for t in ordered if t.regime == regime]
        group_r = [t.r_multiple for t in group if t.r_multiple is not None]
        per_regime[regime] = {
            "trades": len(group),
            "net": sum(t.profit_abs for t in group),
            "expectancy_r": float(np.mean(group_r)) if group_r else None,
        }
    return {
        "trades": len(ordered),
        "net_return": net / start_equity,
        "max_drawdown": _max_drawdown(profits, start_equity),
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else None,
        "expectancy_r": float(np.mean(rs)) if rs else None,
        "expectancy_usdt": net / len(ordered) if ordered else None,
        "sharpe": _ratio(float(daily.mean()), float(daily.std(ddof=1))) if len(daily) > 1 else None,
        "sortino": _ratio(float(daily.mean()), float(np.sqrt((downside**2).mean())))
        if len(downside)
        else None,
        "win_loss": {
            "wins": len(wins),
            "losses": len(losses),
            "avg_win": float(np.mean(wins)) if wins else None,
            "avg_loss": float(np.mean(losses)) if losses else None,
            "largest_win": max(wins) if wins else None,
            "largest_loss": min(losses) if losses else None,
        },
        "avg_duration_hours": float(
            np.mean([(t.closed - t.opened).total_seconds() / 3600 for t in ordered])
        )
        if ordered
        else None,
        "trades_per_month": len(ordered) / months,
        "exposure": sum((t.closed - t.opened).total_seconds() / 3600 for t in ordered) / hours,
        "turnover": sum(2 * t.stake for t in ordered) / start_equity,
        "fees": sum(t.fees for t in ordered),
        "slippage": sum(t.slippage for t in ordered),
        "share_positive_months": (
            sum(1 for v in by_month.values() if v > 0) / len(by_month) if by_month else None
        ),
        "per_regime": per_regime,
        "rejected_by_check": dict(sorted(rejected.items())),
        "monte_carlo_drawdown": {
            "runs": MONTE_CARLO_RUNS,
            "p50": float(np.percentile(mc, 50)),
            "p95": float(np.percentile(mc, 95)),
            "p99": float(np.percentile(mc, 99)),
        },
        "max_trade_share": max(wins) / net if wins and net > 0 else None,
        "benchmarks": {
            "cash": 0.0,
            "buy_and_hold_btc": (btc[1] / btc[0] - 1) if btc else None,
        },
    }


def windows(
    trades: Sequence[TradeResult], start: datetime, end: datetime, months: int = 3
) -> list[dict[str, Any]]:
    """Consecutive calendar windows of ``months`` months. The baselines have no fitted
    state, so each window is the out-of-sample test of rules fixed beforehand."""
    out = []
    for lo, hi in window_bounds(start, end, months):  # the same windows promotion uses
        group = [t for t in trades if lo <= t.closed < hi]
        rs = [t.r_multiple for t in group if t.r_multiple is not None]
        out.append(
            {
                "start": lo.isoformat(),
                "end": hi.isoformat(),
                "trades": len(group),
                "net": sum(t.profit_abs for t in group),
                "expectancy_r": float(np.mean(rs)) if rs else None,
            }
        )
    return out


def gate(
    base: dict[str, Any], stressed: dict[str, Any], periods: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The promotion gate of BACKTESTING_AND_VALIDATION.md. Reported, never applied."""
    positive = sum(1 for w in periods if (w["expectancy_r"] or 0) > 0)
    pf, dd, share = stressed["profit_factor"], stressed["max_drawdown"], base["max_trade_share"]
    rows = [
        ("profit_factor_stressed", "> 1.2", pf, pf is not None and pf > 1.2),
        ("max_drawdown", "< 5%", dd, dd < 0.05),
        ("min_trades", ">= 50", base["trades"], base["trades"] >= 50),
        ("positive_periods", ">= 2 windows with positive expectancy", positive, positive >= 2),
        ("max_trade_share", "<= 25% of net profit", share, share is not None and share <= 0.25),
    ]
    return [
        {"check": c, "threshold": t, "measured": m, "passed": bool(p), "status": PROVISIONAL}
        for c, t, m, p in rows
    ]


_report_gate = gate  # run_validation's ``gate`` parameter (the evidence gate) shadows it


def evidence_entries(trades: Sequence[TradeResult]) -> list[EvidenceEntry]:
    """Expectancy in R per strategy and regime; trades without a regime are skipped."""
    trades = [t for t in trades if t.regime in RegimeLabel.__members__]
    out = []
    for key, regime in sorted({(t.strategy_key, t.regime) for t in trades}):
        rs = [
            t.r_multiple
            for t in trades
            if t.strategy_key == key and t.regime == regime and t.r_multiple is not None
        ]
        if rs:
            out.append(
                EvidenceEntry(
                    strategy_key=key,
                    regime=regime,  # type: ignore[arg-type]
                    expectancy_r=float(np.mean(rs)),
                    trades=len(rs),
                )
            )
    return out


def write_evidence(path: Path, trades: Sequence[TradeResult], basis: str) -> Evidence:
    """Per strategy and regime expectancy in R, merged into ``path``: entries for the
    strategies in ``trades`` are replaced, others kept."""
    trades = [t for t in trades if t.regime in RegimeLabel.__members__]  # no lineage: skip
    keys = {t.strategy_key for t in trades}
    kept: list[EvidenceEntry] = []
    if path.is_file():
        kept = [
            e
            for e in Evidence.model_validate_json(path.read_text()).entries
            if e.strategy_key not in keys
        ]
    fresh = evidence_entries(trades)
    evidence = Evidence(
        entries=tuple(kept + fresh), basis=basis, generated_at=datetime.now(UTC).isoformat()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(evidence.model_dump_json(indent=2))
    return evidence


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return "n/a" if value is None else str(value)


def _fundamentals_coverage(
    base_config: dict[str, Any], start: datetime, end: datetime
) -> dict[str, str]:
    """Which fundamentals categories the backtest range has point-in-time data for."""
    from trading_system.intelligence.fundamentals import coverage, load_sources, source_paths

    paths = source_paths(
        _config_dir() / "fundamentals", Path(base_config["user_data_dir"]) / "fundamentals"
    )
    return coverage(load_sources(paths), start, end)


def _parity_hint(report: dict[str, Any], checks: Sequence[dict[str, Any]]) -> list[str]:
    """When the parity check has not run for this spec, the command that records it."""
    if not any(c["check"] == "parity" and c["measured"] == PARITY_NOT_RUN for c in checks):
        return []
    return [
        "Parity (gate item 6) has not been run for this exact spec. Record it on in-sample "
        "candles with `python -m trading_system research parity "
        f"--strategy {report['strategy']} --from <YYYYMMDD> --to <YYYYMMDD>`.",
        "",
    ]


def render_markdown(report: dict[str, Any]) -> str:
    base, stressed = report["base"], report["stressed"]
    costs = report.get("costs") or {}
    fee_x = costs.get("stress_fee_multiplier", FEE_STRESS)
    slip_x = costs.get("stress_slippage_multiplier", SLIPPAGE_STRESS)
    lines = [
        f"# Validation report: {report['strategy']} {report['version']}",
        "",
        f"> {DISCLAIMER}",
        "",
        f"Generated {report['generated_at']}. Costs: fee {BASE_FEE:.2%} and slippage "
        f"{BASE_SLIPPAGE:.2%} per side; stress: fee ×{fee_x:g}, slippage ×{slip_x:g}.",
        "",
    ]
    gate_v2 = report.get("gate_v2")
    if gate_v2 is not None:
        lines += [
            f"## Evidence gate (Phase 8): {gate_v2['verdict']}",
            "",
            *([f"Evaluation failed: {gate_v2['error']}", ""] if gate_v2.get("error") else []),
            *([f"Reason: {gate_v2['reason']}", ""] if gate_v2.get("reason") else []),
            "Recomputed from the raw trades by `strategy promote`; thresholds in "
            "config/intelligence/gate.yaml (provisional until signed).",
            "",
            "| Check | Threshold | Measured | Passed |",
            "|---|---|---|---|",
            *[
                f"| {c['check']} | {c['threshold']} | {_fmt(c['measured'])} | {c['passed']} |"
                for c in gate_v2["checks"]
            ],
            "",
            *_parity_hint(report, gate_v2["checks"]),
        ]
    summary = report.get("in_sample_checks")
    if summary is not None:
        lines += [
            f"### In-sample checks (every check except the holdout ones): "
            f"{'all passed' if summary['all_passed'] else 'not all passed'}",
            "",
            f"- Passed: {', '.join(summary['passed']) or 'none'}",
            f"- Failed: {', '.join(summary['failed']) or 'none'}",
            "",
        ]
    lines += [
        "## Earlier gate (D-31, superseded; shown for continuity)",
        "",
        "| Check | Threshold | Measured | Passed | Status |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {g['check']} | {g['threshold']} | {_fmt(g['measured'])} | {g['passed']} | "
        f"{g['status']} |"
        for g in report["gate"]
    ]
    coverage = report.get("fundamentals") or {}
    if coverage:
        lines += [
            "",
            "## Fundamentals coverage",
            "",
            "Block-only fundamentals apply where point-in-time data covers the range; "
            "elsewhere the backtest ran without them.",
            "",
            "| Category | Coverage |",
            "|---|---|",
            *[f"| {k} | {v} |" for k, v in coverage.items()],
        ]
    lines += [
        "",
        "## Metrics (base costs | stressed costs)",
        "",
        "| Metric | Base | Stressed |",
        "|---|---|---|",
    ]
    for key in REQUIRED_METRICS:
        if isinstance(base.get(key), dict):
            continue
        lines.append(f"| {key} | {_fmt(base.get(key))} | {_fmt(stressed.get(key))} |")
    for key in (
        "win_loss",
        "per_regime",
        "rejected_by_check",
        "monte_carlo_drawdown",
        "benchmarks",
    ):
        lines += [
            "",
            f"### {key}",
            "",
            "```json",
            json.dumps(base[key], indent=2, default=str),
            "```",
        ]
    lines += [
        "",
        "## Rolling windows",
        "",
        "| Start | End | Trades | Net USDT | Expectancy R |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {w['start'][:10]} | {w['end'][:10]} | {w['trades']} | {_fmt(w['net'])} | "
        f"{_fmt(w['expectancy_r'])} |"
        for w in report["windows"]
    ]
    lines += [
        "",
        "## Parameter sensitivity (±20%, single parameters, stressed costs)",
        "",
        f"Each run at fee ×{fee_x:g} and slippage ×{slip_x:g} (the perturbation runs of the "
        "evidence gate; pairwise runs are in the JSON report).",
        "",
        "| Parameter | Value | Trades | Net return | Profit factor |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {s['parameter']} | {_fmt(s['value'])} | {s['trades']} | {_fmt(s['net_return'])} | "
        f"{_fmt(s['profit_factor'])} |"
        for s in report["sensitivity"]
    ]
    holdout = report.get("holdout")
    lines += ["", "## Holdout", ""]
    if holdout is None:
        lines.append("Not run (use `--holdout`; it is granted once per strategy spec).")
    else:
        lines += [
            f"Label: **{holdout['label']}**",
            "",
            "```json",
            json.dumps(holdout["metrics"], indent=2, default=str),
            "```",
        ]
    return "\n".join(lines) + "\n"


# --- Freqtrade runs -----------------------------------------------------------------------


def require_ledger(ledger: Any) -> Any:
    """A research run without its ledger (pipeline failed to start) would report zero
    trades as if that were a result: refuse instead."""
    if ledger is None:
        raise RuntimeError("the research pipeline did not start: no ledger, no report")
    return ledger


@dataclass(frozen=True)
class RunOutput:
    trades: list[TradeResult]
    rejected: Counter[str]
    ledger_url: str | None


def run_backtest(
    base_config: dict[str, Any],
    strategy_key: str | None,
    timerange: str,
    *,
    params: dict[str, float] | None = None,
    fee: float = BASE_FEE,
    grammar: Mapping[str, Any] | None = None,
) -> RunOutput:
    """One research backtest of ConductorStrategy restricted to ``strategy_key``; with
    ``grammar`` (a rule-block spec as data) it runs that spec instead of the module. With
    ``strategy_key`` None every registered strategy competes for the one slot, as in the bot
    (``params`` and ``grammar`` need a key)."""
    from freqtrade.enums import RunMode
    from freqtrade.optimize.backtesting import Backtesting

    from trading_system.domain.decisions import RiskDecision, TradeProposal
    from trading_system.domain.enums import RiskOutcome

    if strategy_key is None and (params or grammar is not None):
        raise ValueError("params and grammar need a strategy key")
    cfg = copy.deepcopy(base_config)
    section: dict[str, Any] | None = None
    if strategy_key is not None:
        section = {"strategy": strategy_key, "params": params or {}}
        if grammar is not None:
            section["grammar"] = dict(grammar)
    cfg.update(
        {
            "runmode": RunMode.BACKTEST,
            "strategy": "ConductorStrategy",
            "timerange": timerange,
            "fee": fee,
            "export": "none",
            "backtest_cache": "none",
            "trading_system_research": section,  # None: the whole registry
        }
    )
    from freqtrade.configuration import TimeRange

    cfg["timerange"] = timerange
    TimeRange.parse_timerange(timerange)  # fail early on a bad range
    from trading_system.integrations.freqtrade import fail_closed

    errors_before = fail_closed.triggered()
    bt = Backtesting(cfg)
    bt.start()
    errors = Counter(fail_closed.triggered())
    errors.subtract(errors_before)
    strat = bt.strategylist[0]
    raw = bt.results["strategy"]["ConductorStrategy"]["trades"]
    ledger = require_ledger(strat.ledger)
    trades: list[TradeResult] = []
    for t in raw:
        opened = pd.Timestamp(t["open_date"]).to_pydatetime()
        closed = pd.Timestamp(t["close_date"]).to_pydatetime()
        regime, volatility, risk = "UNKNOWN", "UNCERTAIN", None
        key = TradeProposal.key_for(
            t["enter_tag"],
            strat.registry[t["enter_tag"]].definition.version,
            t["pair"],
            strat.timeframe,
            strat.risk_bridge.signal_candle(opened),
        )
        proposal = ledger.latest(TradeProposal, idempotency_key=key)
        if proposal is not None:
            decision = ledger.latest(RiskDecision, proposal_id=proposal.id)
            if decision is not None:
                record = ledger.lineage(decision.id).regime
                regime = record.label.value
                if record.volatility is not None:
                    volatility = record.volatility.value
            risk = float(t["amount"]) * float(proposal.entry_price - proposal.stop_price)
        fees = float(t.get("fee_open", 0) or 0) * float(t["stake_amount"]) + float(
            t.get("fee_close", 0) or 0
        ) * float(t["amount"]) * float(t["close_rate"])
        trades.append(
            TradeResult(
                pair=t["pair"],
                strategy_key=t["enter_tag"],
                regime=regime,
                volatility=volatility,
                opened=opened,
                closed=closed,
                profit_abs=float(t["profit_abs"]),
                stake=float(t["stake_amount"]),
                fees=fees,
                risk_usdt=risk,
                exit_reason=str(t["exit_reason"]),
                entry_price=float(t["open_rate"]),
                exit_price=float(t["close_rate"]),
                amount=float(t["amount"]),
            )
        )
    rejected: Counter[str] = Counter()
    for d in ledger.recorded_since(RiskDecision, datetime(1970, 1, 1, tzinfo=UTC)):
        if d.outcome is not RiskOutcome.APPROVED:
            rejected.update(c.code for c in d.checks if not c.passed)
    _refuse_broken_run(timerange, {k: n for k, n in errors.items() if n > 0}, rejected)
    return RunOutput(trades=trades, rejected=rejected, ledger_url=strat.ledger_url)


class ResearchRunBroken(RuntimeError):
    """A research backtest whose numbers cannot be trusted (see ``_refuse_broken_run``)."""


def _refuse_broken_run(timerange: str, errors: dict[str, int], rejected: Counter[str]) -> None:
    """In dry-run an error or a ledger/Freqtrade disagreement only blocks new entries
    (fail closed). In a research backtest the same thing silently removes every later
    trade from the evidence (owner's run, 2026-12-12: trading stopped after 3 of 30
    months), so the backtest is refused instead of reported."""
    problems = [f"{name} failed {n}x" for name, n in sorted(errors.items())]
    if rejected.get("STATE_CONSISTENT"):
        problems.append(
            f"ledger and Freqtrade disagreed on {rejected['STATE_CONSISTENT']} decisions"
        )
    if problems:
        raise ResearchRunBroken(
            f"backtest {timerange} is not valid evidence: "
            + "; ".join(problems)
            + ". See the fail_closed_triggered log lines."
        )


def _range(lo: datetime, hi: datetime) -> str:
    return f"{lo:%Y%m%d}-{hi:%Y%m%d}"


# spawn, not fork: this process may already run threads (Freqtrade, SQLAlchemy), and a
# forked child can deadlock on a lock one of them held. Each worker starts fresh and is
# reused for the next backtest.
_START_METHOD = "spawn"


@dataclass(frozen=True)
class BacktestSpec:
    """One research backtest of a validation run; see ``run_backtest``."""

    timerange: str
    params: dict[str, float] | None = None
    fee: float = BASE_FEE
    grammar: Mapping[str, Any] | None = None


def _run_spec(base_config: dict[str, Any], strategy_key: str, spec: BacktestSpec) -> RunOutput:
    extra: dict[str, Any] = {} if spec.grammar is None else {"grammar": spec.grammar}
    return run_backtest(
        base_config, strategy_key, spec.timerange, params=spec.params, fee=spec.fee, **extra
    )


def run_backtests(
    base_config: dict[str, Any], strategy_key: str, specs: Sequence[BacktestSpec], jobs: int = 1
) -> list[RunOutput]:
    """Run independent backtests, results in the order of ``specs``. Each backtest writes
    its own research ledger, so they can run side by side: ``jobs`` > 1 uses that many
    worker processes (one CPU core each). ``jobs=1`` runs them one by one in this process.
    The results do not depend on ``jobs``."""
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    if jobs == 1 or len(specs) < 2:
        return [_run_spec(base_config, strategy_key, s) for s in specs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(
        max_workers=min(jobs, len(specs)), mp_context=mp.get_context(_START_METHOD)
    ) as pool:
        futures = [pool.submit(_run_spec, base_config, strategy_key, s) for s in specs]
        return [f.result() for f in futures]


def _btc(datadir: Path, lo: datetime, hi: datetime) -> tuple[float, float] | None:
    path = datadir / "BTC_USDT-1h.feather"
    if not path.is_file():
        return None
    df = pd.read_feather(path)
    window = df[(df["date"] >= pd.Timestamp(lo)) & (df["date"] < pd.Timestamp(hi))]
    if window.empty:
        return None
    return float(window["close"].iloc[0]), float(window["close"].iloc[-1])


def _first_date(datadir: Path, pairs: Iterable[str]) -> datetime:
    starts = []
    for pair in pairs:
        path = datadir / f"{pair.replace('/', '_')}-1h.feather"
        if path.is_file():
            starts.append(pd.read_feather(path, columns=["date"])["date"].min())
    if not starts:
        raise FileNotFoundError(f"no 1h feather data in {datadir}")
    first: datetime = pd.Timestamp(max(starts)).to_pydatetime()
    return first


def _r_rows(trades: Sequence[TradeResult]) -> list[dict[str, Any]]:
    """``{pair, closed, r, regime, volatility}`` of every trade with an R; trades without one
    are left out."""
    return [
        {
            "pair": t.pair,
            "closed": t.closed.isoformat(),
            "r": r,
            "regime": t.regime,
            "volatility": t.volatility,
        }
        for t in trades
        if (r := t.r_multiple) is not None
    ]


def _trade_r(trades: Sequence[TradeResult]) -> list[TradeR]:
    return [TradeR(t.pair, t.closed, r) for t in trades if (r := t.r_multiple) is not None]


def _mean_r(trades: Sequence[TradeResult]) -> float | None:
    rs = [r for t in trades if (r := t.r_multiple) is not None]
    return float(np.mean(rs)) if rs else None


def _finite(value: Any) -> Any:
    """JSON without NaN or infinity: a non-finite float is written as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _provisional_max_drawdown() -> Decimal:
    from trading_system.config.risk import load_risk_config

    return load_risk_config(_config_dir() / "risk" / "provisional.yaml").max_drawdown


def in_sample_summary(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Which gate_v2 checks that do not need the holdout passed: a strategy validated
    without ``--holdout`` that passes all of them is distinguishable from a bad one. With no
    checks (evaluation failed) nothing passed."""
    rows = [c for c in checks if c["check"] not in HOLDOUT_CHECKS]
    return {
        "all_passed": bool(rows) and all(c["passed"] for c in rows),
        "passed": [c["check"] for c in rows if c["passed"]],
        "failed": [c["check"] for c in rows if not c["passed"]],
    }


def _system_comparison_pending(gate_v2: dict[str, Any]) -> dict[str, Any]:
    """gate_v2 while VALIDATED strategies exist (no ``--holdout``): the baseline check
    fails as not built, and the verdict is INSUFFICIENT (evidence missing, never PASS)."""
    checks = [
        {**c, "measured": SYSTEM_COMPARISON_PENDING, "passed": False}
        if c["check"] == BASELINE_CHECK
        else c
        for c in gate_v2["checks"]
    ]
    return {"verdict": "INSUFFICIENT", "reason": SYSTEM_COMPARISON_PENDING, "checks": checks}


def run_validation(
    base_config: dict[str, Any],
    strategy_key: str,
    end: datetime,
    *,
    holdout: bool,
    out_dir: Path,
    registry: dict[str, Any],
    ledger: Ledger,
    gate: GateConfig,
    start_equity: float = 100.0,
    now: datetime | None = None,
    jobs: int = 1,
    risk_max_drawdown: Decimal | None = None,
) -> dict[str, Any]:
    """In-sample is data start .. holdout window start; the holdout is the current window
    of the guard. With ``holdout``: a spec or window the guard would refuse is refused (and
    recorded) before any backtest runs; otherwise the in-sample backtests (base, stressed,
    perturbations) run first, and only after they all succeed is access requested and
    recorded, and then the two holdout backtests run. A crash before that spends no look.

    While a strategy is VALIDATED (the system comparison is Phase 11), ``holdout`` raises
    ``NotImplementedError`` before anything runs; without it the run goes on and ``gate_v2``
    is INSUFFICIENT with a reason saying so.

    The perturbations run at the stress fee with stressed slippage (spec 6.4 item 5: the
    item-2 stress level). Every backtest (base, stressed, each perturbation, holdout) is
    registered as a research trial; only the base in-sample run is selecting. The report
    (schema 3) carries the raw per-trade R the evidence gate is computed from, that gate's
    verdict (``gate_v2``) and ``in_sample_checks`` (which non-holdout checks passed).
    ``risk_max_drawdown`` defaults to config/risk/provisional.yaml. The rolling windows are
    gate.yaml ``robustness.window_months`` long, the same windows promotion recomputes. The
    JSON and markdown reports are named per run (``<key>-<version>-YYYYmmddTHHMMSS``) and
    are written even when the gate evaluation fails (``gate_v2`` then says ERROR)."""
    at = now or datetime.now(UTC)
    risk_dd = _provisional_max_drawdown() if risk_max_drawdown is None else risk_max_drawdown
    item = registry[strategy_key]
    version = item.definition.version
    config_hash = item.config_version.config_hash
    code_hash = item.definition.code_hash
    spec = spec_hash(strategy_key, version, config_hash, code_hash)
    datadir = Path(base_config["datadir"])
    # the backtest timerange is whole UTC days: in-sample starts at the first candle's day
    first = _first_date(datadir, base_config["exchange"]["pair_whitelist"])
    first = first.replace(tzinfo=UTC) if first.tzinfo is None else first.astimezone(UTC)
    start = datetime(first.year, first.month, first.day, tzinfo=UTC)
    window = current_window(
        anchor_end(ledger, at),
        at,
        timedelta(days=gate.holdout.span_days),
        timedelta(days=gate.holdout.roll_days),
    )
    if end < window.end:
        raise ValueError("data ends before the holdout window ends")
    split = window.start
    if split <= start:
        raise ValueError("not enough history before the holdout")
    pending = has_live(ledger)  # the system comparison is not built (D-44)
    if pending and holdout:
        raise NotImplementedError(PHASE_11)  # before the holdout is spent or anything runs
    max_per_window = gate.holdout.max_accesses_per_window
    if holdout and refusal_reason(ledger, spec, window, max_per_window, strategy_key):
        request_access(ledger, spec, window, at, max_per_window, strategy_key)  # records, raises

    fee_stress = float(gate.in_sample.stress_fee_multiplier)
    slip_stress = float(gate.in_sample.stress_slippage_multiplier)
    stress_fee, stress_slip = BASE_FEE * fee_stress, BASE_SLIPPAGE * slip_stress

    def metrics_for(run: RunOutput, lo: datetime, hi: datetime, slip: float) -> dict[str, Any]:
        trades = apply_slippage(run.trades, slip)
        return compute_metrics(trades, start_equity, lo, hi, _btc(datadir, lo, hi), run.rejected)

    insample = _range(start, split)
    holdout_range = _range(window.start, window.end)
    perturbed = perturbations(item.params, float(gate.robustness.perturbation))
    specs = [
        BacktestSpec(insample),
        BacktestSpec(insample, fee=stress_fee),
        # spec 6.4 item 5: perturbation bounds at the item-2 stress level (fee and slippage)
        *(BacktestSpec(insample, params=p, fee=stress_fee) for p in perturbed),
    ]
    runs = run_backtests(base_config, strategy_key, specs, jobs)  # in-sample pool first
    hold_runs: list[RunOutput] = []
    if holdout:
        # only after every in-sample backtest succeeded: a crash above spends no look
        request_access(ledger, spec, window, at, max_per_window, strategy_key)
        hold_specs = [BacktestSpec(holdout_range), BacktestSpec(holdout_range, fee=stress_fee)]
        hold_runs = run_backtests(base_config, strategy_key, hold_specs, jobs)
    base_run, stress_run = runs[0], runs[1]
    perturbation_runs = runs[2:]
    base_trades = apply_slippage(base_run.trades, BASE_SLIPPAGE)
    stressed_trades = apply_slippage(stress_run.trades, stress_slip)
    base = metrics_for(base_run, start, split, BASE_SLIPPAGE)
    stressed = metrics_for(stress_run, start, split, stress_slip)
    periods = windows(base_trades, start, split, gate.robustness.window_months)
    boot = gate.bootstrap
    confidence = float(gate.in_sample.lower_bound_confidence)
    perturbation_rows: list[dict[str, Any]] = []
    sensitivity = []
    perturbed_trades: list[list[TradeResult]] = []
    for params, run in zip(perturbed, perturbation_runs, strict=True):
        trades = apply_slippage(run.trades, stress_slip)  # stress fee, stressed slippage
        perturbed_trades.append(trades)
        try:
            bound: float | None = expectancy_lower_bound(
                _trade_r(trades), confidence, n_boot=boot.samples, seed=boot.seed
            )
        except Insufficient:
            bound = None  # the gate receives NaN: the check fails closed
        perturbation_rows.append({"params": params, "bound": bound})
        if len(params) == 1:
            ((name, value),) = params.items()
            m = metrics_for(run, start, split, stress_slip)  # stressed costs, as run
            sensitivity.append(
                {
                    "parameter": name,
                    "value": value,
                    "trades": m["trades"],
                    "net_return": m["net_return"],
                    "profit_factor": m["profit_factor"],
                }
            )
    rows_without_r = sum(1 for t in base_run.trades if t.r_multiple is None)
    # per run, like the daily R file: a same-day re-run never overwrites an earlier report
    stem = f"{strategy_key}-{version}-{at:%Y%m%dT%H%M%S}"  # not with_suffix: version has dots
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    # unique per run (second + spec prefix): a re-run never overwrites an earlier trial's file
    daily_path = out_dir / f"{strategy_key}-{version}-{spec[:8]}-{at:%Y%m%dT%H%M%S}-daily-r.csv"
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "strategy": strategy_key,
        "version": version,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "spec_hash": spec,
        "generated_at": at.isoformat(),
        "disclaimer": DISCLAIMER,
        "costs": {
            "fee": BASE_FEE,
            "slippage": BASE_SLIPPAGE,
            "stress_fee_multiplier": fee_stress,
            "stress_slippage_multiplier": slip_stress,
        },
        "in_sample": insample,
        "base": base,
        "stressed": stressed,
        "windows": periods,
        "sensitivity": sensitivity,
        "gate": _report_gate(base, stressed, periods),
        "holdout": None,
        "fundamentals": _fundamentals_coverage(base_config, start, end),
        "trades_r": {
            "base": _r_rows(base_trades),
            "stressed": _r_rows(stressed_trades),
            "holdout_stressed": None,
        },
        "missing_r_share": rows_without_r / len(base_run.trades) if base_run.trades else 0.0,
        "perturbations": perturbation_rows,
        "one_slot": {
            "max_drawdown": stressed["max_drawdown"],
            "typical_year_drawdown": _typical_year_drawdown(
                stressed_trades, start_equity, start, split
            ),
            "trades": stressed["trades"],
        },
    }
    evidence_trades = base_trades
    basis = "in-sample"
    hold_trades: list[TradeResult] = []
    hold_stressed: list[TradeResult] = []
    if holdout:
        lo, hi = window.start, window.end
        hold_run, hold_stress = hold_runs
        hold_trades = apply_slippage(hold_run.trades, BASE_SLIPPAGE)
        hold_stressed = apply_slippage(hold_stress.trades, stress_slip)
        report["holdout"] = {
            "label": "holdout (first use)",
            "range": holdout_range,
            "metrics": metrics_for(hold_run, lo, hi, BASE_SLIPPAGE),
            "stressed": metrics_for(hold_stress, lo, hi, stress_slip),
            "evidence": [e.model_dump(mode="json") for e in evidence_entries(hold_trades)],
        }
        report["trades_r"]["holdout_stressed"] = _r_rows(hold_stressed)
        evidence_trades = hold_trades
        basis = "holdout"
    write_evidence(out_dir / "evidence.json", evidence_trades, basis)
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = daily_csv(candidate_daily_r(report))
    daily_path.write_bytes(daily)
    report["daily_r_path"] = str(daily_path.resolve())  # read back by later promotions
    report["daily_r_sha256"] = hashlib.sha256(daily).hexdigest()

    family = family_of(strategy_key)

    def trial(
        trial_spec: str,
        trial_config: str,
        lo: datetime,
        hi: datetime,
        trades: Sequence[TradeResult],
        selecting: bool = False,
    ) -> None:
        register_trial(
            ledger,
            ResearchTrial(
                recorded_at=at,
                spec_hash=trial_spec,
                strategy_key=strategy_key,
                version=version,
                config_hash=trial_config,
                family=family,
                data_from=lo,
                data_to=hi,
                engine="freqtrade",
                selecting=selecting,
                metrics={
                    "trades": len(trades),
                    "expectancy_r": _mean_r(trades),
                    "report": json_path.name,
                },
                daily_r_path=report["daily_r_path"] if selecting else None,
                daily_r_sha256=report["daily_r_sha256"] if selecting else None,
            ),
        )

    trial(spec, config_hash, start, split, base_trades, selecting=True)
    trial(spec, config_hash, start, split, stressed_trades)
    for params, trades in zip(perturbed, perturbed_trades, strict=True):
        perturbed_config = with_params(item, params).config_version.config_hash
        perturbed_spec = spec_hash(strategy_key, version, perturbed_config, code_hash)
        trial(perturbed_spec, perturbed_config, start, split, trades)
    if holdout:
        trial(spec, config_hash, window.start, window.end, hold_trades)
        trial(spec, config_hash, window.start, window.end, hold_stressed)

    # the trials above name this report: it is written whatever the gate evaluation does
    try:
        inputs = gate_inputs_from(
            report,
            ledger,
            gate,
            risk_dd,
            params=item.params,
            # the backtest's own pairs (the guarded config's allowlist): only a parity check
            # over exactly them counts, as promotion judges it with pairs.json
            allowlist=list(base_config["exchange"]["pair_whitelist"]),
            system_comparison_pending=pending,
        )
        verdict = evaluate_gate(inputs, gate, risk_dd)
        gate_v2 = _finite({"verdict": verdict.verdict.value, "checks": verdict.checks})
        report["gate_v2"] = _system_comparison_pending(gate_v2) if pending else gate_v2
    except Exception as exc:
        report["gate_v2"] = {
            "verdict": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "checks": [],
        }
        raise
    finally:
        report["in_sample_checks"] = in_sample_summary(report.get("gate_v2", {}).get("checks", []))
        json_path.write_text(json.dumps(report, indent=2, default=str))
        md_path.write_text(render_markdown(report))
    report["paths"] = [str(json_path), str(md_path)]
    _write_display_run(
        out_dir.parent / "runs",
        strategy_key,
        version,
        start,
        split,
        at,
        base_trades,
        base_run,
        start_equity,
        datadir,
    )
    return report


def _write_display_run(
    folder: Path,
    key: str,
    version: str,
    start: datetime,
    end: datetime,
    at: datetime,
    trades: Sequence[TradeResult],
    run: RunOutput,
    start_equity: float,
    datadir: Path,
) -> None:
    """The in-sample base run for the dashboard. Never raises: the report is finished, and a
    missing display file must not make a validation look failed."""
    from trading_system.dashboard.runs import run_document, write_run
    from trading_system.integrations.freqtrade.replay import btc_days, trade_rows

    try:
        doc = run_document(
            kind="validation",
            strategy=key,
            version=version,
            start=start,
            end=end,
            trades=trade_rows(trades),
            start_equity=start_equity,
            generated_at=at,
            refused=run.rejected,
            btc=btc_days(datadir, start, end),
        )
        write_run(folder, doc)
    except Exception as exc:
        print(json.dumps({"warning": f"no dashboard run file: {type(exc).__name__}"}))


# --- command line ---------------------------------------------------------------------------


def _config_dir() -> Path:
    from trading_system.integrations.freqtrade.launch import _config_dir as launch_config_dir

    return launch_config_dir()  # /freqtrade/config in the image, <repo>/config in a checkout


def base_config(datadir: Path, user_data_dir: Path, config_file: Path) -> dict[str, Any]:
    """Freqtrade's merged config for a research backtest: the guarded dry-run config, the
    API server off, local data. Exchange markets are public (no keys)."""
    from freqtrade.configuration import Configuration

    cfg: dict[str, Any] = Configuration.from_files([str(config_file)])
    cfg["api_server"] = {**cfg.get("api_server", {}), "enabled": False}
    cfg.update(
        {
            "datadir": datadir,
            "user_data_dir": user_data_dir,
            "strategy_path": str(_config_dir().parent / "user_data" / "strategies"),
            "dataformat_ohlcv": "feather",
        }
    )
    return cfg


def _open_ledger() -> tuple[Ledger, Engine] | None:
    """The persistent project ledger (holdout accesses live there), opened as
    ``python -m trading_system`` does elsewhere. Fails closed: no ledger, no validation."""
    from trading_system.config.settings import load_app_settings
    from trading_system.persistence.db import make_engine

    try:
        env = Path(".env")
        settings = load_app_settings(env_file=env if env.is_file() else None)
        engine = make_engine(settings.database_url.get_secret_value())
    except Exception as exc:  # never print the URL
        print(json.dumps({"error": f"ledger unavailable: {type(exc).__name__}"}))
        return None
    return Ledger(engine), engine


def main(args: Any) -> int:
    from trading_system.evidence.gate import load_gate
    from trading_system.evidence.holdout import HoldoutRefused
    from trading_system.strategies.registry import load_registry

    registry = load_registry(_config_dir() / "strategies")
    if args.strategy not in registry:
        print(json.dumps({"error": f"unknown strategy {args.strategy!r}"}))
        return 1
    end = datetime.strptime(args.end, "%Y%m%d").replace(tzinfo=UTC)
    try:
        gate_cfg = load_gate(_config_dir() / "intelligence" / "gate.yaml")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(json.dumps({"error": f"gate.yaml unusable: {type(exc).__name__}: {exc}"}))
        return 1
    try:
        risk_dd = _provisional_max_drawdown()
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(json.dumps({"error": f"risk config unusable: {type(exc).__name__}: {exc}"}))
        return 1
    opened = _open_ledger()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        cfg = base_config(Path(args.datadir), Path(args.user_data_dir), Path(args.config))
        report = run_validation(
            cfg,
            args.strategy,
            end,
            holdout=args.holdout,
            out_dir=Path(args.out),
            registry=registry,
            ledger=ledger,
            gate=gate_cfg,
            jobs=args.jobs,
            risk_max_drawdown=risk_dd,
        )
    except HoldoutRefused as exc:
        print(json.dumps({"error": f"holdout {exc}"}))
        return 1
    except NotImplementedError as exc:  # fail closed: no system comparison yet
        print(json.dumps({"error": str(exc)}))
        return 1
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {
                "paths": report["paths"],
                "holdout": (report["holdout"] or {}).get("label"),
                "gate_passed": all(g["passed"] for g in report["gate"]),
                "verdict": report["gate_v2"]["verdict"],
                "in_sample_checks_passed": report["in_sample_checks"]["all_passed"],
                "in_sample_failed": report["in_sample_checks"]["failed"],
            }
        )
    )
    return 0

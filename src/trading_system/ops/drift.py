"""Drift monitor (owner decision 2026-12-11: pause entries and alert).

For each VALIDATED strategy version, the dry-run trades closed since its promotion are
compared with the holdout evidence stored with that promotion. With at least
``min_trades`` trades, the strategy is paused when the one-sided upper bound of its live
mean R is below the holdout expectancy, or when its live drawdown in R exceeds the
holdout's by ``drawdown_multiple``. A pause only stops new entries for that strategy (it
gets no evidence, so it scores ≤ 0 and is never selected); its status is not changed,
open trades keep their exits, and only the owner clears it (``strategy clear-pause``).
After a clear, only trades closed after it count, so a re-pause needs a fresh window of
``min_trades``."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.intelligence.evaluation.ledger_view import trade_outcomes
from trading_system.ops.alerts import Alert
from trading_system.ops.config import DriftConfig
from trading_system.ops.scheduler import JobResult
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion as pr

PAUSED = "strategy.paused"
CLEARED = "strategy.pause_cleared"
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class DriftVerdict:
    paused: bool
    reason: str
    n: int
    mean_r: float | None = None
    upper_r: float | None = None
    drawdown_r: float | None = None


def _drawdown(rs: Sequence[float]) -> float:
    peak = cum = worst = 0.0
    for r in rs:
        cum += r
        peak = max(peak, cum)
        worst = max(worst, peak - cum)
    return worst


def drift_check(
    rs: Sequence[float],
    holdout_expectancy_r: Decimal,
    holdout_max_dd_r: Decimal | None,
    cfg: DriftConfig,
) -> DriftVerdict:
    n = len(rs)
    if n < cfg.min_trades:
        return DriftVerdict(False, f"too few dry-run trades ({n} < {cfg.min_trades})", n)
    mean = sum(rs) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rs) / (n - 1))
    upper = mean + float(cfg.z) * sd / math.sqrt(n)
    dd = _drawdown(rs)
    if upper < float(holdout_expectancy_r):
        why = (
            f"live results are below the backtest: mean {mean:+.2f} R over {n} trades "
            f"(upper bound {upper:+.2f} R) vs holdout {float(holdout_expectancy_r):+.2f} R"
        )
        return DriftVerdict(True, why, n, mean, upper, dd)
    if holdout_max_dd_r is not None:
        floor = float(holdout_max_dd_r * cfg.drawdown_multiple)
        if dd > floor:
            why = f"live drawdown {dd:.1f} R is over {floor:.1f} R (holdout max x multiple)"
            return DriftVerdict(True, why, n, mean, upper, dd)
    return DriftVerdict(False, "within the backtest band", n, mean, upper, dd)


def _events(ledger: Ledger, kind: str, key: str) -> list[SystemEvent]:
    return [
        e
        for e in ledger.recorded_since(SystemEvent, _EPOCH, kind=kind)
        if e.payload.get("strategy") == key
    ]


def pause_state(
    ledger: Ledger, d: StrategyDefinition
) -> tuple[SystemEvent | None, datetime | None]:
    """(active pause event or None, time of the last owner clear for this version)."""
    pauses = [
        e for e in _events(ledger, PAUSED, d.strategy_key) if e.payload["version"] == d.version
    ]
    clears = [
        e for e in _events(ledger, CLEARED, d.strategy_key) if e.payload["version"] == d.version
    ]
    last_clear = clears[0].recorded_at if clears else None
    if pauses and (last_clear is None or pauses[0].recorded_at > last_clear):
        return pauses[0], last_clear
    return None, last_clear


def active_pauses(ledger: Ledger, definitions: Sequence[StrategyDefinition]) -> dict[str, str]:
    out = {}
    for d in definitions:
        event, _ = pause_state(ledger, d)
        if event is not None:
            out[d.strategy_key] = str(event.payload["reason"])
    return out


def clear_pause(ledger: Ledger, key: str, reason: str, now: datetime) -> SystemEvent:
    why = pr._require_reason(reason)
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    if row is None or pause_state(ledger, row)[0] is None:
        raise pr.PromotionRefused([f"{key} is not paused"])
    return ledger.record(
        SystemEvent(
            recorded_at=now,
            kind=CLEARED,
            payload={"strategy": key, "version": row.version, "reason": why},
        )
    )


def _references(event: SystemEvent, risk_per_trade: Decimal) -> tuple[Decimal, Decimal | None]:
    evidence = event.payload.get("evidence", [])
    trades = sum(int(e["trades"]) for e in evidence)
    expectancy = (
        Decimal(str(sum(float(e["expectancy_r"]) * int(e["trades"]) for e in evidence) / trades))
        if trades
        else Decimal(0)
    )
    dd = (event.payload.get("holdout_metrics") or {}).get("max_drawdown")
    dd_r = None if dd is None else Decimal(str(dd)) / risk_per_trade
    return expectancy, dd_r


def drift_job(
    ledger: Ledger,
    keys: Callable[[], Sequence[str]],
    cfg: DriftConfig,
    risk_per_trade: Decimal,
) -> Callable[[datetime], JobResult]:
    def run(now: datetime) -> JobResult:
        alerts, notes = [], []
        outcomes = trade_outcomes(ledger)
        for key in keys():
            d = ledger.latest(StrategyDefinition, strategy_key=key)
            if d is None or d.status is not StrategyStatus.VALIDATED:
                continue
            event = pr._promotion_event(ledger, d)
            active, cleared_at = pause_state(ledger, d)
            if event is None or active is not None:
                continue
            mine = sorted(
                (
                    o
                    for o in outcomes
                    if o.strategy_key == key
                    and o.version == d.version
                    and o.closed_at is not None
                    and o.closed_at >= event.recorded_at
                ),
                key=lambda o: o.closed_at,  # type: ignore[arg-type,return-value]
            )
            if cleared_at is not None:
                # After an owner clear the test starts over: only trades closed after it,
                # so the strategy gets a fresh window of min_trades before any re-pause.
                mine = [o for o in mine if o.closed_at > cleared_at]  # type: ignore[operator]
            expectancy, dd_r = _references(event, risk_per_trade)
            v = drift_check([o.r_multiple for o in mine], expectancy, dd_r, cfg)
            notes.append(f"{key}: {v.reason}")
            if v.paused:
                ledger.record(
                    SystemEvent(
                        recorded_at=now,
                        kind=PAUSED,
                        payload={
                            "strategy": key,
                            "version": d.version,
                            "reason": v.reason,
                            "n": v.n,
                            "mean_r": v.mean_r,
                            "upper_r": v.upper_r,
                            "drawdown_r": v.drawdown_r,
                        },
                    )
                )
                alerts.append(
                    Alert(
                        "critical",
                        f"drift.{key}",
                        f"{key} {d.version} PAUSED: {v.reason}. It opens no new trades until "
                        f"you clear it: python -m trading_system strategy clear-pause {key} "
                        '--reason "..." (or suspend it).',
                    )
                )
        return JobResult(True, "; ".join(notes) or "no VALIDATED strategy", alerts)

    return run

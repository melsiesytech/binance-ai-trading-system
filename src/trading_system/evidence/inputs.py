"""Gate inputs from a schema-3 validation report and the trial registry.

Used by ``validate`` (to fill the report's ``gate_v2``) and by ``strategy promote`` (which
recomputes the gate from the report's raw per-trade R and the ledger, never trusting
``gate_v2``). Multiple-testing deflation sees every selecting trial in the ledger: those with
a readable daily R file whose sha256 matches become columns of the daily R frame; those
without one (imported legacy runs, moved or edited files) count as independent extra
trials. Promotion never reads the report's aggregated fields (``windows``, ``gate``,
``gate_v2``): the windows are recomputed from the raw base trades, and the perturbation
runs must be exactly the ones the current strategy parameters call for. Fails closed: a
report that cannot be evaluated as it stands raises ``ReportRefused`` (its message is the
reason); a malformed one raises ``ValueError``/``KeyError``/``TypeError``."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_system.domain.intelligence import LIVE_STATUSES, StrategyDefinition
from trading_system.domain.research import ParityCheck
from trading_system.evidence.gate import GateConfig, GateInputs, OneSlotResult
from trading_system.evidence.parity import ParityResult
from trading_system.evidence.stats import TradeR, daily_r
from trading_system.evidence.trials import family_of, selecting_trials, spec_hash
from trading_system.persistence.ledger import Ledger

SCHEMA = 3  # 3: one_slot carries typical_year_drawdown (D-42)
LEGACY_REPORT = "report predates the current gate (schema 3): run validate again"
PHASE_11 = "system comparison with PAPER strategies is not built (D-44)"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class ReportRefused(ValueError):
    """The report cannot be evaluated as it stands; the message is the refusal reason."""


def perturbations(params: Mapping[str, float], size: float) -> list[dict[str, float]]:
    """Each parameter ±``size`` alone, then each unordered pair with all four sign
    combinations (spec 6.4 robustness). ``validate`` runs exactly these; promotion requires
    exactly these."""
    names = sorted(params)
    factors = (1 - size, 1 + size)
    singles = [{name: params[name] * f} for name in names for f in factors]
    pairs = [
        {a: params[a] * fa, b: params[b] * fb}
        for a, b in itertools.combinations(names, 2)
        for fa in factors
        for fb in factors
    ]
    return singles + pairs


def window_bounds(start: datetime, end: datetime, months: int) -> list[tuple[datetime, datetime]]:
    """Consecutive calendar windows of ``months`` months over [start, end). A leftover shorter
    than a full window joins the window before it (D-42): a few days are not a period of their
    own, and an empty one would count as not positive. A range shorter than one window is one
    window."""
    out: list[tuple[datetime, datetime]] = []
    lo = start
    while lo < end:
        hi = (pd.Timestamp(lo) + pd.DateOffset(months=months)).to_pydatetime()
        if hi > end and out:
            out[-1] = (out[-1][0], end)
        else:
            out.append((lo, min(hi, end)))
        lo = hi
    return out


def window_expectancies(
    trades: Sequence[TradeR], start: datetime, end: datetime, months: int
) -> list[float | None]:
    """Mean R of the trades closed in each window (``window_bounds``); None when empty."""
    out: list[float | None] = []
    for lo, hi in window_bounds(start, end, months):
        rs = [t.r for t in trades if lo <= t.closed < hi]
        out.append(float(np.mean(rs)) if rs else None)
    return out


def _params_key(params: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    return tuple(sorted((str(k), float(v)) for k, v in params.items()))


def require_perturbations(
    rows: Sequence[Mapping[str, Any]], params: Mapping[str, float], size: float
) -> None:
    """The report's perturbation runs must be exactly ``perturbations(params, size)``: an
    empty, truncated, padded or stale list would let the robustness check pass vacuously."""
    expected = Counter(_params_key(p) for p in perturbations(params, size))
    if not expected:
        raise ReportRefused("the strategy has no parameters to perturb")
    if Counter(_params_key(row["params"]) for row in rows) != expected:
        raise ReportRefused(
            f"report perturbations are not exactly the single and pairwise +/-{size:g} runs "
            f"of the current strategy parameters ({len(rows)} given, "
            f"{sum(expected.values())} expected)"
        )


def require_inside(
    trades: Sequence[TradeR], lo: datetime, hi: datetime, what: str, where: str
) -> None:
    """Every trade must close in [lo, hi): none is silently dropped."""
    outside = [t for t in trades if not lo <= t.closed < hi]
    if outside:
        raise ReportRefused(
            f"{len(outside)} {what} trade(s) close outside the {where} "
            f"({lo:%Y-%m-%d} .. {hi:%Y-%m-%d})"
        )


def report_spec_hash(report: Mapping[str, Any]) -> str:
    return spec_hash(
        str(report["strategy"]),
        str(report["version"]),
        str(report["config_hash"]),
        str(report["code_hash"]),
    )


def trades_r(rows: Sequence[Mapping[str, Any]]) -> list[TradeR]:
    """``[{pair, closed (ISO 8601), r}]`` as written by ``validate``."""
    out = []
    for row in rows:
        closed = datetime.fromisoformat(str(row["closed"]))
        if closed.tzinfo is None:
            raise ValueError(f"trade close time without a timezone: {row['closed']}")
        r = float(row["r"])
        if not math.isfinite(r):
            raise ValueError(f"non-finite R in the report: {row['r']}")
        out.append(TradeR(pair=str(row["pair"]), closed=closed, r=r))
    return out


def in_sample_range(report: Mapping[str, Any]) -> tuple[datetime, datetime]:
    lo, hi = str(report["in_sample"]).split("-")
    return (
        datetime.strptime(lo, "%Y%m%d").replace(tzinfo=UTC),
        datetime.strptime(hi, "%Y%m%d").replace(tzinfo=UTC),
    )


def candidate_daily_r(report: Mapping[str, Any]) -> pd.Series:
    """The candidate's base daily R over the in-sample range, from the report's raw trades."""
    lo, hi = in_sample_range(report)
    return daily_r(trades_r(report["trades_r"]["base"]), lo, hi)


def daily_csv(series: pd.Series) -> bytes:
    """``date,r`` lines, one per UTC day; ``repr`` keeps every float exactly."""
    lines = ["date,r"] + [f"{day:%Y-%m-%d},{float(r)!r}" for day, r in series.items()]
    return ("\n".join(lines) + "\n").encode()


def read_daily(path: str | None, sha256: str | None) -> pd.Series | None:
    """The daily R series at ``path`` if it is readable and its sha256 matches, else None."""
    if not path or not sha256:
        return None
    try:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            return None
        lines = raw.decode().splitlines()
        if not lines or lines[0] != "date,r":
            return None
        days, values = [], []
        for line in lines[1:]:
            day, r = line.split(",")
            value = float(r)
            if not math.isfinite(value):
                return None
            days.append(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC))
            values.append(value)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return pd.Series(values, index=pd.DatetimeIndex(days), dtype=float)


def _frame(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Columns reindexed to one common daily index, zero-filled."""
    return pd.concat(series, axis=1, sort=True).fillna(0.0)


def has_live(ledger: Ledger) -> bool:
    """Whether the newest row of any strategy is PAPER (or legacy VALIDATED)."""
    latest: dict[str, StrategyDefinition] = {}
    for row in ledger.recorded_since(StrategyDefinition, _EPOCH):  # newest first
        latest.setdefault(row.strategy_key, row)
    return any(row.status in LIVE_STATUSES for row in latest.values())


def require_no_live(ledger: Ledger) -> None:
    """The baseline comparison with the current PAPER set is not built yet: refuse."""
    if has_live(ledger):
        raise NotImplementedError(PHASE_11)


_PARITY_COUNTS = ("screener_trades", "freqtrade_trades", "matched")
_PARITY_REALS = ("expectancy_screener_r", "expectancy_freqtrade_r", "expectancy_diff_r")


def _real(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"not a finite number: {value!r}")
    return float(value)


def parity_result(check: ParityCheck) -> ParityResult | None:
    """``check`` rebuilt from its metrics (the unmatched trade lists live in the report file,
    so they come back empty). Neither the stored ``passed`` flag nor the stored match share is
    used: the share is recomputed as ``matched / max(screener_trades, freqtrade_trades)`` (0
    when both are 0). Counts that are not whole numbers ≥ 0, or more matches than the smaller
    side has trades, raise ``ValueError``. None when the check was refused before it measured
    anything (no counts in its metrics)."""
    m = check.metrics
    if any(name not in m for name in _PARITY_COUNTS):
        return None
    counts = [m[name] for name in _PARITY_COUNTS]
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts):
        raise ValueError(f"parity check {check.id} has malformed counts: {counts}")
    screener, freqtrade, matched = counts
    if matched > min(screener, freqtrade):
        raise ValueError(
            f"parity check {check.id}: matched {matched} exceeds the smaller trade count "
            f"(screener {screener}, Freqtrade {freqtrade})"
        )
    larger = max(screener, freqtrade)
    share = matched / larger if larger else 0.0
    e_s, e_f, diff = (_real(m.get(name)) for name in _PARITY_REALS)
    return ParityResult(screener, freqtrade, matched, share, e_s, e_f, diff, [], [])


def latest_parity(ledger: Ledger, spec_hash: str) -> ParityResult | None:
    """The newest ``ParityCheck`` with exactly this spec hash, read with ``parity_result``; the
    gate recomputes the verdict. None when there is no check, or the newest one was refused
    before it measured anything: the gate then reports "not run" and fails."""
    check = ledger.latest(ParityCheck, spec_hash=spec_hash)
    return None if check is None else parity_result(check)


def latest_full_parity(
    ledger: Ledger, spec_hash: str, allowlist: Sequence[str], after: datetime | None = None
) -> ParityCheck | None:
    """The newest ``ParityCheck`` of ``spec_hash`` (recorded strictly after ``after``, when
    given) whose ``metrics.pairs`` is exactly the full ``allowlist``; a check over a narrowed
    pair set does not count."""
    allow = sorted(allowlist)
    for row in ledger.recorded_since(ParityCheck, after or _EPOCH, spec_hash=spec_hash):
        if after is not None and row.recorded_at <= after:
            continue  # newest first
        pairs = row.metrics.get("pairs")
        if not isinstance(pairs, list) or not all(isinstance(p, str) for p in pairs):
            continue
        if sorted(pairs) == allow:
            return row
    return None


def gate_inputs_from(
    report: Mapping[str, Any],
    ledger: Ledger,
    gate_cfg: GateConfig,
    risk_max_drawdown: Decimal,
    *,
    params: Mapping[str, float],
    allowlist: Sequence[str] | None,
    system_comparison_pending: bool = False,
) -> GateInputs:
    """GateInputs from the report's raw data and the ledger's selecting trials. ``params``
    are the strategy's parameter values: the report's perturbations must be exactly theirs.
    ``allowlist`` is the full pair allowlist: the parity item judges the newest check over
    exactly it (``latest_full_parity``), as promotion records it; a check over a narrowed pair
    set never counts. None (allowlist unknown) leaves parity "not run", which fails the gate.

    While any strategy is PAPER or VALIDATED this raises ``NotImplementedError`` (the system
    comparison is not built, D-44). Only ``validate`` passes ``system_comparison_pending=True``, to
    report the other checks anyway; the inputs then have no baseline and the caller must
    not report PASS. Promotion never passes it."""
    if report.get("schema") != SCHEMA:
        raise ValueError(LEGACY_REPORT)
    if not Decimal(0) < risk_max_drawdown <= Decimal(1):
        raise ValueError(f"risk max_drawdown must be in (0, 1], got {risk_max_drawdown}")
    if not system_comparison_pending:
        require_no_live(ledger)
    candidate = report_spec_hash(report)
    key = str(report["strategy"])
    families = {key, family_of(key)}  # earlier trials are filed under the key itself
    raw = report["trades_r"]
    base = trades_r(raw["base"])
    stressed = trades_r(raw["stressed"])
    lo, hi = in_sample_range(report)
    require_inside(base, lo, hi, "base", "in-sample range")
    require_inside(stressed, lo, hi, "stressed", "in-sample range")
    rows = report["perturbations"]
    require_perturbations(rows, params, float(gate_cfg.robustness.perturbation))
    holdout = None if raw["holdout_stressed"] is None else trades_r(raw["holdout_stressed"])
    own = candidate_daily_r(report)
    every: dict[str, pd.Series] = {candidate: own}
    family: dict[str, pd.Series] = {candidate: own}
    extra = 0
    for trial in selecting_trials(ledger):
        if trial.spec_hash == candidate and trial.daily_r_sha256 == report.get("daily_r_sha256"):
            continue  # this very run: the candidate's own column
        series = read_daily(trial.daily_r_path, trial.daily_r_sha256)
        if series is None:
            extra += 1  # no verified series: counted as one independent trial
            continue
        every[str(trial.id)] = series
        if trial.family in families:
            family[str(trial.id)] = series
    drawdowns = {
        name: float(report["one_slot"][name]) for name in ("max_drawdown", "typical_year_drawdown")
    }
    for name, value in drawdowns.items():
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f"one-slot {name} must be a positive fraction, got {value}")
    perturbation_bounds = [float("nan") if p["bound"] is None else float(p["bound"]) for p in rows]
    family_daily = _frame(family)
    return GateInputs(
        candidate=candidate,
        in_sample=base,
        in_sample_stressed=stressed,
        holdout_stressed=holdout,
        windows_r=window_expectancies(base, lo, hi, gate_cfg.robustness.window_months),
        perturbation_bounds=perturbation_bounds,
        family_daily=family_daily,
        all_selecting_daily=_frame(every),
        family_size=family_daily.shape[1],
        one_slot=OneSlotResult(trades=stressed, **drawdowns),
        baseline=None,
        missing_r_share=float(report["missing_r_share"]),
        extra_independent_trials=extra,
        parity=_full_parity(ledger, candidate, allowlist),
    )


def _full_parity(
    ledger: Ledger, spec_hash: str, allowlist: Sequence[str] | None
) -> ParityResult | None:
    check = None if allowlist is None else latest_full_parity(ledger, spec_hash, allowlist)
    return None if check is None else parity_result(check)

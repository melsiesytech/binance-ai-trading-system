"""Gate calibration (spec 6.4): does the gate refuse luck and accept a real edge?

Synthetic strategies with fixed-R outcomes (+2 R win, -1 R loss) are pushed through the
real ``evaluate_gate``. Four scenarios, each ``runs`` times with its own seeded stream, all
with ``calibration.power_trades`` in-sample trades at ``calibration.trades_per_year``
(together the length of the history) and a holdout of ``holdout.span_days`` at the same rate:

* null single: one zero-edge strategy (true mean exactly 0 R);
* null best-of-N: N zero-edge variants on the same period, the one with the highest Sharpe
  of its daily R gated with all N as the selecting trials and the family (PBO applies);
* null clustered: one zero-edge strategy whose trades arrive in bursts (heavy-tailed
  per-week counts) and whose outcomes share a week-level shock (win probability
  1/3 +/- 0.1 per calendar week, equally likely, so the expectation is still exactly 0);
* power: one strategy with a planted edge (``calibration.power_edge_r``).

The one-slot drawdown compounds each trade's R at the risk ``risk_per_trade`` and is
limited against the risk ``max_drawdown``; both come from the caller (the risk config).
The calibration passes when the null scenarios pass the gate at most ``max_null_passes``
(``max_null_clustered_passes``) times and the planted edge at least ``min_power_passes``
times (per ``calibration.runs`` runs). Only a passing calibration may write
``calibration_sha256`` = ``calibration_key`` (thresholds and both risk values); only the
owner's ``evidence sign`` writes ``approved_sha256``, and only when that key matches the
current thresholds and risk values and the stored counts meet the targets. Nothing here
touches risk configuration or the ledger."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_system.evidence.gate import (
    GATE_CODE_VERSION,
    GateConfig,
    GateInputs,
    OneSlotResult,
    Verdict,
    evaluate_gate,
    load_gate,
)
from trading_system.evidence.inputs import window_expectancies
from trading_system.evidence.parity import ParityResult
from trading_system.evidence.stats import (
    Insufficient,
    TradeR,
    expectancy_lower_bound,
    typical_year_drawdown,
)

REFERENCE_END = datetime(2026, 1, 1, tzinfo=UTC)  # in-sample ends here, holdout follows
# Changing a scenario or these constants changes what a calibration proves: bump
# gate.GATE_CODE_VERSION with it, which voids calibration_sha256 and approved_sha256.
CLUSTER_SHOCK = 0.1  # null clustered: win probability 1/3 +/- this per calendar week
CLUSTER_SHAPE = 0.5  # gamma shape of weekly trade intensity (negative-binomial-like bursts)
CANDIDATE = "candidate"
_DAY = 86_400.0
_WEEK = 7 * _DAY
_STREAM_NULL, _STREAM_BEST, _STREAM_POWER, _STREAM_CLUSTERED = 0, 10_000, 20_000, 30_000
_HASH_FIELDS = ("approved_sha256", "calibration_sha256")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class CalibrationResult:
    null_single_pass: int
    null_best_of_50_pass: int
    null_clustered_pass: int
    power_pass: int
    runs: int
    thresholds_sha256: str
    risk_max_drawdown: str
    risk_per_trade: str
    calibration_sha256: str  # calibration_key(thresholds, both risk values)
    passed: bool


class SignRefused(ValueError):
    """The gate may not be signed; nothing was written."""


class CalibrationWriteRefused(ValueError):
    """calibration_sha256 may not be written; nothing was written."""


def calibration_key(cfg: GateConfig, risk_max_drawdown: Decimal, risk_per_trade: Decimal) -> str:
    """sha256 over the thresholds hash plus both risk values (see ``GateConfig``)."""
    return cfg.calibration_key(risk_max_drawdown, risk_per_trade)


@dataclass(frozen=True)
class _Draw:
    """One synthetic trade sequence: close times (epoch seconds, sorted), pair index, R;
    for the clustered null also each trade's week index (empty otherwise)."""

    closes: np.ndarray
    pairs: np.ndarray
    r: np.ndarray
    week: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))


def _period(years: float) -> tuple[datetime, datetime]:
    return REFERENCE_END - timedelta(days=365.25 * years), REFERENCE_END


def _holdout_trades(trades_per_year: int, holdout_days: int) -> int:
    """The trades a strategy at this rate closes in the holdout."""
    return round(trades_per_year * holdout_days / 365.25)


def _draw(
    edge_r: float, n: int, rng: np.random.Generator, start: datetime, end: datetime, pairs: int
) -> _Draw:
    win = (1.0 + edge_r) / 3.0  # mean R = 2 win - (1 - win) = 3 win - 1 = edge_r
    if not 0.0 <= win <= 1.0:
        raise ValueError(f"edge_r must be in [-1, 2], got {edge_r}")
    closes = np.sort(rng.uniform(start.timestamp(), end.timestamp(), size=n))
    pair = rng.integers(0, pairs, size=n)
    r = np.where(rng.random(size=n) < win, 2.0, -1.0)
    return _Draw(closes, pair, r)


def _week_bounds(start: datetime, end: datetime) -> tuple[np.ndarray, np.ndarray]:
    """[lo, hi) epoch seconds of each UTC calendar week (Monday start) clipped to
    [start, end): the same weeks the block bootstrap resamples."""
    monday = datetime(start.year, start.month, start.day, tzinfo=UTC) - timedelta(
        days=start.weekday()
    )
    edges = np.arange(monday.timestamp(), end.timestamp(), _WEEK)
    lo = np.maximum(edges, start.timestamp())
    hi = np.minimum(edges + _WEEK, end.timestamp())
    return lo, hi


def _draw_clustered(
    n: int, rng: np.random.Generator, start: datetime, end: datetime, *, pairs: int
) -> _Draw:
    """Zero true edge, bursty and dependent within weeks: weekly trade intensities are
    gamma(CLUSTER_SHAPE) (Poisson-gamma, i.e. negative binomial counts, conditioned on the
    total ``n``: Dirichlet-multinomial), scaled by the week's length; each week draws a
    shock s_w = +/-CLUSTER_SHOCK with equal probability and its trades win (+2 R) with
    probability 1/3 + s_w, else -1 R. E[s_w] = 0, so the expected R is exactly 0."""
    lo, hi = _week_bounds(start, end)
    weights = rng.gamma(CLUSTER_SHAPE, 1.0, size=len(lo)) * (hi - lo)
    total = weights.sum()
    probs = weights / total if total > 0 else np.full(len(lo), 1.0 / len(lo))
    counts = rng.multinomial(n, probs)
    shock = rng.choice(np.array([-CLUSTER_SHOCK, CLUSTER_SHOCK]), size=len(lo))
    week = np.repeat(np.arange(len(lo)), counts)
    closes = lo[week] + rng.random(size=n) * (hi - lo)[week]
    order = np.argsort(closes, kind="stable")
    closes, week = closes[order], week[order]
    pair = rng.integers(0, pairs, size=n)
    r = np.where(rng.random(size=n) < 1.0 / 3.0 + shock[week], 2.0, -1.0)
    return _Draw(closes, pair, r, week)


def _trades(draw: _Draw) -> list[TradeR]:
    return [
        TradeR(f"P{int(p)}/USDT", datetime.fromtimestamp(float(c), UTC), float(r))
        for c, p, r in zip(draw.closes, draw.pairs, draw.r, strict=True)
    ]


def _day_index(start: datetime, end: datetime) -> pd.DatetimeIndex:
    """The index ``daily_r(trades, start, end)`` uses: floor(start) to ceil(end), exclusive."""
    first = pd.Timestamp(start).floor("D")
    last = pd.Timestamp(end).ceil("D")
    return pd.date_range(first, last, freq="D", inclusive="left")


def _daily(draw: _Draw, index: pd.DatetimeIndex) -> np.ndarray:
    """R summed per UTC close day on ``index`` (same values as ``daily_r``, vectorised)."""
    day = np.floor((draw.closes - index[0].timestamp()) / _DAY).astype(np.int64)
    keep = (day >= 0) & (day < len(index))
    return np.bincount(day[keep], weights=draw.r[keep], minlength=len(index)).astype(float)


def _one_slot(
    trades: list[TradeR], risk_fraction: float, start: datetime, end: datetime
) -> OneSlotResult:
    """The trades as the one-slot run: equity compounds each trade's R x risk_fraction."""
    equity = np.cumprod([1.0 + t.r * risk_fraction for t in trades])
    peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    return OneSlotResult(
        trades=trades,
        max_drawdown=float(np.clip(np.max(1.0 - equity / peak), 0.0, 1.0)),
        typical_year_drawdown=typical_year_drawdown(
            [t.closed for t in trades], equity.tolist(), 1.0, start, end
        ),
    )


def _inputs(
    draw: _Draw,
    holdout: _Draw,
    daily: pd.DataFrame,
    candidate: str,
    family_size: int,
    start: datetime,
    end: datetime,
    *,
    risk_fraction: float,
    window_months: int,
    confidence: float,
    n_boot: int,
    boot_seed: int,
) -> GateInputs:
    trades = _trades(draw)
    try:
        bounds = [expectancy_lower_bound(trades, confidence, n_boot=n_boot, seed=boot_seed)]
    except Insufficient:
        bounds = []
    return GateInputs(
        candidate=candidate,
        in_sample=trades,
        in_sample_stressed=trades,  # costs are already inside R
        holdout_stressed=_trades(holdout),
        windows_r=window_expectancies(trades, start, end, window_months),
        perturbation_bounds=bounds,
        family_daily=daily,
        all_selecting_daily=daily,
        family_size=family_size,
        one_slot=_one_slot(trades, risk_fraction, start, end),
        baseline=None,
        missing_r_share=0.0,
        # parity is not what calibration measures: every scenario carries a passing one
        parity=ParityResult(len(trades), len(trades), len(trades), 1.0, 0.0, 0.0, 0.0, [], []),
    )


def synthetic_inputs(
    edge_r: float,
    n_trades: int,
    rng: np.random.Generator,
    *,
    window_months: int,
    trades_per_year: int,
    holdout_days: int,
    pairs: int = 8,
    risk_fraction: float = 0.0025,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    boot_seed: int = 0,
) -> GateInputs:
    """One synthetic strategy: ``n_trades`` in-sample trades at ``trades_per_year`` ending
    at ``REFERENCE_END``, R +2 with probability (1 + edge_r) / 3 else -1 (true mean edge_r),
    close times uniform, pairs uniform among ``pairs``; a holdout of the next
    ``holdout_days`` at the same trade rate; the one-slot run is the in-sample trades; no baseline.
    ``perturbation_bounds`` is the in-sample bound at ``confidence`` (empty if insufficient);
    ``windows_r`` uses the gate's own windows of ``window_months`` (gate.yaml robustness).
    """
    if n_trades < 1:
        raise ValueError(f"n_trades must be at least 1, got {n_trades}")
    start, end = _period(n_trades / trades_per_year)
    draw = _draw(edge_r, n_trades, rng, start, end, pairs)
    n_holdout = _holdout_trades(trades_per_year, holdout_days)
    holdout = _draw(edge_r, n_holdout, rng, end, end + timedelta(days=holdout_days), pairs)
    index = _day_index(start, end)
    daily = pd.DataFrame({CANDIDATE: _daily(draw, index)}, index=index)
    return _inputs(
        draw,
        holdout,
        daily,
        CANDIDATE,
        1,
        start,
        end,
        risk_fraction=risk_fraction,
        window_months=window_months,
        confidence=confidence,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )


def _sharpe(column: np.ndarray) -> float:
    std = float(np.std(column, ddof=1))
    return 0.0 if std == 0.0 else float(np.mean(column)) / std


def best_of_null_inputs(
    n_trades: int,
    rng: np.random.Generator,
    *,
    window_months: int,
    trades_per_year: int,
    holdout_days: int,
    variants: int = 50,
    pairs: int = 8,
    risk_fraction: float = 0.0025,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    boot_seed: int = 0,
) -> GateInputs:
    """``variants`` independent zero-edge strategies on the same period; the candidate is
    the one with the highest Sharpe of its daily R. All variants are the selecting trials
    and the family (so PBO applies when ``variants`` reaches the family threshold)."""
    if variants < 2:
        raise ValueError(f"variants must be at least 2, got {variants}")
    start, end = _period(n_trades / trades_per_year)
    index = _day_index(start, end)
    draws = [_draw(0.0, n_trades, rng, start, end, pairs) for _ in range(variants)]
    names = [f"v{i:02d}" for i in range(variants)]
    daily = pd.DataFrame({n: _daily(d, index) for n, d in zip(names, draws, strict=True)}, index)
    best = max(range(variants), key=lambda i: _sharpe(daily[names[i]].to_numpy()))
    n_holdout = _holdout_trades(trades_per_year, holdout_days)
    holdout = _draw(0.0, n_holdout, rng, end, end + timedelta(days=holdout_days), pairs)
    return _inputs(
        draws[best],
        holdout,
        daily,
        names[best],
        variants,
        start,
        end,
        risk_fraction=risk_fraction,
        window_months=window_months,
        confidence=confidence,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )


def clustered_null_inputs(
    n_trades: int,
    rng: np.random.Generator,
    *,
    window_months: int,
    trades_per_year: int,
    holdout_days: int,
    pairs: int = 8,
    risk_fraction: float = 0.0025,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    boot_seed: int = 0,
) -> GateInputs:
    """One zero-edge strategy (family of 1) from ``_draw_clustered``: bursty weeks sharing a
    win-rate shock; the holdout comes from the same process. Otherwise as ``synthetic_inputs``."""
    if n_trades < 1:
        raise ValueError(f"n_trades must be at least 1, got {n_trades}")
    start, end = _period(n_trades / trades_per_year)
    draw = _draw_clustered(n_trades, rng, start, end, pairs=pairs)
    holdout_end = end + timedelta(days=holdout_days)
    n_holdout = _holdout_trades(trades_per_year, holdout_days)
    holdout = _draw_clustered(n_holdout, rng, end, holdout_end, pairs=pairs)
    index = _day_index(start, end)
    daily = pd.DataFrame({CANDIDATE: _daily(draw, index)}, index=index)
    return _inputs(
        draw,
        holdout,
        daily,
        CANDIDATE,
        1,
        start,
        end,
        risk_fraction=risk_fraction,
        window_months=window_months,
        confidence=confidence,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )


def failed_targets(cfg: GateConfig, result: CalibrationResult) -> list[str]:
    """Targets the result misses. Targets are per ``calibration.runs`` runs and scale with
    the run count; a run count below ``calibration.runs`` never passes."""
    cal = cfg.calibration
    runs, base = result.runs, cal.runs
    failed = []
    if runs < base:
        failed.append(f"runs: {runs} < {base} required")
    for label, count, limit in (
        ("null_single", result.null_single_pass, cal.max_null_passes),
        (f"null_best_of_{cal.null_best_of}", result.null_best_of_50_pass, cal.max_null_passes),
        ("null_clustered", result.null_clustered_pass, cal.max_null_clustered_passes),
    ):
        if count * base > limit * runs:
            failed.append(f"{label}: {count} of {runs} passed, at most {limit}/{base}")
    if result.power_pass * base < cal.min_power_passes * runs:
        failed.append(
            f"power: {result.power_pass} of {runs} passed, at least {cal.min_power_passes}/{base}"
        )
    return failed


def calibrate(
    cfg: GateConfig,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    runs: int = 100,
    seed: int = 0,
) -> CalibrationResult:
    """Run the four scenarios ``runs`` times; run i of each uses its own stream
    ``default_rng(seed + offset + i)``. Deterministic for a given seed. The one-slot
    drawdown compounds R at ``risk_per_trade`` and is judged against ``risk_max_drawdown``
    (both from the risk config); the result records both and their ``calibration_key``."""
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    cal = cfg.calibration
    n = cal.power_trades
    confidence = float(cfg.in_sample.lower_bound_confidence)
    n_boot, boot_seed = cfg.bootstrap.samples, cfg.bootstrap.seed
    common: dict[str, Any] = {
        "window_months": cfg.robustness.window_months,
        "trades_per_year": cal.trades_per_year,
        "holdout_days": cfg.holdout.span_days,
        "risk_fraction": float(risk_per_trade),
        "confidence": confidence,
        "n_boot": n_boot,
        "boot_seed": boot_seed,
    }

    def count(offset: int, build: Callable[[np.random.Generator], GateInputs]) -> int:
        verdicts = (
            evaluate_gate(build(np.random.default_rng(seed + offset + i)), cfg, risk_max_drawdown)
            for i in range(runs)
        )
        return sum(1 for v in verdicts if v.verdict == Verdict.PASS)

    def single(edge: float) -> Callable[[np.random.Generator], GateInputs]:
        return lambda rng: synthetic_inputs(edge, n, rng, **common)

    null = count(_STREAM_NULL, single(0.0))
    best = count(
        _STREAM_BEST,
        lambda rng: best_of_null_inputs(n, rng, variants=cal.null_best_of, **common),
    )
    clustered = count(_STREAM_CLUSTERED, lambda rng: clustered_null_inputs(n, rng, **common))
    power = count(_STREAM_POWER, single(float(cal.power_edge_r)))
    result = CalibrationResult(
        null,
        best,
        clustered,
        power,
        runs,
        cfg.thresholds_sha256(),
        risk_max_drawdown=str(risk_max_drawdown),
        risk_per_trade=str(risk_per_trade),
        calibration_sha256=calibration_key(cfg, risk_max_drawdown, risk_per_trade),
        passed=False,
    )
    result.passed = not failed_targets(cfg, result)
    return result


def write_reports(
    cfg: GateConfig, result: CalibrationResult, seed: int, out_dir: Path, now: datetime
) -> tuple[Path, Path]:
    """Write ``calibration-<UTC stamp>.json`` and ``.md`` to ``out_dir``."""
    cal = cfg.calibration
    report: dict[str, Any] = asdict(result) | {
        "seed": seed,
        "date": now.isoformat(),
        "gate_code_version": GATE_CODE_VERSION,
        "targets": {
            "runs": cal.runs,
            "max_null_passes": cal.max_null_passes,
            "max_null_clustered_passes": cal.max_null_clustered_passes,
            "null_best_of": cal.null_best_of,
            "power_edge_r": str(cal.power_edge_r),
            "power_trades": cal.power_trades,
            "trades_per_year": cal.trades_per_year,
            "min_power_passes": cal.min_power_passes,
        },
        "failed": failed_targets(cfg, result),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"calibration-{now:%Y%m%dT%H%M%SZ}"
    json_path, md_path = stem.with_suffix(".json"), stem.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2))
    lines = [
        f"# Evidence gate calibration: {'PASS' if result.passed else 'FAIL'}",
        "",
        f"- Date: {report['date']}",
        f"- Thresholds sha256: `{result.thresholds_sha256}` (gate code {GATE_CODE_VERSION})",
        f"- Calibration key (thresholds + risk): `{result.calibration_sha256}`",
        f"- Risk: max_drawdown {result.risk_max_drawdown}, risk_per_trade "
        f"{result.risk_per_trade} (config/risk/provisional.yaml)",
        f"- Seed: {seed}; runs: {result.runs} (targets are per {cal.runs} runs); "
        f"{cal.power_trades} in-sample trades at {cal.trades_per_year} a year in every scenario",
        "",
        "| Scenario | Gate passes | Target |",
        "|---|---|---|",
        f"| Zero edge, single trial | {result.null_single_pass} | <= {cal.max_null_passes} |",
        f"| Zero edge, best of {cal.null_best_of} | {result.null_best_of_50_pass} "
        f"| <= {cal.max_null_passes} |",
        f"| Zero edge, clustered (bursty weeks, +/-{CLUSTER_SHOCK} win-rate shock) "
        f"| {result.null_clustered_pass} | <= {cal.max_null_clustered_passes} |",
        f"| Planted {cal.power_edge_r} R edge, {cal.power_trades} trades "
        f"| {result.power_pass} | >= {cal.min_power_passes} |",
        "",
    ]
    lines += [f"- Failed: {f}" for f in report["failed"]] or ["- All targets met."]
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


def set_hash_line(
    path: Path, field: str, value: str, fields: Collection[str] = _HASH_FIELDS
) -> None:
    """Replace the value of one top-level hash line (``field``, one of ``fields``; gate.yaml's
    by default), keeping everything else (comments included) byte for byte."""
    if field not in fields:
        raise ValueError(f"{field!r} is not a hash field ({', '.join(fields)})")
    if not _SHA256.match(value):
        raise ValueError(f"{field} must be a lowercase sha256 hex digest")
    pattern = re.compile(rf"^{field}:[^\n]*$", re.MULTILINE)
    text = path.read_text()
    new, count = pattern.subn(f"{field}: {value}", text)
    if count != 1:
        raise ValueError(f"expected exactly one top-level {field} line in {path}, found {count}")
    path.write_text(new)


def record_calibration(path: Path, result: CalibrationResult) -> str:
    """Write ``calibration_sha256`` for a passing result. gate.yaml is re-read just before
    writing; refused (nothing written) if its thresholds changed since the run started."""
    if not result.passed:
        raise CalibrationWriteRefused("the calibration did not pass")
    current = load_gate(path)
    if current.thresholds_sha256() != result.thresholds_sha256:
        raise CalibrationWriteRefused(
            "gate.yaml thresholds changed during the calibration run; rerun the calibration"
        )
    set_hash_line(path, "calibration_sha256", result.calibration_sha256)
    return result.calibration_sha256


def stored_result(raw: Any) -> CalibrationResult:
    """The calibration result as stored by ``write_reports``; counts must be plain ints."""
    if not isinstance(raw, dict):
        raise SignRefused("calibration result is not a JSON object")

    def count(name: str) -> int:
        value = raw.get(name)
        if type(value) is not int or value < 0:
            raise SignRefused(f"calibration result counts are missing or invalid ({name})")
        return value

    def text(name: str) -> str:
        value = raw.get(name)
        return value if isinstance(value, str) else ""

    return CalibrationResult(
        null_single_pass=count("null_single_pass"),
        null_best_of_50_pass=count("null_best_of_50_pass"),
        null_clustered_pass=count("null_clustered_pass"),
        power_pass=count("power_pass"),
        runs=count("runs"),
        thresholds_sha256=text("thresholds_sha256"),
        risk_max_drawdown=text("risk_max_drawdown"),
        risk_per_trade=text("risk_per_trade"),
        calibration_sha256=text("calibration_sha256"),
        passed=raw.get("passed") is True,
    )


_stored_result = stored_result  # the old, private name


def sign_gate(
    path: Path, result_path: Path, risk_max_drawdown: Decimal, risk_per_trade: Decimal
) -> str:
    """The owner's signature: set ``approved_sha256`` to the current thresholds hash.
    Refused unless gate.yaml's ``calibration_sha256`` equals ``calibration_key`` of the
    current thresholds and the current risk values, and the stored result was made for
    exactly those, says it passed, and its counts, runs and targets (recomputed here with the
    current gate.yaml, not trusted from the JSON) meet every calibration target."""
    cfg = load_gate(path)
    current = cfg.thresholds_sha256()
    key = calibration_key(cfg, risk_max_drawdown, risk_per_trade)
    try:
        raw = json.loads(result_path.read_text())
    except (OSError, ValueError) as exc:
        raise SignRefused(f"cannot read calibration result: {type(exc).__name__}") from exc
    result = stored_result(raw)
    reasons = []
    if not result.passed:
        reasons.append("the calibration result did not pass")
    missed = failed_targets(cfg, result)
    if missed:
        reasons.append("the calibration counts miss the targets: " + "; ".join(missed))
    if result.thresholds_sha256 != current:
        reasons.append("the calibration result was made for other thresholds")
    if result.calibration_sha256 != key:
        reasons.append("the calibration result was made for other thresholds or risk values")
    if cfg.calibration_sha256 != key:
        reasons.append(
            "gate.yaml calibration_sha256 does not match the current thresholds and risk "
            "values (max_drawdown, risk_per_trade)"
        )
    if reasons:
        raise SignRefused("; ".join(reasons))
    set_hash_line(path, "approved_sha256", current)
    if not load_gate(path).owner_approved:  # pragma: no cover - defensive re-read
        raise SignRefused("approved_sha256 did not take effect")
    return current

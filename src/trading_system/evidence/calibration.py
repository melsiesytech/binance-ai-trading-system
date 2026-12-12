"""Gate calibration (spec 6.4): does the gate refuse luck and accept a real edge?

Synthetic strategies with fixed-R outcomes (+2 R win, -1 R loss) are pushed through the
real ``evaluate_gate``. Three scenarios, each ``runs`` times with its own seeded stream:

* null single: one zero-edge strategy (true mean exactly 0 R);
* null best-of-N: N zero-edge variants on the same period, the one with the highest Sharpe
  of its daily R gated with all N as the selecting trials and the family (PBO applies);
* power: one strategy with a planted edge (``calibration.power_edge_r`` over
  ``calibration.power_trades`` in-sample trades).

The calibration passes when the null scenarios pass the gate at most ``max_null_passes``
times and the planted edge at least ``min_power_passes`` times (per ``calibration.runs``
runs). Only a passing calibration may write ``calibration_sha256``; only the owner's
``evidence sign`` writes ``approved_sha256``, and only over a passing calibration of
exactly the current thresholds. Nothing here touches risk configuration or the ledger."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_system.evidence.gate import (
    GateConfig,
    GateInputs,
    OneSlotResult,
    Verdict,
    evaluate_gate,
    load_gate,
)
from trading_system.evidence.stats import Insufficient, TradeR, expectancy_lower_bound

REFERENCE_END = datetime(2026, 1, 1, tzinfo=UTC)  # in-sample ends here, holdout follows
HOLDOUT_DAYS = 182
WINDOW_MONTHS = 3
CANDIDATE = "candidate"
_DAY = 86_400.0
_STREAM_NULL, _STREAM_BEST, _STREAM_POWER = 0, 10_000, 20_000
_HASH_FIELDS = ("approved_sha256", "calibration_sha256")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class CalibrationResult:
    null_single_pass: int
    null_best_of_50_pass: int
    power_pass: int
    runs: int
    thresholds_sha256: str
    passed: bool


class SignRefused(ValueError):
    """The gate may not be signed; nothing was written."""


@dataclass(frozen=True)
class _Draw:
    """One synthetic trade sequence: close times (epoch seconds, sorted), pair index, R."""

    closes: np.ndarray
    pairs: np.ndarray
    r: np.ndarray


def _period(years: float) -> tuple[datetime, datetime]:
    return REFERENCE_END - timedelta(days=365.25 * years), REFERENCE_END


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


def _windows(draw: _Draw, start: datetime, end: datetime) -> list[float | None]:
    """Mean R per calendar ``WINDOW_MONTHS`` window over [start, end); None when empty."""

    def window(at: datetime) -> int:
        return (at.year * 12 + at.month - 1) // WINDOW_MONTHS

    first = window(start)
    count = window(end - timedelta(microseconds=1)) - first + 1
    sums, counts = np.zeros(count), np.zeros(count)
    for c, r in zip(draw.closes, draw.r, strict=True):
        i = window(datetime.fromtimestamp(float(c), UTC)) - first
        sums[i] += r
        counts[i] += 1
    return [None if n == 0 else float(s / n) for s, n in zip(sums, counts, strict=True)]


def _max_drawdown(r: np.ndarray, risk_fraction: float) -> float:
    """Peak-to-trough share of equity compounding each trade's R x risk_fraction."""
    equity = np.concatenate(([1.0], np.cumprod(1.0 + r * risk_fraction)))
    peak = np.maximum.accumulate(equity)
    return float(np.clip(np.max(1.0 - equity / peak), 0.0, 1.0))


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
        windows_r=_windows(draw, start, end),
        perturbation_bounds=bounds,
        family_daily=daily,
        all_selecting_daily=daily,
        family_size=family_size,
        one_slot=OneSlotResult(trades=trades, max_drawdown=_max_drawdown(draw.r, risk_fraction)),
        baseline=None,
        missing_r_share=0.0,
    )


def synthetic_inputs(
    edge_r: float,
    n_trades: int,
    rng: np.random.Generator,
    *,
    pairs: int = 8,
    years: float = 3.0,
    risk_fraction: float = 0.0025,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    boot_seed: int = 0,
) -> GateInputs:
    """One synthetic strategy: ``n_trades`` in-sample trades over ``years`` ending at
    ``REFERENCE_END``, R +2 with probability (1 + edge_r) / 3 else -1 (true mean edge_r),
    close times uniform, pairs uniform among ``pairs``; a holdout of ``n_trades // 5``
    trades over the next 182 days; the one-slot run is the in-sample trades; no baseline.
    ``perturbation_bounds`` is the in-sample bound at ``confidence`` (empty if insufficient).
    """
    if n_trades < 1:
        raise ValueError(f"n_trades must be at least 1, got {n_trades}")
    start, end = _period(years)
    draw = _draw(edge_r, n_trades, rng, start, end, pairs)
    holdout = _draw(edge_r, n_trades // 5, rng, end, end + timedelta(days=HOLDOUT_DAYS), pairs)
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
    variants: int = 50,
    pairs: int = 8,
    years: float = 3.0,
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
    start, end = _period(years)
    index = _day_index(start, end)
    draws = [_draw(0.0, n_trades, rng, start, end, pairs) for _ in range(variants)]
    names = [f"v{i:02d}" for i in range(variants)]
    daily = pd.DataFrame({n: _daily(d, index) for n, d in zip(names, draws, strict=True)}, index)
    best = max(range(variants), key=lambda i: _sharpe(daily[names[i]].to_numpy()))
    holdout = _draw(0.0, n_trades // 5, rng, end, end + timedelta(days=HOLDOUT_DAYS), pairs)
    return _inputs(
        draws[best],
        holdout,
        daily,
        names[best],
        variants,
        start,
        end,
        risk_fraction=risk_fraction,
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
    for label, count in (
        ("null_single", result.null_single_pass),
        (f"null_best_of_{cal.null_best_of}", result.null_best_of_50_pass),
    ):
        if count * base > cal.max_null_passes * runs:
            failed.append(
                f"{label}: {count} of {runs} passed, at most {cal.max_null_passes}/{base}"
            )
    if result.power_pass * base < cal.min_power_passes * runs:
        failed.append(
            f"power: {result.power_pass} of {runs} passed, at least {cal.min_power_passes}/{base}"
        )
    return failed


def calibrate(
    cfg: GateConfig, risk_max_drawdown: Decimal, runs: int = 100, seed: int = 0
) -> CalibrationResult:
    """Run the three scenarios ``runs`` times; run i of each uses its own stream
    ``default_rng(seed + offset + i)``. Deterministic for a given seed."""
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    cal = cfg.calibration
    n = cal.power_trades
    confidence = float(cfg.in_sample.lower_bound_confidence)
    n_boot, boot_seed = cfg.bootstrap.samples, cfg.bootstrap.seed

    def count(offset: int, build: Callable[[np.random.Generator], GateInputs]) -> int:
        verdicts = (
            evaluate_gate(build(np.random.default_rng(seed + offset + i)), cfg, risk_max_drawdown)
            for i in range(runs)
        )
        return sum(1 for v in verdicts if v.verdict == Verdict.PASS)

    def single(edge: float) -> Callable[[np.random.Generator], GateInputs]:
        return lambda rng: synthetic_inputs(
            edge, n, rng, confidence=confidence, n_boot=n_boot, boot_seed=boot_seed
        )

    null = count(_STREAM_NULL, single(0.0))
    best = count(
        _STREAM_BEST,
        lambda rng: best_of_null_inputs(
            n,
            rng,
            variants=cal.null_best_of,
            confidence=confidence,
            n_boot=n_boot,
            boot_seed=boot_seed,
        ),
    )
    power = count(_STREAM_POWER, single(float(cal.power_edge_r)))
    result = CalibrationResult(null, best, power, runs, cfg.thresholds_sha256(), passed=False)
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
        "targets": {
            "runs": cal.runs,
            "max_null_passes": cal.max_null_passes,
            "null_best_of": cal.null_best_of,
            "power_edge_r": str(cal.power_edge_r),
            "power_trades": cal.power_trades,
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
        f"- Thresholds sha256: `{result.thresholds_sha256}`",
        f"- Seed: {seed}; runs: {result.runs} (targets are per {cal.runs} runs)",
        "",
        "| Scenario | Gate passes | Target |",
        "|---|---|---|",
        f"| Zero edge, single trial | {result.null_single_pass} | <= {cal.max_null_passes} |",
        f"| Zero edge, best of {cal.null_best_of} | {result.null_best_of_50_pass} "
        f"| <= {cal.max_null_passes} |",
        f"| Planted {cal.power_edge_r} R edge, {cal.power_trades} trades "
        f"| {result.power_pass} | >= {cal.min_power_passes} |",
        "",
    ]
    lines += [f"- Failed: {f}" for f in report["failed"]] or ["- All targets met."]
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


def set_hash_line(path: Path, field: str, value: str) -> None:
    """Replace the value of one top-level hash line in gate.yaml, keeping everything else
    (comments included) byte for byte."""
    if field not in _HASH_FIELDS:
        raise ValueError(f"{field!r} is not a hash field ({', '.join(_HASH_FIELDS)})")
    if not _SHA256.match(value):
        raise ValueError(f"{field} must be a lowercase sha256 hex digest")
    pattern = re.compile(rf"^{field}:[^\n]*$", re.MULTILINE)
    text = path.read_text()
    new, count = pattern.subn(f"{field}: {value}", text)
    if count != 1:
        raise ValueError(f"expected exactly one top-level {field} line in {path}, found {count}")
    path.write_text(new)


def sign_gate(path: Path, result_path: Path) -> str:
    """The owner's signature: set ``approved_sha256`` to the current thresholds hash.
    Refused unless the stored calibration result passed, was made for exactly the current
    thresholds, and gate.yaml's ``calibration_sha256`` equals the current hash."""
    cfg = load_gate(path)
    current = cfg.thresholds_sha256()
    try:
        result = json.loads(result_path.read_text())
    except (OSError, ValueError) as exc:
        raise SignRefused(f"cannot read calibration result: {type(exc).__name__}") from exc
    if not isinstance(result, dict):
        raise SignRefused("calibration result is not a JSON object")
    reasons = []
    if result.get("passed") is not True:
        reasons.append("the calibration result did not pass")
    if result.get("thresholds_sha256") != current:
        reasons.append("the calibration result was made for other thresholds")
    if cfg.calibration_sha256 != current:
        reasons.append("gate.yaml calibration_sha256 does not match the current thresholds")
    if reasons:
        raise SignRefused("; ".join(reasons))
    set_hash_line(path, "approved_sha256", current)
    if not load_gate(path).owner_approved:  # pragma: no cover - defensive re-read
        raise SignRefused("approved_sha256 did not take effect")
    return current

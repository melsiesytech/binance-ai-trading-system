"""Evidence gate (spec 6.4): thresholds from config/intelligence/gate.yaml and their evaluation.

Every check is always reported as ``{check, threshold, measured, passed}``. The verdict is
INSUFFICIENT when the sample is short (too few in-sample or holdout trades, too many trades
without R, or a bootstrap with fewer than two calendar weeks), otherwise FAIL when any check
fails, otherwise PASS. The gate reads the risk ``max_drawdown`` from its caller and never
reads or writes risk configuration itself."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats

from trading_system.evidence.holdout import ROLL, SPAN
from trading_system.evidence.overfit import deflated_sharpe_probability, effective_trials, pbo_cscv
from trading_system.evidence.parity import ParityResult, passes
from trading_system.evidence.stats import Insufficient, TradeR, expectancy_lower_bound

# Version of the gate's code: evaluate_gate, the calibration scenarios and the clustered-null
# constants. Bump it whenever any of them changes: it is inside the thresholds hash, so a
# code change voids both calibration_sha256 and approved_sha256 (recalibrate, re-sign).
# 13.0 (D-42): typical-year drawdown, best pair out, mean-only holdout, longer calibration.
GATE_CODE_VERSION = "13.0"
PARITY_NOT_RUN = "not run"
VS_CASH = "vs cash"
_HASHES = {"approved_sha256", "calibration_sha256"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SampleGate(_Strict):
    min_in_sample_trades: int = Field(ge=1)
    min_holdout_trades: int = Field(ge=1)
    max_missing_r_share: Decimal = Field(ge=0, le=1)


class BootstrapConfig(_Strict):
    samples: int = Field(ge=100)
    seed: int = Field(ge=0)


class InSampleGate(_Strict):
    stress_fee_multiplier: Decimal = Field(ge=1)
    stress_slippage_multiplier: Decimal = Field(ge=1)
    lower_bound_confidence: Decimal = Field(gt=0, lt=1)
    min_lower_bound_r: Decimal


class DeflationGate(_Strict):
    min_dsr_probability: Decimal = Field(gt=0, lt=1)
    min_dsr_probability_small_family: Decimal = Field(gt=0, lt=1)
    small_family_below: int = Field(ge=2)
    max_pbo: Decimal = Field(ge=0, le=1)
    cscv_splits: int = Field(ge=2, multiple_of=2)
    cluster_cut: Decimal = Field(gt=0, le=1)


class HoldoutGate(_Strict):
    min_expectancy_r: Decimal
    max_accesses_per_spec: int
    max_accesses_per_window: int = Field(ge=1)
    span_days: int = Field(ge=1)
    roll_days: int = Field(ge=1)

    @field_validator("max_accesses_per_spec")
    @classmethod
    def _once_per_spec(cls, value: int) -> int:
        if value != 1:
            raise ValueError("max_accesses_per_spec must be 1: once per spec is fixed by design")
        return value

    @model_validator(mode="after")
    def _one_length_everywhere(self) -> HoldoutGate:
        if (self.span_days, self.roll_days) != (SPAN.days, ROLL.days):
            raise ValueError(
                f"span_days and roll_days must be {SPAN.days} and {ROLL.days} (holdout.SPAN and "
                "holdout.ROLL): the research tools use those constants, and another length here "
                "would let them read holdout data"
            )
        return self


class RobustnessGate(_Strict):
    window_months: int = Field(ge=1)
    min_positive_window_share: Decimal = Field(ge=0, le=1)
    perturbation: Decimal = Field(gt=0, lt=1)
    min_perturbed_lower_bound_r: Decimal
    max_trade_share: Decimal = Field(gt=0, le=1)
    best_pair_out_confidence: Decimal = Field(gt=0, lt=1)
    min_best_pair_out_bound_r: Decimal


class OneSlotGate(_Strict):
    max_drawdown_share_of_risk_limit: Decimal = Field(gt=0, le=1)
    lower_bound_confidence: Decimal = Field(gt=0, lt=1)
    min_lower_bound_r: Decimal


class CalibrationTargets(_Strict):
    runs: int = Field(ge=1)
    max_null_passes: int = Field(ge=0)
    max_null_clustered_passes: int = Field(ge=0)
    null_best_of: int = Field(ge=2)
    power_edge_r: Decimal = Field(gt=0)
    power_trades: int = Field(ge=1)
    trades_per_year: int = Field(ge=1)
    min_power_passes: int = Field(ge=0)


class ParityGate(_Strict):
    min_trade_match: Decimal = Field(gt=0, le=1)
    max_expectancy_diff_r: Decimal = Field(gt=0)
    min_trades: int = Field(ge=1)


class GateConfig(_Strict):
    """``calibration_sha256`` is written by a passing calibration of exactly these thresholds
    and risk values (``calibration_key``); ``approved_sha256`` is the owner's signature over
    the thresholds hash. Both void on any threshold change and on a ``GATE_CODE_VERSION``
    bump; the calibration also voids on a change of the risk ``max_drawdown`` or
    ``risk_per_trade``."""

    approved_sha256: str | None = None
    calibration_sha256: str | None = None
    sample: SampleGate
    bootstrap: BootstrapConfig
    in_sample: InSampleGate
    deflation: DeflationGate
    holdout: HoldoutGate
    robustness: RobustnessGate
    one_slot: OneSlotGate
    calibration: CalibrationTargets
    parity: ParityGate

    def thresholds_sha256(self) -> str:
        """sha256 over every value except the two hash lines, plus ``GATE_CODE_VERSION``:
        the owner's signature covers the thresholds and the code that applies them."""
        block = self.model_dump(mode="json", exclude=_HASHES)
        block["gate_code_version"] = GATE_CODE_VERSION
        return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()

    def calibration_key(self, risk_max_drawdown: Decimal, risk_per_trade: Decimal) -> str:
        """sha256 over the thresholds hash, ``GATE_CODE_VERSION`` and both risk values the
        calibration ran with."""
        block = {
            "gate_code_version": GATE_CODE_VERSION,
            "thresholds_sha256": self.thresholds_sha256(),
            "risk_max_drawdown": _canonical(risk_max_drawdown),
            "risk_per_trade": _canonical(risk_per_trade),
        }
        return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()

    def calibrated_for(self, risk_max_drawdown: Decimal, risk_per_trade: Decimal) -> bool:
        key = self.calibration_key(risk_max_drawdown, risk_per_trade)
        return self.calibration_sha256 == key

    @property
    def owner_approved(self) -> bool:
        return self.approved_sha256 == self.thresholds_sha256()


def _canonical(value: Decimal) -> str:
    """One spelling per value ("0.050" and "0.05" hash alike)."""
    return format(Decimal(value).normalize(), "f")


def load_gate(path: Path) -> GateConfig:
    return GateConfig.model_validate(yaml.safe_load(path.read_text()))


@dataclass
class OneSlotResult:
    """The one-slot system run (max_open_trades 1, real risk engine); drawdowns as shares:
    over the whole run, and the median 12-month one (``stats.typical_year_drawdown``)."""

    trades: list[TradeR]
    max_drawdown: float
    typical_year_drawdown: float


@dataclass
class GateInputs:
    """``all_selecting_daily``: daily R of every selecting trial (columns), the candidate
    among them under the name ``candidate``. ``family_daily``: daily R of the candidate's
    family, used for PBO. Daily frames must be zero-filled (no NaN).
    ``extra_independent_trials``: selecting trials without a verified daily R series (for
    example imported legacy runs); each is added to the effective trial count of the DSR."""

    candidate: str
    in_sample: list[TradeR]
    in_sample_stressed: list[TradeR]
    holdout_stressed: list[TradeR] | None
    windows_r: list[float | None]
    perturbation_bounds: list[float]
    family_daily: pd.DataFrame
    all_selecting_daily: pd.DataFrame
    family_size: int
    one_slot: OneSlotResult
    baseline: OneSlotResult | None
    missing_r_share: float
    extra_independent_trials: int = 0
    parity: ParityResult | None = None  # None: no parity check on record for this spec hash


class Verdict(StrEnum):
    PASS = "PASS"  # noqa: S105 - a verdict, not a password
    FAIL = "FAIL"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass
class GateVerdict:
    verdict: Verdict
    checks: list[dict[str, Any]]


def _sharpe(column: np.ndarray) -> float:
    std = float(np.std(column, ddof=1))
    return 0.0 if std == 0.0 else float(np.mean(column)) / std


def _dsr(inputs: GateInputs, cut: float) -> float | None:
    """Deflated Sharpe probability of the candidate's daily R, or None when undefined."""
    daily = inputs.all_selecting_daily
    column = daily[inputs.candidate].to_numpy(dtype=float)
    if len(column) < 2 or float(np.std(column, ddof=1)) == 0.0:
        return None
    sharpes = [_sharpe(daily[name].to_numpy(dtype=float)) for name in daily.columns]
    variance = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0
    trials = effective_trials(daily, cut=cut) + inputs.extra_independent_trials
    if trials > 1:
        # 1 / n_obs is the sampling variance of a Sharpe estimate under the null: a
        # conservative floor, so trials still deflate when few series are observed.
        variance = max(variance, 1.0 / len(column))
    try:
        return deflated_sharpe_probability(
            _sharpe(column),
            len(column),
            float(stats.skew(column)),
            float(stats.kurtosis(column, fisher=False)),
            trials,
            variance,
        )
    except ValueError:
        return None


def _mean(trades: Sequence[TradeR]) -> float | None:
    return float(np.mean([t.r for t in trades])) if trades else None


class _Checks:
    def __init__(self, cfg: GateConfig) -> None:
        self.cfg = cfg
        self.rows: list[dict[str, Any]] = []
        self.short = False

    def add(self, check: str, threshold: str, measured: Any, passed: bool) -> None:
        self.rows.append(
            {"check": check, "threshold": threshold, "measured": measured, "passed": passed}
        )

    def bound(
        self, trades: Sequence[TradeR], confidence: Decimal, *, marks_short: bool = True
    ) -> float | None:
        """Bootstrap lower bound; a bootstrap without enough weeks marks the sample short
        (unless told not to) and gives None."""
        boot = self.cfg.bootstrap
        try:
            return expectancy_lower_bound(
                trades, float(confidence), n_boot=boot.samples, seed=boot.seed
            )
        except Insufficient:
            self.short = self.short or marks_short
            return None


def _without_best_pair(trades: Sequence[TradeR]) -> list[TradeR]:
    """The trades of every pair except the one with the highest net R (a tie: first name)."""
    net: dict[str, float] = defaultdict(float)
    for t in trades:
        net[t.pair] += t.r
    best = min(net, key=lambda pair: (-net[pair], pair), default=None)
    return [t for t in trades if t.pair != best]


def _above(value: float | None, limit: Decimal) -> bool:
    return value is not None and value > float(limit)


def _validate(inputs: GateInputs) -> None:
    if inputs.candidate not in inputs.all_selecting_daily.columns:
        raise ValueError(f"candidate {inputs.candidate!r} is not a column of all_selecting_daily")
    if inputs.extra_independent_trials < 0:
        raise ValueError(
            f"extra_independent_trials must be >= 0, got {inputs.extra_independent_trials}"
        )
    if not _is_share(inputs.missing_r_share):
        raise ValueError(f"missing_r_share must be finite in [0, 1], got {inputs.missing_r_share}")
    if inputs.family_size != inputs.family_daily.shape[1]:
        raise ValueError(
            f"family_size {inputs.family_size} != family_daily columns "
            f"{inputs.family_daily.shape[1]}"
        )
    for label, result in (("one_slot", inputs.one_slot), ("baseline", inputs.baseline)):
        if result is None:
            continue
        for name in ("max_drawdown", "typical_year_drawdown"):
            value = getattr(result, name)
            if not _is_share(value):
                raise ValueError(f"{label}.{name} must be finite in [0, 1], got {value}")
        _require_finite(f"{label}.trades", result.trades)
    _require_finite("in_sample", inputs.in_sample)
    _require_finite("in_sample_stressed", inputs.in_sample_stressed)
    if inputs.holdout_stressed is not None:
        _require_finite("holdout_stressed", inputs.holdout_stressed)


def _is_share(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


def _require_finite(label: str, trades: Sequence[TradeR]) -> None:
    if any(not math.isfinite(t.r) for t in trades):
        raise ValueError(f"{label} contains a non-finite R")


def _parity_measured(r: ParityResult) -> dict[str, Any]:
    return {
        "screener_trades": r.screener_trades,
        "freqtrade_trades": r.freqtrade_trades,
        "matched": r.matched,
        "match_share": r.match_share,
        "expectancy_diff_r": r.expectancy_diff_r,
    }


def evaluate_gate(inputs: GateInputs, cfg: GateConfig, risk_max_drawdown: Decimal) -> GateVerdict:
    _validate(inputs)
    c = _Checks(cfg)
    s, ins, dfl, ho, rob, one = (
        cfg.sample,
        cfg.in_sample,
        cfg.deflation,
        cfg.holdout,
        cfg.robustness,
        cfg.one_slot,
    )
    holdout = inputs.holdout_stressed

    # Sample conditions: short on any -> INSUFFICIENT.
    n_in = len(inputs.in_sample)
    c.add("in_sample_trades", f">= {s.min_in_sample_trades}", n_in, n_in >= s.min_in_sample_trades)
    n_ho = None if holdout is None else len(holdout)
    c.add(
        "holdout_trades",
        f">= {s.min_holdout_trades}",
        n_ho,
        n_ho is not None and n_ho >= s.min_holdout_trades,
    )
    missing_ok = Decimal(str(inputs.missing_r_share)) <= s.max_missing_r_share
    c.add("missing_r_share", f"<= {s.max_missing_r_share}", inputs.missing_r_share, missing_ok)
    c.short = (
        n_in < s.min_in_sample_trades
        or (n_ho is not None and n_ho < s.min_holdout_trades)
        or not missing_ok
    )
    c.add(
        "holdout_present", "holdout run at stressed costs", holdout is not None, holdout is not None
    )

    # In-sample expectancy bound at stressed costs.
    lb = c.bound(inputs.in_sample_stressed, ins.lower_bound_confidence)
    c.add(
        "in_sample_lower_bound",
        f"{ins.lower_bound_confidence} one-sided bound > {ins.min_lower_bound_r} R",
        lb,
        _above(lb, ins.min_lower_bound_r),
    )

    # Multiple testing: deflated Sharpe over effective trials; PBO for large families.
    small = inputs.family_size < dfl.small_family_below
    dsr_min = dfl.min_dsr_probability_small_family if small else dfl.min_dsr_probability
    dsr = _dsr(inputs, float(dfl.cluster_cut))
    c.add("dsr", f">= {dsr_min}", dsr, dsr is not None and dsr >= float(dsr_min))
    if small:
        c.add(
            "pbo",
            f"<= {dfl.max_pbo}",
            f"not applicable: family < {dfl.small_family_below} (stricter DSR applies)",
            True,
        )
    else:
        try:
            pbo: float | None = pbo_cscv(inputs.family_daily, dfl.cscv_splits)
        except ValueError:
            pbo = None
        c.add("pbo", f"<= {dfl.max_pbo}", pbo, pbo is not None and pbo <= float(dfl.max_pbo))

    # Holdout at stressed costs.
    ho_mean = None if holdout is None else _mean(holdout)
    c.add(
        "holdout_expectancy",
        f"mean R > {ho.min_expectancy_r}",
        ho_mean,
        _above(ho_mean, ho.min_expectancy_r),
    )

    # Robustness.
    windows = inputs.windows_r
    share = sum(1 for w in windows if w is not None and w > 0) / len(windows) if windows else None
    c.add(
        "positive_windows",
        f"share >= {rob.min_positive_window_share}",
        share,
        share is not None and Decimal(str(share)) >= rob.min_positive_window_share,
    )
    bounds = inputs.perturbation_bounds
    limit = float(rob.min_perturbed_lower_bound_r)
    # A non-finite bound is the offender shown (min() is order-dependent with NaN) and fails.
    bad = next((b for b in bounds if not math.isfinite(b)), None)
    worst = bad if bad is not None else (min(bounds) if bounds else None)
    c.add(
        "perturbations",
        f"every +/-{rob.perturbation} bound >= {rob.min_perturbed_lower_bound_r} R",
        worst,
        all(math.isfinite(b) and b >= limit for b in bounds),
    )
    net = sum(t.r for t in inputs.in_sample)
    trade_share = max(t.r for t in inputs.in_sample) / net if net > 0 else None
    c.add(
        "trade_share",
        f"<= {rob.max_trade_share} of net R",
        trade_share,
        trade_share is not None and trade_share <= float(rob.max_trade_share),
    )
    # Nothing left without the best pair is a one-pair strategy: a FAIL, not a short sample.
    rest_lb = c.bound(
        _without_best_pair(inputs.in_sample_stressed),
        rob.best_pair_out_confidence,
        marks_short=False,
    )
    c.add(
        "best_pair_out",
        f"{rob.best_pair_out_confidence} one-sided bound without the best pair "
        f"> {rob.min_best_pair_out_bound_r} R",
        rest_lb,
        _above(rest_lb, rob.min_best_pair_out_bound_r),
    )

    # One-slot system run.
    slot = inputs.one_slot
    dd_limit = one.max_drawdown_share_of_risk_limit * risk_max_drawdown
    c.add(
        "one_slot_drawdown",
        f"median 12-month drawdown <= {dd_limit}",
        slot.typical_year_drawdown,
        Decimal(str(slot.typical_year_drawdown)) <= dd_limit,
    )
    slot_lb = c.bound(slot.trades, one.lower_bound_confidence)
    c.add(
        "one_slot_lower_bound",
        f"{one.lower_bound_confidence} one-sided bound > {one.min_lower_bound_r} R",
        slot_lb,
        _above(slot_lb, one.min_lower_bound_r),
    )
    base = inputs.baseline
    if base is None:
        c.add("one_slot_vs_baseline", "no lower expectancy, no higher drawdown", VS_CASH, True)
    else:
        mine, theirs = _mean(slot.trades), _mean(base.trades)
        # A baseline with no trades has no expectancy (None): the expectancy half is "vs cash".
        expectancy_ok = mine is not None and (theirs is None or mine >= theirs)
        c.add(
            "one_slot_vs_baseline",
            "no lower expectancy, no higher drawdown",
            {
                "expectancy_r": mine,
                "baseline_expectancy_r": theirs,
                "max_drawdown": slot.max_drawdown,
                "baseline_max_drawdown": base.max_drawdown,
            },
            expectancy_ok and slot.max_drawdown <= base.max_drawdown,
        )

    par = cfg.parity
    parity = inputs.parity
    c.add(
        "parity",
        f"≥ {par.min_trade_match} trade match, |Δ expectancy| < {par.max_expectancy_diff_r} R, "
        f"≥ {par.min_trades} trades",
        PARITY_NOT_RUN if parity is None else _parity_measured(parity),
        parity is not None
        and passes(
            parity,
            min_trade_match=par.min_trade_match,
            max_expectancy_diff_r=par.max_expectancy_diff_r,
            min_trades=par.min_trades,
        ),
    )

    if c.short:
        verdict = Verdict.INSUFFICIENT
    elif all(row["passed"] for row in c.rows):
        verdict = Verdict.PASS
    else:
        verdict = Verdict.FAIL
    return GateVerdict(verdict=verdict, checks=c.rows)

"""Screener trials (Phase 10, Task 10): every screened variant is a ledger trial.

``screen`` evaluates variants of one grammar spec in memory (``run_variants``), writes each
variant's daily-R file and only then records its ``ResearchTrial``; if recording fails nothing
is returned. The runner (not the author of a spec) assigns the family (``family_key``). A
variant whose spec hash, range and costs already have a screener trial is reused, not
re-recorded. The range may not reach the holdout window in force, and with no recorded holdout
anchor nothing is screened; both are refused before any data is read. A variant that cannot be
evaluated (``MissingFeatureError``, an unknown or out-of-bounds parameter) fails the whole call
before any trial is recorded: a misconfigured run is never stored as a zero-trade trial.

The trial writer is the single calling process: worker processes (``jobs > 1``) only compute.
``robustness`` is the screener's version of the validation robustness runs: the single and
pairwise parameter perturbations and one cost-stress run, all non-selecting and all at the
stressed costs of the gate config (spec 6.4 item 5, as Phase 8 validate runs them).
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import GateConfig
from trading_system.evidence.holdout import current_window, recorded_anchor
from trading_system.evidence.inputs import daily_csv, perturbations
from trading_system.evidence.stats import daily_r
from trading_system.evidence.trials import register_trial, spec_hash
from trading_system.features.pipeline import FEATURE_SET_VERSION
from trading_system.features.state.registry import STATE_FEATURE_SET_VERSION
from trading_system.intelligence.regime.rules import RegimeConfig
from trading_system.intelligence.settings import ResearchSettings
from trading_system.persistence.ledger import Ledger
from trading_system.research.screener.costs import CostModel
from trading_system.research.screener.data import PairBase
from trading_system.research.screener.display import write_display_run
from trading_system.research.screener.run import VariantResult, run_variants
from trading_system.research.screener.summary import summarise, trades_r
from trading_system.strategies.blocks import BLOCKS_CODE_HASH
from trading_system.strategies.grammar.compile import registry_item
from trading_system.strategies.grammar.model import GrammarSpec, canonical_json, family_key

SCREENER_VERSION = "10.1"
"""10.1: the parity alignments with Freqtrade (Task 11): R over signal close − stop, the
reference pair without its own reference, one-slot entries a candle after any exit. A new
version changes the engine code hash, so trials of 10.0 are never reused."""
PERTURBATION_SIZE = 0.2
GRID_CAP = 81
"""Variants ``screen run`` takes from the parameter grid (3^4)."""
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class ScreenRefused(ValueError):
    """A screen that may not run (no holdout anchor, or a range reaching the holdout)."""


@dataclass
class ScreenedVariant:
    """One variant and its trial. For a reused trial (``reused``) ``result`` holds no trades
    (they are not stored; the figures are in ``summary``, read from the trial)."""

    trial: ResearchTrial
    result: VariantResult
    summary: dict[str, Any]
    reused: bool


def engine_code_hash() -> str:
    """Identity of the code a screener trial depends on: blocks, screener and both feature sets."""
    joined = "\n".join(
        (BLOCKS_CODE_HASH, SCREENER_VERSION, STATE_FEATURE_SET_VERSION, FEATURE_SET_VERSION)
    )
    return hashlib.sha256(joined.encode()).hexdigest()


def _params_json(params: Mapping[str, float]) -> bytes:
    values = {str(k): float(v) for k, v in params.items()}
    return json.dumps(values, sort_keys=True, separators=(",", ":")).encode()


def variant_identity(doc: GrammarSpec, params: Mapping[str, float]) -> tuple[str, str, str]:
    """``(config_hash, code_hash, spec_hash)`` of ``doc`` with these parameter values."""
    config_hash = hashlib.sha256(canonical_json(doc) + _params_json(params)).hexdigest()
    code_hash = engine_code_hash()
    return config_hash, code_hash, spec_hash(doc.key, doc.version, config_hash, code_hash)


def in_sample_end(ledger: Ledger, now: datetime) -> datetime:
    """The end (exclusive) of the in-sample range: the start of the holdout window in force
    at ``now``. Reads the recorded anchor and never records one: with none recorded the
    screen is refused (fail closed), because the window cannot be known."""
    anchor = recorded_anchor(ledger)
    if anchor is None:
        raise ScreenRefused("no holdout anchor recorded yet: run validate once first")
    return current_window(anchor, now).start


def _finite(value: Any) -> Any:
    """JSON-safe: non-finite floats become None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def _full_params(doc: GrammarSpec, variant: Mapping[str, float], now: datetime) -> dict[str, float]:
    """The variant over the spec defaults. Unknown names, non-finite values and values outside
    a block argument's bounds raise ``ValueError`` (the ParamRange is only the search space:
    a perturbation may leave it)."""
    registry_item(doc, variant, now)  # the grammar's own checks, as for a registered strategy
    full = {k: float(p.default) for k, p in doc.params.items()}
    full.update({k: float(v) for k, v in variant.items()})
    return full


def _utc(moment: datetime, name: str) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return moment.astimezone(UTC)


def screen(
    ledger: Ledger,
    bases: Mapping[str, PairBase],
    doc: GrammarSpec,
    variants: Sequence[Mapping[str, float]],
    *,
    start: datetime,
    end: datetime,
    costs: CostModel,
    settings: ResearchSettings,
    regime_cfg: RegimeConfig,
    reports_dir: Path,
    now: datetime,
    selecting: bool = True,
    jobs: int = 1,
    runs_dir: Path | None = None,
) -> list[ScreenedVariant]:
    """Screen ``variants`` over ``[start, end)`` and register each as a trial, in the order of
    ``variants``. ``selecting`` trials count towards multiple-testing deflation. With
    ``runs_dir`` the one-slot trades of every fresh variant are also written there for the
    dashboard, after its trial is recorded."""
    start, end = _utc(start, "start"), _utc(end, "end")
    if start >= end:
        raise ValueError(f"start {start} must be before end {end}")
    limit = in_sample_end(ledger, now)  # refused before anything else is read or computed
    if end > limit:
        raise ScreenRefused(
            f"range ends {end:%Y-%m-%d}, after the in-sample end {limit:%Y-%m-%d}: "
            "it would reach the holdout window"
        )
    full = [_full_params(doc, v, now) for v in variants]
    ids = [variant_identity(doc, p) for p in full]
    cost_row = asdict(costs)
    pair_set = sorted(bases)
    known = {
        (t.spec_hash, t.data_from, t.data_to): t
        for t in reversed(
            ledger.recorded_since(ResearchTrial, _EPOCH, engine="screener", strategy_key=doc.key)
        )
        if t.metrics.get("costs") == cost_row
        and t.metrics.get("pairs") == pair_set
        and (t.selecting or not selecting)
    }
    pending: dict[str, int] = {}  # spec hash -> index into ``todo``
    todo: list[int] = []
    for k, (_config, _code, spec) in enumerate(ids):
        if (spec, start, end) not in known and spec not in pending:
            pending[spec] = len(todo)
            todo.append(k)
    results = run_variants(
        bases, doc, [full[k] for k in todo], costs, start, end, settings, regime_cfg, jobs
    )  # nothing is recorded until every variant has evaluated without error
    fresh: dict[str, ScreenedVariant] = {}
    for k, result in zip(todo, results, strict=True):
        fresh[ids[k][2]] = _record(
            ledger, doc, ids[k], result, bases, costs, start, end, selecting, reports_dir, now
        )
        if runs_dir is not None:
            write_display_run(
                runs_dir,
                key=doc.key,
                version=doc.version,
                params=result.params,
                trades=result.one_slot,
                fee_per_side=costs.fee_per_side,
                start=start,
                end=end,
                now=now,
            )
    out: list[ScreenedVariant] = []
    for k, p in enumerate(full):
        spec = ids[k][2]
        if spec in fresh:  # a duplicate inside this call: the first copy's fresh result
            out.append(fresh[spec])
            continue
        trial = known[(spec, start, end)]
        out.append(
            ScreenedVariant(
                trial=trial,
                result=VariantResult(params=p, standalone=[], one_slot=[]),
                summary=dict(trial.metrics["standalone"]),
                reused=True,
            )
        )
    return out


def _record(
    ledger: Ledger,
    doc: GrammarSpec,
    identity: tuple[str, str, str],
    result: VariantResult,
    bases: Mapping[str, PairBase],
    costs: CostModel,
    start: datetime,
    end: datetime,
    selecting: bool,
    reports_dir: Path,
    now: datetime,
) -> ScreenedVariant:
    config_hash, _code, spec = identity
    alone = _finite(summarise(result.standalone))
    slot = _finite(summarise(result.one_slot))
    trial_id = uuid.uuid4()
    path = (reports_dir / "trials" / "screener" / f"{trial_id}.csv").resolve()
    daily = daily_csv(daily_r(trades_r(result.standalone), start, end))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(daily)  # the file first: a trial never names a file that is not there
    trial = ResearchTrial(
        id=trial_id,
        recorded_at=now,
        spec_hash=spec,
        strategy_key=doc.key,
        version=doc.version,
        config_hash=config_hash,
        family=family_key(doc),
        data_from=start,
        data_to=end,
        engine="screener",
        selecting=selecting,
        metrics={
            "params": result.params,
            "standalone": alone,
            "one_slot": slot,
            "screener_version": SCREENER_VERSION,
            "pairs": sorted(bases),
            "costs": asdict(costs),
        },
        daily_r_path=str(path),
        daily_r_sha256=hashlib.sha256(daily).hexdigest(),
    )
    try:
        register_trial(ledger, trial)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return ScreenedVariant(trial=trial, result=result, summary=alone, reused=False)


def robustness(
    ledger: Ledger,
    bases: Mapping[str, PairBase],
    doc: GrammarSpec,
    params: Mapping[str, float],
    *,
    start: datetime,
    end: datetime,
    costs: CostModel,
    gate: GateConfig,
    settings: ResearchSettings,
    regime_cfg: RegimeConfig,
    reports_dir: Path,
    now: datetime,
    jobs: int = 1,
) -> list[ScreenedVariant]:
    """The single and pairwise ±20% perturbations of ``params`` and the cost-stress run of
    ``params``, all at ``costs`` stressed by the gate's multipliers
    (``gate.in_sample.stress_fee_multiplier`` / ``stress_slippage_multiplier``). None of them
    selects."""
    stressed = costs.stressed(
        float(gate.in_sample.stress_fee_multiplier),
        float(gate.in_sample.stress_slippage_multiplier),
    )
    base = {k: float(p.default) for k, p in doc.params.items()} | {
        k: float(v) for k, v in params.items()
    }
    kw: dict[str, Any] = {
        "start": start,
        "end": end,
        "settings": settings,
        "regime_cfg": regime_cfg,
        "reports_dir": reports_dir,
        "now": now,
        "selecting": False,
        "jobs": jobs,
    }
    runs = [base | p for p in perturbations(base, PERTURBATION_SIZE)]
    out = screen(ledger, bases, doc, runs, costs=stressed, **kw)
    out += screen(ledger, bases, doc, [base], costs=stressed, **kw)
    return out

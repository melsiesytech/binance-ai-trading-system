"""Variant runner, parameter grid and the throughput benchmark.

``run_variants`` evaluates parameter variants of one grammar spec over prepared bases (built
once), each in both views (standalone and one slot). ``jobs > 1`` fans the variants out over
spawned worker processes like ``run_backtests``; each worker receives the bases once, results
come back in input order and do not depend on ``jobs``. ``MissingFeatureError`` from a base
that lacks a column the spec reads propagates (a misconfigured run is not "no trades").
"""

from __future__ import annotations

import multiprocessing as mp
import random
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from trading_system.intelligence.regime.rules import RegimeConfig
from trading_system.intelligence.settings import ResearchSettings
from trading_system.research.data.store import ResearchStore
from trading_system.research.screener.costs import CostModel, research_costs
from trading_system.research.screener.data import PairBase, load_bases
from trading_system.research.screener.engine import SimTrade, standalone
from trading_system.research.screener.oneslot import one_slot
from trading_system.research.universe.select import universe_members
from trading_system.strategies.grammar.compile import compile_spec
from trading_system.strategies.grammar.model import GrammarSpec, int_params

# spawn, not fork: the caller may already run threads (SQLAlchemy, DuckDB); see run_backtests
_START_METHOD = "spawn"
GRID_SEED = 20261214
"""Seed of the sample ``param_grid`` draws above its cap: the same spec gives the same grid."""


@dataclass
class VariantResult:
    params: dict[str, float]
    standalone: list[SimTrade]
    one_slot: list[SimTrade]


@dataclass(frozen=True)
class _Job:
    """Everything a variant needs except its parameters (sent to each worker once)."""

    bases: Mapping[str, PairBase]
    doc: GrammarSpec
    costs: CostModel
    start: datetime
    end: datetime
    ref_half_spread: float
    min_quote_volume_24h: float


_JOB: _Job | None = None


def _install(job: _Job) -> None:
    global _JOB
    _JOB = job


def _evaluate(job: _Job, params: Mapping[str, float]) -> VariantResult:
    strategy = compile_spec(job.doc)
    p = dict(params)
    alone = standalone(job.bases, strategy, p, job.costs, job.start, job.end, job.ref_half_spread)
    slot = one_slot(
        job.bases,
        strategy,
        p,
        job.costs,
        job.start,
        job.end,
        job.ref_half_spread,
        job.min_quote_volume_24h,
    )
    return VariantResult(params=p, standalone=alone, one_slot=slot)


def _worker(params: Mapping[str, float]) -> VariantResult:
    return _evaluate(cast(_Job, _JOB), params)  # set by _install before any task runs


def run_variants(
    bases: Mapping[str, PairBase],
    doc: GrammarSpec,
    variants: Sequence[Mapping[str, float]],
    costs: CostModel,
    start: datetime,
    end: datetime,
    settings: ResearchSettings,
    regime_cfg: RegimeConfig,
    jobs: int = 1,
) -> list[VariantResult]:
    """Both views of every variant, in the order of ``variants``."""
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    job = _Job(bases, doc, costs, start, end, settings.half_spread, regime_cfg.min_quote_volume_24h)
    if jobs == 1 or len(variants) < 2:
        return [_evaluate(job, v) for v in variants]
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(variants)),
        mp_context=mp.get_context(_START_METHOD),
        initializer=_install,
        initargs=(job,),
    ) as pool:
        futures = [pool.submit(_worker, v) for v in variants]
        return [f.result() for f in futures]


def param_grid(doc: GrammarSpec, points: int, cap: int) -> list[dict[str, float]]:
    """Min, default and max of every parameter (``points`` must be 3), cartesian, in the
    spec's parameter order; integer-fed parameters stay whole numbers. Above ``cap`` variants
    a seeded sample of ``cap`` that always includes the defaults, in grid order."""
    if points != 3:
        raise ValueError("points must be 3 (min, default, max)")
    if cap < 1:
        raise ValueError("cap must be at least 1")
    whole = int_params(doc)
    names = list(doc.params)
    axes: list[list[float]] = []
    for name in names:
        r = doc.params[name]
        values = list(dict.fromkeys((r.min, r.default, r.max)))
        axes.append([float(round(v)) if name in whole else float(v) for v in values])
    sizes = [len(axis) for axis in axes]
    total = 1
    for size in sizes:
        total *= size
    default = 0  # row-major index of the all-defaults variant
    for name, axis in zip(names, axes, strict=True):
        default = default * len(axis) + axis.index(float(doc.params[name].default))
    if total <= cap:
        chosen = list(range(total))
    else:  # the defaults plus cap - 1 others drawn without them
        drawn = random.Random(GRID_SEED).sample(  # noqa: S311 - seeded sampling, not crypto
            range(total - 1), cap - 1
        )
        chosen = sorted({default, *(j if j < default else j + 1 for j in drawn)})
    out: list[dict[str, float]] = []
    for index in chosen:
        variant: dict[str, float] = {}
        for name, axis in reversed(list(zip(names, axes, strict=True))):
            index, pos = divmod(index, len(axis))
            variant[name] = axis[pos]
        out.append({n: variant[n] for n in names})
    return out


def bench(
    store: ResearchStore,
    doc: GrammarSpec,
    as_of: datetime,
    variants: int,
    jobs: int,
    *,
    regime_cfg: RegimeConfig,
    settings: ResearchSettings,
    start: datetime | None = None,
) -> dict[str, Any]:
    """Throughput of the screener over the universe members' candles in ``[start, as_of)``
    (``start``: the first stored candle's month). ``variants_per_hour`` is variants ÷ total
    wall time including base loading × 3600. Registers nothing."""
    symbols = universe_members(store)
    if not symbols:
        raise ValueError("no universe members yet: run research universe first")
    if start is None:
        months = [m for s in symbols for m in store.months("1h", s)]
        if not months:
            raise ValueError("no 1h candles stored for the universe members")
        first = min(months)
        start = datetime(int(first[:4]), int(first[5:7]), 1, tzinfo=UTC)
    strategy = compile_spec(doc)
    state = sorted(c for c in strategy.features if c.startswith("st_"))
    t0 = time.perf_counter()
    bases = load_bases(store, symbols, start, as_of, as_of, regime_cfg, state)
    t1 = time.perf_counter()
    grid = param_grid(doc, 3, variants)
    run_variants(
        bases, doc, grid, research_costs(settings), start, as_of, settings, regime_cfg, jobs
    )
    t2 = time.perf_counter()
    total = t2 - t0
    return {
        "variants": len(grid),
        "variants_per_hour": len(grid) / total * 3600.0 if total > 0 else 0.0,
        "feature_seconds": round(t1 - t0, 3),
        "variant_seconds": round(t2 - t1, 3),
        "pairs": len(bases),
        "candles": int(sum(len(b.frame) for b in bases.values())),
    }

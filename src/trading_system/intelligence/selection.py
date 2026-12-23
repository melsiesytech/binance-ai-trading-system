"""Strategy selection per pair and opportunity ranking across pairs
(AI_INTELLIGENCE_SPECIFICATION.md, "Opportunity ranking").

``select`` picks at most one eligible strategy for a pair's closed candle and says why every
other strategy was excluded. ``rank`` scores the selected candidates:

    score = expected_edge × regime_confidence × liquidity_factor − cost_penalty

With promotion evidence (``basis`` ``CELLS_BASIS``) ``expected_edge`` is the lower-bound
expectancy of the candidate's regime cell (trend x volatility), already at stressed costs, so
``cost_penalty`` is 0 (D-90); research evidence keeps the shrunk point estimate and the
penalty. Equal promoted scores go to the candidate with the lower round-trip cost in R.

``top`` returns the single candidate that may become a proposal (one open trade at a time),
or None for NO_TRADE. Nothing here sizes, approves or places a trade: the risk engine
decides."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.strategies.base import MAX_STOP_DISTANCE
from trading_system.strategies.registry import RegistryItem

COST_PER_SIDE = 0.0015
"""Taker fee 0.1% plus slippage 0.05% per side (STRATEGY_BASELINES.md, common rules)."""
SHRINK_K = 30
"""Evidence from n trades is weighted n / (n + SHRINK_K)."""
LIQUIDITY_FULL_MULTIPLE = 2.0
"""liquidity_factor reaches 1 at twice the regime classifier's minimum 24h quote volume."""
_RESEARCH_STATUSES = (StrategyStatus.DRAFT, StrategyStatus.BACKTESTED)
CELLS_BASIS = "regime-cells"
"""``Evidence.basis`` of the regime cells stored with a promotion."""


class EvidenceError(ValueError):
    """An evidence file that cannot be trusted; callers treat it as no evidence only by
    choosing to, never silently."""


class EvidenceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    strategy_key: str
    regime: RegimeLabel
    expectancy_r: float = Field(allow_inf_nan=False)
    trades: int = Field(ge=0)
    volatility: RegimeLabel | None = None
    lower_bound_r: float | None = Field(default=None, allow_inf_nan=False)


class Evidence(BaseModel):
    """Expectancy per strategy and regime, in R: research evidence files (``validate``), or
    the in-sample regime cells stored with a promotion (``basis`` ``CELLS_BASIS``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    entries: tuple[EvidenceEntry, ...] = ()
    basis: str = ""  # e.g. "in-sample" or "holdout"; written by ``validate``
    generated_at: str = ""

    def lookup(
        self, key: str, regime: RegimeLabel, volatility: RegimeLabel | None = None
    ) -> EvidenceEntry | None:
        """The first entry of ``key`` and ``regime``, of exactly ``volatility`` if given."""
        return next(
            (
                e
                for e in self.entries
                if e.strategy_key == key
                and e.regime is regime
                and (volatility is None or e.volatility is volatility)
            ),
            None,
        )

    def edge(self, key: str, regime: RegimeLabel, volatility: RegimeLabel | None = None) -> float:
        if self.basis == CELLS_BASIS:
            return self._cell_bound(key, regime, volatility)
        e = self.lookup(key, regime)
        if e is None or e.trades == 0:
            return 0.0
        return e.expectancy_r * e.trades / (e.trades + SHRINK_K)

    def _cell_bound(self, key: str, regime: RegimeLabel, volatility: RegimeLabel | None) -> float:
        """The lower bound of the matching cell. Unknown volatility or no exact cell: the
        lowest of that trend label's cells. No cell, or a cell without a bound, counts 0."""
        cells = [e for e in self.entries if e.strategy_key == key and e.regime is regime]
        if volatility is not None and volatility is not RegimeLabel.UNCERTAIN:
            cells = [e for e in cells if e.volatility is volatility] or cells
        return min(
            (0.0 if e.lower_bound_r is None else e.lower_bound_r for e in cells), default=0.0
        )


def load_evidence(path: Path | None) -> Evidence:
    """No path means no evidence. A named file that is missing or invalid is an error."""
    if path is None:
        return Evidence()
    try:
        return Evidence.model_validate(json.loads(Path(path).read_text()))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise EvidenceError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class Selection:
    strategy_key: str | None
    reasons: dict[str, str]


def _label(value: Any) -> RegimeLabel:
    try:
        return RegimeLabel(value)
    except ValueError:
        return RegimeLabel.UNCERTAIN


def _num(value: Any) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return math.nan
    return f


def _exclusion(
    item: RegistryItem,
    regime: RegimeLabel,
    close: float,
    sig: Mapping[str, Any] | None,
    research: bool,
) -> str | None:
    d = item.definition
    if not d.enabled:
        return "disabled"
    if not (d.eligible or (research and d.status in _RESEARCH_STATUSES)):
        return f"status {d.status.value} not eligible"
    if sig is None:
        return "no signal row"
    if regime not in item.spec.regimes:
        return f"regime {regime.value} not supported"
    if sig.get("entry") is not True:
        return "no entry signal"
    stop = _num(sig.get("stop"))
    if not (close > 0 and 0 < stop < close and (close - stop) / close <= MAX_STOP_DISTANCE):
        return "stop outside the 4.5% limit"
    return None


def select(
    row: Mapping[str, Any],
    signals: Mapping[str, Mapping[str, Any]],
    registry: Mapping[str, RegistryItem],
    research: bool,
    evidence: Evidence | None = None,
) -> Selection:
    """``row`` is the pair's classified feature row; ``signals`` maps strategy key to that
    strategy's signal row for the same candle."""
    ev = evidence or Evidence()
    regime = _label(row.get("regime_label"))
    volatility = _label(row.get("vol_label"))
    close = _num(row.get("close"))
    reasons: dict[str, str] = {}
    eligible: list[str] = []
    for key in sorted(registry):
        why = _exclusion(registry[key], regime, close, signals.get(key), research)
        reasons[key] = why or "eligible"
        if why is None:
            eligible.append(key)
    if not eligible:
        return Selection(None, reasons)
    best = min(eligible, key=lambda k: (-ev.edge(k, regime, volatility), k))
    for k in eligible:
        if k != best:
            reasons[k] = f"eligible, not chosen over {best}"
    return Selection(best, reasons)


@dataclass(frozen=True)
class Candidate:
    pair: str
    strategy_key: str
    regime: RegimeLabel
    regime_confidence: float
    quote_vol_24h: float
    entry_price: float
    stop: float
    min_quote_volume_24h: float
    volatility: RegimeLabel | None = None


@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    score: float
    basis: str  # "evidence" or "research-no-evidence"
    components: dict[str, float] = field(default_factory=dict)


def _finite(x: float) -> float:
    return x if math.isfinite(x) else 0.0


def _score(c: Candidate, ev: Evidence, research: bool) -> Ranked:
    floor = LIQUIDITY_FULL_MULTIPLE * c.min_quote_volume_24h
    liq = min(1.0, max(0.0, _finite(c.quote_vol_24h) / floor)) if floor > 0 else 0.0
    conf = min(1.0, max(0.0, _finite(c.regime_confidence)))
    distance = (c.entry_price - c.stop) / c.entry_price if c.entry_price > 0 else math.nan
    cost = 2 * COST_PER_SIDE / distance if distance > 0 else math.inf
    edge = ev.edge(c.strategy_key, c.regime, c.volatility)
    # an invalid stop has an infinite cost and keeps it: such a candidate never trades
    penalty = 0.0 if ev.basis == CELLS_BASIS and math.isfinite(cost) else cost
    components = {
        "expected_edge": edge,
        "regime_confidence": conf,
        "liquidity_factor": liq,
        "cost_penalty": penalty,
        "cost_r": cost,
    }
    if research and ev.lookup(c.strategy_key, c.regime) is None:
        return Ranked(c, conf * liq, "research-no-evidence", components)
    return Ranked(c, edge * conf * liq - penalty, "evidence", components)


def _waived_cost(r: Ranked) -> float:
    """The cost in R that the score leaves out (promotion evidence), 0 when it is subtracted."""
    cost = r.components["cost_r"]
    return 0.0 if r.components["cost_penalty"] == cost else cost


def _order(r: Ranked) -> tuple[float, float, str, str]:
    # rounded so that floating-point noise does not hide a tie from the cost comparison
    score = round(r.score, 12) if math.isfinite(r.score) else r.score
    return -score, _waived_cost(r), r.candidate.pair, r.candidate.strategy_key


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def rank(candidates: Iterable[Candidate], evidence: Evidence, research: bool) -> list[Ranked]:
    """Best first; equal scores ordered by the cost they leave out, then pair and strategy key,
    so runs are repeatable."""
    scored = [_score(c, evidence, research) for c in candidates]
    return sorted(scored, key=_order)


def top(ranked: list[Ranked], research: bool) -> Ranked | None:
    """The one candidate allowed to become a proposal, or None (NO_TRADE): nothing ranked,
    a best score ≤ 0, or — outside research — a tie for first place in both score and cost."""
    if not ranked or not ranked[0].score > 0:
        return None
    if research:
        return ranked[0]
    # every score equal to the best one, not only the neighbours: noise may order them either way
    best = max(r.score for r in ranked)
    level = sorted((r for r in ranked if _close(r.score, best)), key=_waived_cost)
    if len(level) > 1 and _close(_waived_cost(level[0]), _waived_cost(level[1])):
        return None
    return level[0]

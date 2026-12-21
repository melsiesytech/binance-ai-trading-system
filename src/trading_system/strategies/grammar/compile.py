"""Compile a ``GrammarSpec`` into a ``StrategySpec`` over the shared blocks.

The signal frame mirrors the three baseline modules (``entry``, ``stop``, ``target`` and the
columns their exits read), so a grammar spec of a baseline is bit-identical to its module.
The 4.5% tradeable-stop rule is always applied; a spec cannot leave it out.
"""

from __future__ import annotations

import hashlib
import json
import operator
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.versions import ConfigVersion
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES
from trading_system.strategies.base import Params, Row, TradeView, tradeable
from trading_system.strategies.blocks import (
    BLOCKS,
    BLOCKS_CODE_HASH,
    ExitContext,
    first_exit,
    run_columns,
    run_signal,
    run_trail,
)
from trading_system.strategies.grammar.model import (
    BlockRef,
    GrammarSpec,
    canonical_json,
)
from trading_system.strategies.registry import RegistryItem

_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


class MissingFeatureError(ValueError):
    """The feature frame lacks columns the spec reads (fail closed: no signals)."""


def _args(ref: BlockRef, params: Params) -> dict[str, float]:
    """The block's arguments: ArgSpec defaults, then the spec's literals and ``$param`` values."""
    out: dict[str, float] = {}
    for name, spec in BLOCKS[ref.block].args.items():
        value = ref.args.get(name)
        if value is None:
            if spec.default is None:  # pragma: no cover - rejected by the model validator
                raise ValueError(f"{ref.block}.{name} has no value")
            out[name] = spec.default
        elif isinstance(value, str):
            out[name] = params[value[1:]]
        else:
            out[name] = value
    return out


resolve_args = _args  # public alias for the research screener


class GrammarStrategy:
    """A ``StrategySpec`` built from a validated grammar document."""

    def __init__(self, doc: GrammarSpec) -> None:
        self.doc = doc
        self.key = doc.key
        self.regimes = frozenset(doc.market_state.regimes)
        refs = [doc.entry.trigger, *doc.entry.confirmations, *doc.filters, doc.stop, *doc.exits]
        cols: set[str] = set()
        for ref in refs:
            cols |= BLOCKS[ref.block].reads
        cols |= {c.feature for c in doc.market_state.conditions}
        self.features: frozenset[str] = frozenset(cols)
        # Relies on every FEATURES key being "st_"-prefixed (enforced by a unit test).
        self.confirmable: bool = all(
            FEATURES[c].scope in CONFIRMABLE_SCOPES for c in cols if c.startswith("st_")
        )

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        doc = self.doc
        missing = self.features - set(f.columns)
        if missing:
            raise MissingFeatureError(f"{self.key}: feature frame lacks columns {sorted(missing)}")
        close = f["close"]
        stop = run_signal(doc.stop.block, f, **_args(doc.stop, params))
        entry = run_signal(doc.entry.trigger.block, f, **_args(doc.entry.trigger, params))
        for ref in (*doc.entry.confirmations, *doc.filters):
            entry = entry & run_signal(ref.block, f, **_args(ref, params))
        for cond in doc.market_state.conditions:
            col = f[cond.feature]
            entry = entry & col.notna() & _OPS[cond.op](col, cond.value)
        entry = entry & tradeable(close, stop)
        extra: dict[str, pd.Series] = {}
        for ref in doc.exits:
            if BLOCKS[ref.block].columns is not None:
                extra |= run_columns(ref.block, f, stop, **_args(ref, params))
        target = extra.pop("target", None)
        out: dict[str, Any] = {
            "entry": entry.fillna(False).astype(bool),
            "stop": stop,
            "target": target if target is not None else np.nan,
        }
        out.update(extra)
        return pd.DataFrame(out)

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        chain = tuple((ref.block, _args(ref, params)) for ref in self.doc.exits)
        return first_exit(ExitContext.from_trade(trade, row), chain)

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        for ref in self.doc.exits:
            if BLOCKS[ref.block].trail is not None:
                ctx = ExitContext.from_trade(trade, row)
                return float(run_trail(ref.block, ctx, **_args(ref, params)))
        return None


def compile_spec(doc: GrammarSpec) -> GrammarStrategy:
    return GrammarStrategy(doc)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def registry_item(
    doc: GrammarSpec,
    params: Mapping[str, float] | None = None,
    now: datetime | None = None,
) -> RegistryItem:
    """A DRAFT, enabled registry item for ``doc`` with ``params`` over the defaults.

    ParamRange is the search space; the ArgSpec bounds are the safety limits. An override must
    be a known, finite parameter inside the ArgSpec [min, max] of every block argument that
    references it, so a robustness perturbation may step outside the ParamRange. Overrides need
    not be whole numbers: int-kind arguments truncate with ``int()``, as the baseline modules
    do. Overrides are recorded in the config hash."""
    overrides = dict(params or {})
    unknown = set(overrides) - set(doc.params)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)} for {doc.key}")
    refs = [doc.entry.trigger, *doc.entry.confirmations, *doc.filters, doc.stop, *doc.exits]
    for k, v in overrides.items():
        if not np.isfinite(v):
            raise ValueError(f"parameter {k}={v} is not finite for {doc.key}")
        for ref in refs:
            for arg, ref_value in ref.args.items():
                if ref_value != f"${k}":
                    continue
                spec = BLOCKS[ref.block].args[arg]
                if not spec.min <= v <= spec.max:
                    raise ValueError(
                        f"parameter {k}={v} is outside the bounds [{spec.min}, {spec.max}] "
                        f"of {ref.block}.{arg} for {doc.key}"
                    )
    values = {k: p.default for k, p in doc.params.items()} | {
        k: float(v) for k, v in overrides.items()
    }
    at = now or datetime.now(UTC)
    content: dict[str, Any] = {
        "spec": json.loads(canonical_json(doc)),
        "parameter_values": values,
    }
    config_hash = _sha(
        canonical_json(doc)
        + b"\n"
        + json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
        + BLOCKS_CODE_HASH.encode()
    )
    cv = ConfigVersion(recorded_at=at, kind="strategy", config_hash=config_hash, content=content)
    definition = StrategyDefinition(
        recorded_at=at,
        id=uuid.uuid4(),
        strategy_key=doc.key,
        name=doc.name,
        version=doc.version,
        category="grammar",
        description=doc.description,
        supported_regimes=list(doc.market_state.regimes),
        timeframes=["1h"],
        parameters={
            "values": values,
            "ranges": {k: [p.min, p.max] for k, p in doc.params.items()},
        },
        code_hash=BLOCKS_CODE_HASH,
        status=StrategyStatus.DRAFT,
        enabled=True,
        config_version_id=cv.id,
    )
    return RegistryItem(
        spec=GrammarStrategy(doc), definition=definition, config_version=cv, params=values
    )

"""Shared rule blocks (docs/STRATEGY_ENGINE_SPECIFICATION.md, Phase 10).

A block is one named, parameterised rule: an entry trigger, a confirmation, a filter, a
stop or an exit. The three baseline strategies and the grammar compiler call the same
block functions, so a rule has exactly one implementation. Blocks are pure functions of
closed-candle feature columns; ``signal``/``columns`` are vectorised and causal (row t
uses rows ≤ t), ``hit``/``trail`` take an :class:`ExitContext` whose members are scalars
(Conductor, one open trade) or numpy arrays (screener) and use the same expressions.

``BLOCKS_CODE_HASH`` covers every file of this package; the strategy registry mixes it
into each strategy's code hash, so editing a block makes every strategy a new version.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

if TYPE_CHECKING:
    from trading_system.strategies.base import Row, TradeView


@dataclass(frozen=True)
class ArgSpec:
    kind: Literal["int", "float"]
    min: float
    max: float
    default: float | None = None


@dataclass(frozen=True)
class ExitContext:
    """What an exit block may read. Scalars for one trade, numpy arrays for many."""

    close: Any
    row: Mapping[str, Any]
    entry_price: float
    stop: float
    target: float | None
    highest_close: Any
    hours_open: Any

    @classmethod
    def from_trade(cls, trade: TradeView, row: Row) -> ExitContext:
        return cls(
            close=row["close"],
            row=row,
            entry_price=trade.entry_price,
            stop=trade.stop,
            target=trade.target,
            highest_close=trade.highest_close,
            hours_open=trade.hours_open,
        )


@dataclass(frozen=True)
class BlockDef:
    name: str
    kind: Literal["trigger", "confirmation", "filter", "stop", "exit"]
    args: Mapping[str, ArgSpec]
    reads: frozenset[str]
    signal: Callable[..., pd.Series] | None = None
    columns: Callable[..., dict[str, pd.Series]] | None = None
    hit: Callable[..., Any] | None = None
    trail: Callable[..., Any] | None = None
    reason: str | None = None


def _block_files(root: Path) -> list[Path]:
    return sorted(root.glob("*.py"))


def _code_hash(root: Path | None = None) -> str:
    """sha256 over the sorted ``(file name, text)`` of every block file in ``root``
    (default: this package).

    Text is read as UTF-8 with universal newlines, so the hash does not depend on the locale
    or on CRLF/LF line endings of a Windows checkout. An empty library fails closed.
    """
    if root is None:
        root = Path(__file__).resolve().parent
    files = _block_files(root)
    if not files:
        raise ValueError(f"no block files under {root}: refusing to hash an empty block library")
    parts = [(p.name, p.read_text(encoding="utf-8")) for p in files]
    payload = "\n".join(f"{name}\n{source}" for name, source in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


BLOCKS_CODE_HASH: str = _code_hash()

from trading_system.strategies.blocks import entry, exits, stops  # noqa: E402

BLOCKS: dict[str, BlockDef] = {
    b.name: b for b in (*entry.BLOCK_LIST, *stops.BLOCK_LIST, *exits.BLOCK_LIST)
}


def first_exit(ctx: ExitContext, chain: Sequence[tuple[str, Mapping[str, float]]]) -> str | None:
    """The reason of the first exit block in ``chain`` (order matters) that fires.

    Scalar (Conductor, one open trade) path only: the vectorised screener does not call it.
    """
    for name, args in chain:
        block = BLOCKS[name]
        if block.hit is not None and block.hit(ctx, **args):
            return block.reason
    return None


def run_signal(name: str, f: pd.DataFrame, **args: float) -> pd.Series:
    """Evaluate the vectorised ``signal`` of a trigger, confirmation, filter or stop block."""
    fn = BLOCKS[name].signal
    if fn is None:
        raise ValueError(f"block {name!r} has no signal")
    return fn(f, **args)


def run_columns(name: str, f: pd.DataFrame, stop: pd.Series, **args: float) -> dict[str, pd.Series]:
    """Evaluate the ``columns`` of an exit block (the signal columns its ``hit`` reads)."""
    fn = BLOCKS[name].columns
    if fn is None:
        raise ValueError(f"block {name!r} has no columns")
    return fn(f, stop, **args)


def run_trail(name: str, ctx: ExitContext, **args: float) -> Any:
    fn = BLOCKS[name].trail
    if fn is None:
        raise ValueError(f"block {name!r} has no trail")
    return fn(ctx, **args)

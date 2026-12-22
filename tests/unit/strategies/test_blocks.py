"""The shared block library: argument bounds, scalar/array agreement, causality, hashing."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.pipeline import build_features
from trading_system.integrations.freqtrade.pipeline import resample_4h
from trading_system.strategies import blocks as blocks_package
from trading_system.strategies import registry as registry_module
from trading_system.strategies.blocks import (
    BLOCKS,
    BLOCKS_CODE_HASH,
    ArgSpec,
    BlockDef,
    ExitContext,
    _block_files,
    _code_hash,
)
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
BLOCKS_DIR = Path(blocks_package.__file__).resolve().parent
EXITS = sorted(n for n, b in BLOCKS.items() if b.kind == "exit")
EVALUATED = sorted(n for n, b in BLOCKS.items() if b.signal is not None or b.columns is not None)

# Argument values inside every block's bounds, used where a block needs explicit arguments.
ARGS: dict[str, dict[str, float]] = {
    "rsi_cross_up": {"level": 40.0},
    "close_below_lower_band": {"period": 20, "std": 2.0},
    "donchian_breakout": {"lookback": 20},
    "rsi_below": {"level": 30.0},
    "volume_above_sma": {"mult": 1.5},
    "h4_uptrend": {},
    "atr_pct_rank_between": {"lo": 0.2, "hi": 0.8},
    "min_quote_volume_24h": {"usdt": 1e6},
    "atr_stop": {"mult": 2.0},
    "swing_low_stop": {"lookback": 10, "atr_buffer": 0.5},
    "percent_stop": {"pct": 2.0},
    "r_target": {"r": 2.0},
    "h4_trend_break": {},
    "middle_band": {"period": 20, "std": 2.0},
    "donchian_exit": {"lookback": 10},
    "atr_trail": {"mult": 2.5},
    "time_stop": {"hours": 72},
    "rsi_cross_down": {"level": 70.0},
}


def _frame(seed: int) -> pd.DataFrame:
    df = synthetic_1h(1500, seed)
    return build_features(df, resample_4h(df))


def test_args_table_covers_every_block() -> None:
    assert set(ARGS) == set(BLOCKS)


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_block_args_have_bounds(name: str) -> None:
    block = BLOCKS[name]
    assert isinstance(block, BlockDef) and block.name == name
    assert isinstance(block.reads, frozenset)
    assert block.reads or name == "time_stop", "a block declares the columns it reads"
    for arg, spec in block.args.items():
        assert isinstance(spec, ArgSpec), (name, arg)
        assert spec.kind in ("int", "float")
        assert np.isfinite(spec.min) and np.isfinite(spec.max) and spec.min < spec.max
        if spec.default is not None:
            assert spec.min <= spec.default <= spec.max
        if arg in ARGS[name]:
            assert spec.min <= ARGS[name][arg] <= spec.max
    if block.kind == "exit":
        assert block.reason or block.trail is not None
    else:
        assert block.signal is not None


@pytest.mark.parametrize("name", EVALUATED)
def test_every_block_is_causal(name: str) -> None:
    """Truncating the future never changes a value already computed (look-ahead test)."""
    block = BLOCKS[name]
    f = _frame(5)

    def evaluate(frame: pd.DataFrame) -> pd.DataFrame:
        args = ARGS[name]
        stop = frame["close"] - 2.0 * frame["atr14"]
        if block.signal is not None:
            return pd.DataFrame({"v": block.signal(frame, **args)})
        assert block.columns is not None
        return pd.DataFrame(block.columns(frame, stop, **args))

    full = evaluate(f)
    for cut in (700, 1100, 1499):
        part = evaluate(f.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=True)


@pytest.mark.parametrize("name", EXITS)
def test_scalar_and_array_exit_agree(name: str) -> None:
    block = BLOCKS[name]
    f = _frame(3).iloc[300:900].reset_index(drop=True)
    rng = np.random.default_rng(9)
    n = len(f)
    stop = f["close"] - 2.0 * f["atr14"]
    cols = block.columns(f, stop, **ARGS[name]) if block.columns else {}
    data: dict[str, Any] = {
        **{c: f[c].to_numpy() for c in f.columns if c != "date"},
        **{k: v.to_numpy() for k, v in cols.items()},
    }
    entry = f["close"].to_numpy() * rng.uniform(0.98, 1.02, n)
    stop_arr = entry * rng.uniform(0.95, 0.99, n)
    target = np.where(rng.random(n) < 0.8, entry * rng.uniform(0.99, 1.06, n), np.nan)
    highest = entry * rng.uniform(1.0, 1.05, n)
    hours = rng.uniform(0, 120, n)
    ctx = ExitContext(
        close=data["close"],
        row=data,
        entry_price=entry,
        stop=stop_arr,
        target=target,
        highest_close=highest,
        hours_open=hours,
    )
    for fn, label in ((block.hit, "hit"), (block.trail, "trail")):
        if fn is None:
            continue
        array = np.asarray(fn(ctx, **ARGS[name]))
        assert array.shape == (n,), label
        for i in range(n):
            scalar_ctx = ExitContext(
                close=data["close"][i],
                row={k: v[i] for k, v in data.items()},
                entry_price=entry[i],
                stop=stop_arr[i],
                target=None if np.isnan(target[i]) else target[i],
                highest_close=highest[i],
                hours_open=hours[i],
            )
            one = np.asarray(fn(scalar_ctx, **ARGS[name]))
            assert one == array[i] or (np.isnan(one) and np.isnan(array[i])), (label, i)
    if block.hit is not None:
        assert block.reason, "an exit that can fire names its reason"
        assert np.asarray(block.hit(ctx, **ARGS[name])).any() or name in ("rsi_cross_down",)


def test_exit_reasons_are_the_existing_ones() -> None:
    reasons = {n: BLOCKS[n].reason for n in EXITS}
    assert reasons == {
        "r_target": "target",
        "h4_trend_break": "trend_break",
        "middle_band": "middle_band",
        "donchian_exit": "donchian_exit",
        "atr_trail": None,
        "time_stop": "time_stop",
        "rsi_cross_down": "opposite_signal",
    }


def test_blocks_code_hash_is_sha256_hex() -> None:
    assert len(BLOCKS_CODE_HASH) == 64 and int(BLOCKS_CODE_HASH, 16) >= 0


def test_code_hash_covers_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    before = load_registry(ROOT / "config" / "strategies")
    monkeypatch.setattr(registry_module, "BLOCKS_CODE_HASH", "0" * 64)
    after = load_registry(ROOT / "config" / "strategies")
    for key, item in before.items():
        assert item.definition.code_hash != after[key].definition.code_hash
        assert item.config_version.config_hash != after[key].config_version.config_hash


def test_code_hash_is_sha256_of_every_block_file(tmp_path: Path) -> None:
    (tmp_path / "b.py").write_text("second\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("first\n", encoding="utf-8")
    payload = "a.py\nfirst\n\nb.py\nsecond\n"
    assert _code_hash(tmp_path) == hashlib.sha256(payload.encode()).hexdigest()


def test_code_hash_refuses_an_empty_block_library(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no block files"):
        _code_hash(tmp_path)


def test_code_hash_covers_the_known_block_files() -> None:
    names = {p.name for p in _block_files(BLOCKS_DIR)}
    assert {"__init__.py", "entry.py", "exits.py", "stops.py"} <= names


def test_frozen_dataclasses() -> None:
    assert dataclasses.is_dataclass(ArgSpec) and dataclasses.is_dataclass(BlockDef)
    arg = ArgSpec("int", 1, 10, 5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        arg.min = 0.0  # type: ignore[misc]
    ctx = ExitContext(
        close=1.0,
        row={},
        entry_price=1.0,
        stop=0.9,
        target=None,
        highest_close=1.0,
        hours_open=0.0,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.stop = 0.5  # type: ignore[misc]
    block = BLOCKS["time_stop"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        block.reason = "other"  # type: ignore[misc]

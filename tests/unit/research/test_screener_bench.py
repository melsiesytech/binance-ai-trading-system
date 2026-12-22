"""Screener throughput, scaled: the plan's target is 1,000 variants/hour on the PC for a
30-pair x 3-year store; 3 pairs x one year is 1/30 of it, so 40 variants in 10 s is the
target with a 2x CI margin."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from features.statekit import synthetic_1h

from research import screenkit as sk
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.settings import ResearchSettings
from trading_system.research.screener.data import bases_from_frames
from trading_system.research.screener.run import param_grid, run_variants
from trading_system.strategies.grammar.compile import compile_spec
from trading_system.strategies.grammar.model import library

ROOT = Path(__file__).resolve().parents[3]
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml").model_copy(
    update={"min_quote_volume_24h": 0.0}
)


@pytest.mark.benchmark
def test_screener_throughput_scaled() -> None:
    doc = library()["trend-pullback"]
    state = [c for c in compile_spec(doc).features if c.startswith("st_")]
    frames = {f"P{k}/USDT": synthetic_1h(8760, 40 + k, taker=False) for k in range(3)}
    bases = bases_from_frames(frames, REGIME, state, reference=None)  # built once
    end = max(b.frame["date"].max() for b in bases.values()) + sk.H
    variants = param_grid(doc, 3, 40)
    assert len(variants) == 40
    t0 = time.perf_counter()
    results = run_variants(
        bases,
        doc,
        variants,
        sk.COSTS,
        sk.START.replace(year=2024, month=1, day=1),
        end.to_pydatetime(),
        ResearchSettings(half_spread=0.0002, est_slippage=0.0005),
        REGIME,
        jobs=1,
    )
    seconds = time.perf_counter() - t0
    print(
        f"\nscreener throughput: {len(results)} variants in {seconds:.2f} s = "
        f"{len(results) / seconds * 3600:,.0f} variants/hour (3 pairs x 8,760 candles)"
    )
    assert len(results) == 40
    assert seconds <= 10.0

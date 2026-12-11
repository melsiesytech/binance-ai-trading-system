"""The drift rule (owner decision 2026-12-11: pause entries and alert)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from trading_system.ops.config import load_ops_config
from trading_system.ops.drift import drift_check

ROOT = Path(__file__).resolve().parents[3]
CFG = load_ops_config(ROOT / "config/ops/ops.yaml").drift
EXP, DD = Decimal("0.3"), Decimal("20")  # holdout expectancy 0.3 R, max drawdown 20 R


def test_fewer_than_ten_trades_never_pause() -> None:
    v = drift_check([-1.0] * 9, EXP, DD, CFG)
    assert not v.paused and v.n == 9 and "too few" in v.reason


def test_clear_underperformance_pauses() -> None:
    v = drift_check([-1.0, -1.0, 0.5, -1.0, -1.0, -0.8, 0.2, -1.0, -1.0, -1.0], EXP, DD, CFG)
    assert v.paused and v.upper_r is not None and v.upper_r < float(EXP)
    assert "below the backtest" in v.reason


def test_results_inside_the_band_do_not_pause() -> None:
    v = drift_check([1.5, -1.0, 0.8, -1.0, 2.0, -1.0, 0.4, -1.0, 1.2, -0.6], EXP, DD, CFG)
    assert not v.paused


def test_noisy_but_slightly_low_results_do_not_pause() -> None:
    v = drift_check([2.0, -1.0] * 5, EXP, DD, CFG)  # mean 0.5 R
    assert not v.paused


def test_cumulative_drawdown_floor_pauses_on_its_own() -> None:
    # 12 trades: big wins early then a slide below -(20 R x 1.5) = -30 R from the peak
    trades = [10.0, 10.0] + [-5.0] * 8 + [10.0, 10.0]
    v = drift_check(trades, EXP, Decimal("5"), CFG)  # floor 7.5 R
    assert v.paused and "drawdown" in v.reason


def test_no_drawdown_reference_skips_that_rule() -> None:
    trades = [10.0, 10.0] + [-5.0] * 8 + [10.0, 10.0]
    v = drift_check(trades, Decimal("-5"), None, CFG)
    assert not v.paused

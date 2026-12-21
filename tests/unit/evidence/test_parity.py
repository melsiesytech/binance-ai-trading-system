from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from trading_system.evidence.parity import (
    MAX_EXPECTANCY_DIFF_R,
    MIN_TRADE_MATCH,
    MIN_TRADES,
    ParityResult,
    ParityTrade,
    compare,
    passes,
    result_metrics,
    trade_row,
)

T0 = datetime(2026, 1, 5, tzinfo=UTC)
H = timedelta(hours=1)
LIMITS = {
    "min_trade_match": Decimal("0.95"),
    "max_expectancy_diff_r": Decimal("0.05"),
    "min_trades": 30,
}


def _t(i: int, r: float | None = 1.0, pair: str = "BTC/USDT", hold: int = 5) -> ParityTrade:
    return ParityTrade(pair, T0 + 10 * i * H, T0 + (10 * i + hold) * H, r)


def _result(share: float, diff: float | None, ft_trades: int = 40) -> ParityResult:
    return ParityResult(
        screener_trades=ft_trades,
        freqtrade_trades=ft_trades,
        matched=ft_trades,
        match_share=share,
        expectancy_screener_r=0.1,
        expectancy_freqtrade_r=None if diff is None else 0.1 + diff,
        expectancy_diff_r=diff,
        unmatched_screener=[],
        unmatched_freqtrade=[],
    )


def test_match_on_pair_entry_and_exit_candle() -> None:
    a = _t(0)
    # same candles (times inside the candle are floored to the hour): a match
    same = ParityTrade("BTC/USDT", a.entry_at + timedelta(minutes=30), a.exit_at, 0.5)
    assert compare([a], [same]).matched == 1
    # another pair, another entry candle, another exit candle: no match
    for other in (
        ParityTrade("ETH/USDT", a.entry_at, a.exit_at, 1.0),
        ParityTrade("BTC/USDT", a.entry_at + H, a.exit_at, 1.0),
        ParityTrade("BTC/USDT", a.entry_at, a.exit_at + H, 1.0),
    ):
        res = compare([a], [other])
        assert res.matched == 0
        assert res.match_share == 0.0


def test_match_is_one_to_one() -> None:
    a = _t(0)
    res = compare([a, a], [a])
    assert res.matched == 1
    assert res.match_share == pytest.approx(0.5)
    assert res.unmatched_screener == [a]
    assert res.unmatched_freqtrade == []


def test_share_uses_larger_side() -> None:
    screener = [_t(i) for i in range(20)]
    freqtrade = [_t(i) for i in range(19)] + [_t(i, pair="ETH/USDT") for i in range(2)]
    res = compare(screener, freqtrade)
    assert (res.screener_trades, res.freqtrade_trades, res.matched) == (20, 21, 19)
    assert res.match_share == pytest.approx(19 / 21)
    res = compare(freqtrade, screener)
    assert res.match_share == pytest.approx(19 / 21)


def test_share_zero_when_both_empty() -> None:
    res = compare([], [])
    assert res.match_share == 0.0
    assert res.expectancy_screener_r is None
    assert res.expectancy_diff_r is None
    assert not passes(res, **LIMITS)


def test_expectancy_diff_over_all_trades() -> None:
    # matched or not, every trade with an R counts; trades without R are left out
    screener = [_t(0, 1.0), _t(1, -1.0), _t(2, 0.6), _t(3, None)]
    freqtrade = [_t(0, 1.1), _t(1, -0.9), _t(5, 0.2, pair="ETH/USDT")]
    res = compare(screener, freqtrade)
    assert res.expectancy_screener_r == pytest.approx(0.2)
    assert res.expectancy_freqtrade_r == pytest.approx(0.4 / 3)
    assert res.expectancy_diff_r == pytest.approx(abs(0.2 - 0.4 / 3))


def test_expectancy_none_without_r() -> None:
    res = compare([_t(0, None)], [_t(0, 1.0)])
    assert res.matched == 1
    assert res.expectancy_screener_r is None
    assert res.expectancy_freqtrade_r == pytest.approx(1.0)
    assert res.expectancy_diff_r is None


def test_passes_boundaries() -> None:
    assert passes(_result(0.95, 0.0), **LIMITS)
    assert not passes(_result(0.9499, 0.0), **LIMITS)
    assert passes(_result(1.0, 0.0499), **LIMITS)
    assert not passes(_result(1.0, 0.05), **LIMITS)
    assert not passes(_result(1.0, None), **LIMITS)
    assert passes(_result(1.0, 0.0, ft_trades=30), **LIMITS)
    assert not passes(_result(1.0, 0.0, ft_trades=29), **LIMITS)


def test_passes_with_a_computed_share_at_the_boundary() -> None:
    # 19 of 20 is the float 0.95 (just below the decimal 0.95): it still passes
    screener = [_t(i) for i in range(40)]
    freqtrade = [_t(i) for i in range(38)] + [_t(i, pair="ETH/USDT") for i in range(2)]
    res = compare(screener, freqtrade)
    assert res.match_share == 38 / 40
    assert passes(res, **LIMITS)


def test_unmatched_listed() -> None:
    screener = [_t(0), _t(1), _t(2)]
    freqtrade = [_t(0), _t(2, hold=6), _t(7)]
    res = compare(screener, freqtrade)
    assert res.matched == 1
    assert res.unmatched_screener == [_t(1), _t(2)]
    assert res.unmatched_freqtrade == [_t(2, hold=6), _t(7)]


def test_naive_times_refused() -> None:
    naive = ParityTrade("BTC/USDT", datetime(2026, 1, 5), datetime(2026, 1, 5, 3), 1.0)  # noqa: DTZ001
    with pytest.raises(ValueError, match="timezone"):
        compare([naive], [])


def test_spec_thresholds_until_gate_yaml() -> None:
    assert Decimal("0.95") == MIN_TRADE_MATCH
    assert Decimal("0.05") == MAX_EXPECTANCY_DIFF_R
    assert MIN_TRADES == 30


def test_metrics_and_rows_are_json_ready() -> None:
    res = compare([_t(0, 1.0), _t(1, None)], [_t(0, 0.5)])
    m = result_metrics(res)
    assert m == {
        "screener_trades": 2,
        "freqtrade_trades": 1,
        "matched": 1,
        "match_share": 0.5,
        "expectancy_screener_r": 1.0,
        "expectancy_freqtrade_r": 0.5,
        "expectancy_diff_r": 0.5,
    }
    assert trade_row(_t(1, None)) == {
        "pair": "BTC/USDT",
        "entry_at": "2026-01-05T10:00:00+00:00",
        "exit_at": "2026-01-05T15:00:00+00:00",
        "r": None,
    }

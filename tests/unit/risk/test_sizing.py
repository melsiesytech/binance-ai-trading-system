from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.config.risk import RiskConfig
from trading_system.domain.market import TradingPair
from trading_system.risk.sizing import SizingResult, size_position

D = Decimal


def _pair(amount_step: str) -> TradingPair:
    return TradingPair(
        pair="BTC/USDT",
        base="BTC",
        price_step=D("0.01"),
        amount_step=D(amount_step),
        min_notional=D("5"),
    )


HUNDRED = D("100")


def _size(
    cfg: RiskConfig,
    *,
    equity: str = "100",
    cash: str = "100",
    open_notional: str = "0",
    entry: str = "100",
    stop: str = "99",
    amount_step: str = "0.00000001",
) -> SizingResult:
    return size_position(
        equity=D(equity),
        available_cash=D(cash),
        open_notional=D(open_notional),
        entry_price=D(entry),
        stop_price=D(stop),
        pair=_pair(amount_step),
        config=cfg,
    )


@pytest.mark.parametrize(
    ("stop", "expected", "below"),
    [
        ("99", "20.8", False),
        ("98", "11.4", False),
        ("97", "7.8", False),
        ("96", "6.0", False),
        ("95", "4.8", True),
    ],
)
def test_spec_table_at_100_usdt(
    risk_config: RiskConfig, stop: str, expected: str, below: bool
) -> None:
    r = _size(risk_config, stop=stop)
    assert r.binding == "risk_budget"
    assert r.notional.quantize(D("0.1")) == D(expected)
    assert r.below_min_notional is below


def test_per_asset_cap_binds(risk_config: RiskConfig) -> None:
    r = _size(risk_config, stop="99.9")  # 0.1% stop → budget 0.25/0.003 = 83.3
    assert r.binding == "per_asset_cap"
    assert r.notional == D("25")


def test_exposure_headroom_binds(risk_config: RiskConfig) -> None:
    r = _size(risk_config, stop="99.9", open_notional="40")  # 50 - 40 = 10
    assert r.binding == "exposure_headroom"
    assert r.notional == D("10")


def test_available_cash_binds(risk_config: RiskConfig) -> None:
    r = _size(risk_config, stop="99.9", cash="7")
    assert r.binding == "available_cash"
    assert r.notional == D("7")


@pytest.mark.parametrize(
    ("open_notional", "cash"), [("50", "100"), ("60", "100"), ("0", "0"), ("0", "-1")]
)
def test_no_headroom_gives_zero(risk_config: RiskConfig, open_notional: str, cash: str) -> None:
    r = _size(risk_config, open_notional=open_notional, cash=cash)
    assert r.notional == 0
    assert r.amount == 0
    assert r.below_min_notional is True


def test_amount_floored_to_step(risk_config: RiskConfig) -> None:
    r = _size(risk_config, stop="99", amount_step="0.001")  # 20.83/100 = 0.2083 → 0.208
    assert r.amount == D("0.208")
    assert r.amount * D("100") <= r.notional


@pytest.mark.parametrize(
    ("entry", "stop"), [("100", "100"), ("100", "101"), ("0", "-1"), ("100", "0"), ("100", "-5")]
)
def test_invalid_prices_raise(risk_config: RiskConfig, entry: str, stop: str) -> None:
    with pytest.raises(ValueError):
        _size(risk_config, entry=entry, stop=stop)


def test_non_positive_equity_raises(risk_config: RiskConfig) -> None:
    with pytest.raises(ValueError):
        _size(risk_config, equity="0")


money = st.decimals(min_value=D("1"), max_value=D("100000"), places=2)
fraction = st.decimals(min_value=D("0.001"), max_value=D("0.5"), places=4)
steps = st.sampled_from(["1", "0.1", "0.001", "0.00001", "0.00000001"])


@settings(max_examples=300, deadline=None)
@given(equity=money, cash=money, used=fraction, stop_frac=fraction, entry=money, step=steps)
def test_properties(
    risk_config: RiskConfig,
    equity: Decimal,
    cash: Decimal,
    used: Decimal,
    stop_frac: Decimal,
    entry: Decimal,
    step: str,
) -> None:
    open_notional = equity * used
    stop = entry * (1 - stop_frac)
    r = size_position(
        equity=equity,
        available_cash=cash,
        open_notional=open_notional,
        entry_price=entry,
        stop_price=stop,
        pair=_pair(step),
        config=risk_config,
    )
    caps = [
        equity * risk_config.risk_per_trade / (stop_frac + risk_config.round_trip_fee),
        equity * risk_config.max_allocation_per_asset,
        equity * risk_config.max_total_exposure - open_notional,
        cash,
    ]
    assert r.notional <= max(min(caps), D(0))
    assert r.notional >= 0
    assert r.amount % D(step) == 0
    assert r.amount * entry <= r.notional
    # monotone: lower equity or wider stop never sizes up
    smaller = size_position(
        equity=equity / 2,
        available_cash=cash,
        open_notional=open_notional,
        entry_price=entry,
        stop_price=stop,
        pair=_pair(step),
        config=risk_config,
    )
    wider = size_position(
        equity=equity,
        available_cash=cash,
        open_notional=open_notional,
        entry_price=entry,
        stop_price=entry * (1 - min(stop_frac * 2, D("0.99"))),
        pair=_pair(step),
        config=risk_config,
    )
    assert smaller.notional <= r.notional
    assert wider.notional <= r.notional

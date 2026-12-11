"""Contract tests: the risk bridge inside the real Freqtrade 2026.11 backtester.

Freqtrade can only enter what the risk engine approved, for the approved pair and
candle, at no more than the approved notional — even when it bumps the stake itself.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from freqtrade.optimize.backtesting import Backtesting  # noqa: E402
from freqtrade.resolvers import StrategyResolver  # noqa: E402
from freqtrade.strategy import IStrategy  # noqa: E402
from pandas import DataFrame  # noqa: E402

from trading_system.domain.decisions import RiskCheckResult, RiskDecision  # noqa: E402
from trading_system.domain.enums import RiskOutcome  # noqa: E402
from trading_system.integrations.freqtrade.risk_bridge import RiskBridge  # noqa: E402

from .conftest import _ohlcv  # noqa: E402
from .test_conductor_contract import _conductor, _instance  # noqa: E402

pytestmark = pytest.mark.contract

SIGNAL = datetime(2025, 2, 20, 5, tzinfo=UTC)  # BTC signal candle; entry at 06:00
_BTC = _ohlcv("BTC/USDT")
# Freqtrade's backtest entry rate is the 06:00 open; one cent above it is the sized entry
ENTRY = f"{_BTC.loc[_BTC['date'] == SIGNAL + timedelta(hours=1), 'open'].iloc[0] + 0.01:.2f}"


def _approved(notional: str) -> RiskDecision:
    return RiskDecision(
        recorded_at=SIGNAL,
        proposal_id=uuid.uuid4(),
        config_version_id=uuid.uuid4(),
        engine_version="1.0.0",
        outcome=RiskOutcome.APPROVED,
        checks=[RiskCheckResult(code="MIN_NOTIONAL", passed=True, measured=notional, limit="5")],
        approved_notional=Decimal(notional),
        inputs={"entry_price": ENTRY, "slippage_limit": "0.001"},
    )


class Injected:
    def __init__(self, decision: RiskDecision | None, raises: bool = False) -> None:
        self.decision, self.raises, self.asked = decision, raises, 0

    def decision_for(self, pair: str, candle_open: datetime, now: datetime) -> RiskDecision | None:
        self.asked += 1
        if self.raises:
            raise RuntimeError("source crashed")
        return self.decision if (pair, candle_open) == ("BTC/USDT", SIGNAL) else None


def _signalling(
    base: type[IStrategy],
    source: Injected,
    raw_stake: float | None = None,
    every_candle: bool = False,
) -> type[IStrategy]:
    class Signal(base):  # type: ignore[valid-type,misc]
        def __init__(self, config: dict[str, Any]) -> None:
            super().__init__(config)
            self.risk_bridge = RiskBridge(source, self.timeframe)

        def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
            hit = dataframe["date"] == SIGNAL
            dataframe["enter_long"] = 1 if every_candle else hit.astype(int)
            return dataframe

        def _decide_stake(self, **kw: Any) -> float:
            if raw_stake is not None:  # bypass the bridge's own min-stake guard
                return raw_stake if raw_stake > 0 else float(kw["proposed_stake"])
            return super()._decide_stake(**kw)  # type: ignore[no-any-return]

    return Signal


def _trades(
    config: dict[str, Any], cls: type[IStrategy], monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    import copy

    cfg = copy.deepcopy(config)
    cfg["strategy"] = cls.__name__
    monkeypatch.setattr(
        StrategyResolver,
        "_load_strategy",
        staticmethod(lambda strategy_name, config, extra_dir=None: _instance(cls, config)),
    )
    bt = Backtesting(cfg)
    bt.start()
    return list(bt.results["strategy"][cls.__name__]["trades"])


def test_no_decision_no_trades(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    src = Injected(None)
    cls = _signalling(_conductor(offline_backtest_config), src, every_candle=True)
    assert _trades(offline_backtest_config, cls, monkeypatch) == []
    assert src.asked > 0


def test_approved_decision_enters_once_within_notional(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    src = Injected(_approved("10.8"))
    cls = _signalling(_conductor(offline_backtest_config), src, every_candle=True)
    trades = _trades(offline_backtest_config, cls, monkeypatch)
    assert len(trades) == 1
    t = trades[0]
    assert t["pair"] == "BTC/USDT"
    assert str(t["open_date"]).startswith(str(SIGNAL + timedelta(hours=1))[:16])
    assert t["stake_amount"] <= 10.8 * 1.0001
    assert t["amount"] * t["open_rate"] <= 10.8 * 1.0001


def test_stake_above_approval_refused(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sizing hands Freqtrade its own (larger) proposed stake: the re-check refuses it."""
    src = Injected(_approved("10.8"))
    cls = _signalling(_conductor(offline_backtest_config), src, raw_stake=0.0)
    assert _trades(offline_backtest_config, cls, monkeypatch) == []


def test_freqtrade_min_stake_bump_refused(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Freqtrade's minimum stake here is about 5.53 USDT (min cost 5 plus its reserve).
    A 5.20 stake is bumped up to it (above the 5.20 approval) or rounded down below the
    5 USDT exchange minimum; confirm_trade_entry refuses both, and nothing it saw would
    have fitted inside the approval."""
    seen: list[float] = []
    base = _signalling(
        _conductor(offline_backtest_config), Injected(_approved("5.2")), raw_stake=5.2
    )

    class Watch(base):  # type: ignore[valid-type,misc]
        def _decide_entry(self, **kw: Any) -> bool:
            seen.append(kw["amount"] * kw["rate"])
            return super()._decide_entry(**kw)  # type: ignore[no-any-return]

    assert _trades(offline_backtest_config, Watch, monkeypatch) == []
    assert seen and any(v > 5.2 * 1.0001 for v in seen)  # Freqtrade bumped the stake
    assert not any(5 <= v <= 5.2 * 1.0001 for v in seen)
    cls2 = _signalling(_conductor(offline_backtest_config), Injected(_approved("5.2")))
    assert _trades(offline_backtest_config, cls2, monkeypatch) == []  # bridge says 0 itself


def test_crashing_source_no_trades(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    src = Injected(_approved("10.8"), raises=True)
    cls = _signalling(_conductor(offline_backtest_config), src, every_candle=True)
    assert _trades(offline_backtest_config, cls, monkeypatch) == []
    assert src.asked > 0

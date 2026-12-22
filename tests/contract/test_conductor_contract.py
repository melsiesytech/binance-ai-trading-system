"""Contract tests: ConductorStrategy inside the real Freqtrade 2026.11 backtester.

They prove that (a) the strategy loads, (b) unsafe merged configs stop it, (c) no
trade can happen while the adapter says "no", even when its decision code crashes,
and (d) Freqtrade itself still fails OPEN — the reason the adapter must fail closed.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from freqtrade.optimize.backtesting import Backtesting  # noqa: E402
from freqtrade.resolvers import StrategyResolver  # noqa: E402
from freqtrade.strategy import IStrategy  # noqa: E402
from pandas import DataFrame  # noqa: E402

from trading_system.config.safety import UnsafeConfigurationError  # noqa: E402

pytestmark = pytest.mark.contract


def _run(
    config: dict[str, Any], strategy: type[IStrategy], monkeypatch: pytest.MonkeyPatch
) -> tuple[int, IStrategy]:
    """Backtest an explicit strategy class through Freqtrade's public Backtesting.start().
    Returns (total trades, the strategy instance used)."""
    cfg = copy.deepcopy(config)
    cfg["strategy"] = strategy.__name__
    # Replace only the class lookup step; Freqtrade's own attribute handling and
    # validation in load_strategy still run (Freqtrade 2026.11 internals).
    monkeypatch.setattr(
        StrategyResolver,
        "_load_strategy",
        staticmethod(lambda strategy_name, config, extra_dir=None: _instance(strategy, config)),
    )
    bt = Backtesting(cfg)
    bt.start()
    total = bt.results["strategy"][strategy.__name__]["total_trades"]
    return int(total), bt.strategylist[0]


def _instance(strategy: type[IStrategy], config: dict[str, Any]) -> IStrategy:
    inst = strategy(config)
    inst.__file__ = __file__  # the resolver normally sets this; only used for cache hashing
    return inst


def _conductor(config: dict[str, Any]) -> type[IStrategy]:
    """ConductorStrategy with its Phase 5 pipeline left unstarted: these tests pin the
    adapter's own fail-closed behaviour when nothing approves (test_pipeline_contract.py
    covers the pipeline)."""
    base = type(StrategyResolver.load_strategy(copy.deepcopy(config)))

    class NoPipeline(base):  # type: ignore[valid-type,misc]
        def _start_pipeline(self) -> None:
            return None

    NoPipeline.__name__ = base.__name__
    return NoPipeline


def test_strategy_loads(offline_backtest_config: dict[str, Any]) -> None:
    strat = StrategyResolver.load_strategy(copy.deepcopy(offline_backtest_config))
    assert type(strat).__name__ == "ConductorStrategy"
    assert strat.timeframe == "1h"
    assert strat.can_short is False


@pytest.mark.parametrize(
    "key, value", [("dry_run", False), ("trading_mode", "futures"), ("max_open_trades", 3)]
)
def test_strategy_refuses_unsafe_config(
    offline_backtest_config: dict[str, Any], key: str, value: Any
) -> None:
    cfg = copy.deepcopy(offline_backtest_config) | {key: value}
    with pytest.raises(Exception) as exc:  # Freqtrade may wrap our error
        StrategyResolver.load_strategy(cfg)
    chain = []
    e: BaseException | None = exc.value
    while e is not None:
        chain.append(e)
        e = e.__cause__ or e.__context__
    assert any(isinstance(x, UnsafeConfigurationError) for x in chain) or key in str(exc.value)


def test_backtest_runs_with_zero_trades(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    trades, _ = _run(offline_backtest_config, _conductor(offline_backtest_config), monkeypatch)
    assert trades == 0


def _always_signalling(
    base: type[IStrategy], decide_raises: bool, open_stake: bool = False
) -> type[IStrategy]:
    class AlwaysSignal(base):  # type: ignore[valid-type,misc]
        calls: dict[str, int]

        def __init__(self, config: dict[str, Any]) -> None:
            super().__init__(config)
            self.calls = {"entry": 0, "stake": 0}

        def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
            dataframe["enter_long"] = 1
            return dataframe

        def _decide_entry(self, **kwargs: Any) -> bool:
            self.calls["entry"] += 1
            if decide_raises:
                raise RuntimeError("decision crashed")
            return super()._decide_entry(**kwargs)  # type: ignore[no-any-return]

        def _decide_stake(self, **kwargs: Any) -> float:
            self.calls["stake"] += 1
            if open_stake:  # sizing says yes, so only confirm_trade_entry can stop it
                return float(kwargs["proposed_stake"])
            if decide_raises:
                raise RuntimeError("sizing crashed")
            return super()._decide_stake(**kwargs)  # type: ignore[no-any-return]

    return AlwaysSignal


@pytest.mark.parametrize("decide_raises", [False, True])
def test_always_signalling_subclass_still_no_trades(
    offline_backtest_config: dict[str, Any], decide_raises: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    cls = _always_signalling(_conductor(offline_backtest_config), decide_raises)
    trades, strat = _run(offline_backtest_config, cls, monkeypatch)
    assert trades == 0
    assert strat.calls["entry"] + strat.calls["stake"] > 0  # type: ignore[attr-defined]


@pytest.mark.parametrize("decide_raises", [False, True])
def test_entry_gate_alone_blocks_trades(
    offline_backtest_config: dict[str, Any], decide_raises: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stake is granted, so Freqtrade reaches confirm_trade_entry; its "no" (or its crash,
    via fail_closed) must still stop every entry."""
    cls = _always_signalling(_conductor(offline_backtest_config), decide_raises, open_stake=True)
    trades, strat = _run(offline_backtest_config, cls, monkeypatch)
    assert strat.calls["entry"] > 0  # type: ignore[attr-defined]
    assert trades == 0


class RawFailOpen(IStrategy):
    """No wrapper: confirm_trade_entry raises. Freqtrade treats that as 'yes'."""

    INTERFACE_VERSION = 3
    timeframe = "1h"
    minimal_roi = {"0": 0.01}
    stoploss = -0.05

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    def confirm_trade_entry(self, *args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("crash in confirm_trade_entry")


def test_freqtrade_fail_open_is_pinned(
    offline_backtest_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """If this fails after an upgrade, Freqtrade changed its fail-open semantics;
    re-read ADR-0001 before changing anything."""
    trades, _ = _run(offline_backtest_config, RawFailOpen, monkeypatch)
    assert trades > 0


def _grammar_trades(config: dict[str, Any], section: dict[str, Any]) -> list[tuple[Any, ...]]:
    cfg = copy.deepcopy(config)
    cfg.update(
        {
            "strategy": "ConductorStrategy",
            "trading_system_research": section,
            "timerange": None,
        }
    )
    bt = Backtesting(cfg)
    bt.start()
    trades = bt.results["strategy"]["ConductorStrategy"]["trades"]
    return [(t["pair"], t["open_date"], t["close_date"]) for t in trades]


def test_backtest_runs_grammar_spec(offline_backtest_config: dict[str, Any]) -> None:
    from trading_system.strategies.grammar.model import library

    from .conftest import PAIRS
    from .test_pipeline_contract import _uptrend

    cfg = copy.deepcopy(offline_backtest_config)
    for pair in PAIRS:
        _uptrend(pair).to_feather(Path(cfg["datadir"]) / f"{pair.replace('/', '_')}-1h.feather")
    cfg["fee"] = 0.001
    module = _grammar_trades(cfg, {"strategy": "trend-pullback", "params": {}})
    grammar = library()["trend-pullback"].model_dump(mode="json")
    spec = _grammar_trades(cfg, {"strategy": "trend-pullback", "grammar": grammar})
    assert module, "the baseline must trade on this data"
    assert spec == module


def test_non_confirmable_grammar_refused_at_load(offline_backtest_config: dict[str, Any]) -> None:
    from trading_system.strategies.grammar.model import library

    grammar = library()["trend-pullback"].model_dump(mode="json")
    grammar["market_state"]["conditions"] = [
        {"feature": "st_macro_window", "op": "<", "value": 1.0}
    ]
    cfg = copy.deepcopy(offline_backtest_config)
    cfg["trading_system_research"] = {"strategy": "trend-pullback", "grammar": grammar}
    with pytest.raises(ValueError, match="research-only"):
        StrategyResolver.load_strategy(cfg)
    cfg["trading_system_research"] = {"grammar": {"grammar": "1.0"}}
    with pytest.raises(ValueError):
        StrategyResolver.load_strategy(cfg)

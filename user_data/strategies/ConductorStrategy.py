"""ConductorStrategy — the single Freqtrade strategy of this project (ADR-0001).

A thin adapter: all decisions belong to the ``trading_system`` package.
  * populate_entry_trend never signals (strategies arrive in Phase 5),
  * custom_stake_amount returns the risk engine's approved notional for this pair and
    signal candle, else 0 (Freqtrade then skips the trade),
  * confirm_trade_entry re-checks the final amount × rate against that approval.
Proposals come from a ``ProposalSource``; until Phase 5 it proposes nothing, so the
answer to every entry is still "no". Every call into decision code is wrapped
fail-closed. The constructor refuses to run with an unsafe merged Freqtrade
configuration.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from freqtrade.strategy import IStrategy
from pandas import DataFrame

from trading_system.config.risk import load_risk_config
from trading_system.integrations.freqtrade.fail_closed import fail_closed
from trading_system.integrations.freqtrade.guard import load_allowlist, validate_freqtrade_config
from trading_system.integrations.freqtrade.risk_bridge import NoProposals, RiskBridge

# <root>/user_data/strategies/ConductorStrategy.py -> <root>/config
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


class ConductorStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = False
    minimal_roi: dict[str, float] = {}
    stoploss = -0.99  # placeholder; unreachable while no entries are possible
    process_only_new_candles = True
    startup_candle_count = 200
    use_exit_signal = True

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        validate_freqtrade_config(
            config,
            load_risk_config(CONFIG_DIR / "risk" / "provisional.yaml"),
            load_allowlist(CONFIG_DIR / "freqtrade" / "pairs.json"),
        )
        self.risk_bridge = RiskBridge(NoProposals(), self.timeframe)

    # --- signals (vectorised) -------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    # --- decision points (per entry attempt) ---------------------------------------
    def _decide_stake(self, **kw: Any) -> float:
        return self.risk_bridge.stake(
            kw["pair"], kw["current_time"], kw["proposed_stake"], kw["min_stake"], kw["max_stake"]
        )

    def _decide_entry(self, **kw: Any) -> bool:
        return self.risk_bridge.confirm(kw["pair"], kw["amount"], kw["rate"], kw["current_time"])

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs: Any,
    ) -> float:
        return fail_closed(0.0)(self._decide_stake)(
            pair=pair,
            current_time=current_time,
            current_rate=current_rate,
            proposed_stake=proposed_stake,
            min_stake=min_stake,
            max_stake=max_stake,
            entry_tag=entry_tag,
            side=side,
        )

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: str | None,
        side: str,
        **kwargs: Any,
    ) -> bool:
        return fail_closed(False)(self._decide_entry)(
            pair=pair,
            order_type=order_type,
            amount=amount,
            rate=rate,
            time_in_force=time_in_force,
            current_time=current_time,
            entry_tag=entry_tag,
            side=side,
        )

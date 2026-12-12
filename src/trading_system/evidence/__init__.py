"""Evidence gate: statistics, trial registry and calibration for strategy promotion."""

from trading_system.evidence.stats import Insufficient, TradeR, daily_r, expectancy_lower_bound

__all__ = ["Insufficient", "TradeR", "daily_r", "expectancy_lower_bound"]

# Backtesting and Validation

**Status:** Proposed standard. A backtest is evidence about the past, not a forecast.

## Engine

Freqtrade's backtester runs `ConductorStrategy` with all our callbacks, so the combined system (selection + ranking + risk) is tested, not individual strategies in isolation ([ADR-0001](ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md)). Settings: 1h timeframe, `--timeframe-detail 5m`, `max_open_trades 1`, wallet 100 USDT, exchange fees from market info.

Added by us:
- **Slippage:** entry/exit prices offset against us by a configured amount (provisional 0.05% per side, plus the assumed half-spread).
- **Exchange filters:** sizes rounded down to step size; below-minimum orders rejected by the risk engine, as in dry-run.
- **Missing data:** backtest refuses to start if the quality checker finds gaps in the range; gaps are reported, never filled silently.

## Data splits

- Research/in-sample: tuning allowed.
- Out-of-sample holdout: the most recent 6 months, **locked**. It is used once per strategy version; re-using it after a change makes it in-sample, and that is logged.
- Walk-forward: rolling 12-month train / 3-month test windows over the full history.

## Required robustness tests

Multiple pairs and periods (bull, bear, range years); per-regime results; parameter sensitivity (±20% around chosen values must not collapse results); fee ×2 and slippage ×3 stress; Monte Carlo trade-order reshuffle for drawdown distribution.

## Metrics

Net return, max drawdown, profit factor, expectancy (in R and USDT), Sharpe, Sortino, win/loss distribution, average duration, trade frequency, exposure, turnover, fees, slippage, consistency (share of positive months), rejected-proposal counts by reason, and **comparison with holding cash and buy-and-hold BTC**.

## Promotion gate (provisional, owner to approve)

A strategy version becomes `VALIDATED` only if, on walk-forward and holdout: profit factor > 1.2 after stressed costs, max drawdown < 5%, at least 50 trades, positive expectancy in at least two distinct periods, and no single trade contributes more than 25% of profit. Then at least **8 weeks of dry-run** with live expectancy within the backtest's confidence band before any further stage. Promotion is always a manual, logged owner decision.

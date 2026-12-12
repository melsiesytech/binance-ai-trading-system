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

## Implementation status (Phase 5, 2026-12-11)

- **Verified fact:** `python -m trading_system validate --strategy KEY --datadir … --end YYYYMMDD [--holdout]` runs research backtests on the real Freqtrade backtester: in-sample (everything before the six-month holdout), its trades split into 3-month windows, fee ×2 and slippage ×3 stress, ±20% on each parameter, and the holdout only with `--holdout`.
- **Verified fact:** the report (`reports/validation/<strategy>-<version>-<date>.md` and `.json`) contains every metric listed above, rejected proposals by check code, Monte Carlo drawdown percentiles (1,000 reshuffles), and the cash and buy-and-hold BTC comparison. It states that it is not evidence of future profit and shows each gate threshold as "provisional, owner to approve". It never changes a strategy's status.
- **Verified fact:** holdout use is logged per strategy and version (`holdout-log.jsonl`, config hash kept for audit); any second run of the same version, even after a config or code change, is labelled in-sample (Phase 6 review fix, matching "once per strategy version" above).
- **Verified fact:** `evidence.json` (per strategy and regime expectancy in R) is what ranking reads; its `basis` says in-sample or holdout.
- **Recommendation (Claude Code call):** the windows are calendar slices of one run, not train/test refits, because the baselines have no fitted state. A true walk-forward refit is needed once ML models arrive (Phase 6).
- **Recommendation (Claude Code call):** slippage is charged per side on each trade's stake after the run; Freqtrade fills at candle prices.
- **Open question:** the gate thresholds (D-31) and when to spend the holdout (D-32) are owner decisions.

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact:** reports now include `code_hash`, a stressed holdout run, holdout evidence per regime and fundamentals coverage.
- **Verified fact:** `strategy promote` is the only way to VALIDATED. It re-checks the in-sample gate and the first-use holdout (D-36) from the report's measured values against `config/intelligence/promotion.yaml`, requires an owner reason, and records the new status with a `strategy.promoted` event holding the report's sha256 and the holdout evidence. It refuses unless `approved_sha256` in that file equals the hash of its current thresholds (D-31), so any later change to a threshold withdraws the owner's approval. A changed strategy returns to DRAFT and loses that evidence.
- **Open question:** D-31 thresholds and D-32 holdout timing remain owner decisions.

## Implementation status (speed-up, 2026-12-12)

- **Verified fact:** `validate --jobs N` runs the base, stressed, sensitivity and holdout backtests of one strategy in up to N spawned worker processes. Each backtest writes its own research ledger, so they share no state; the report is the same for any N (contract test `test_parallel_backtests_give_the_same_report`).
- **Verified fact:** research ledgers are throwaway SQLite files written without a disk sync per write; a crash mid-run loses only that run's ledger, which the next run recreates.

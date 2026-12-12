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
- **Open question:** the gate thresholds (D-31) and when to spend the holdout (D-32) are owner decisions. (Superseded by Phase 8, see the last section.)

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact:** reports now include `code_hash`, a stressed holdout run, holdout evidence per regime and fundamentals coverage.
- **Verified fact:** `strategy promote` is the only way to VALIDATED. It re-checks the in-sample gate and the first-use holdout (D-36) from the report's measured values against `config/intelligence/promotion.yaml`, requires an owner reason, and records the new status with a `strategy.promoted` event holding the report's sha256 and the holdout evidence. It refuses unless `approved_sha256` in that file equals the hash of its current thresholds (D-31), so any later change to a threshold withdraws the owner's approval. A changed strategy returns to DRAFT and loses that evidence.
- **Open question:** D-31 thresholds and D-32 holdout timing remain owner decisions.

## Implementation status (speed-up, 2026-12-12)

- **Verified fact:** `validate --jobs N` runs the base, stressed, sensitivity and holdout backtests of one strategy in up to N spawned worker processes. Each backtest writes its own research ledger, so they share no state; the report is the same for any N (contract test `test_parallel_backtests_give_the_same_report`).
- **Verified fact:** research ledgers are throwaway SQLite files written without a disk sync per write; a crash mid-run loses only that run's ledger, which the next run recreates.

## Evidence gate v2 (Phase 8, 2026-12-12)
Replaces the point-estimate promotion gate above and D-31. Values are in `config/intelligence/gate.yaml` and are **provisional** (D-40); design in `docs/superpowers/specs/2026-12-12-autonomous-research-design.md`.

- **Verified fact, report schema 2.** `validate` writes `<strategy>-<version>-<date>.json` and `.md` with the raw per-trade R (`trades_r`: in-sample, stressed, holdout when run), a daily-R CSV (path and sha256), the perturbation set (single and pairwise ±20% of each parameter), `one_slot` (the stressed backtest's max drawdown, which is the one-slot system run: `max_open_trades` 1, 100 USDT, the real strategy and risk engine) and the `gate_v2` verdict. Trades without `risk_usdt` have no R; they are excluded and counted, and above 5% the verdict is INSUFFICIENT.
- **Verified fact, the checks.** Sample size (300 in-sample, 30 holdout trades). One-sided lower confidence bounds of expectancy in R, from a bootstrap of whole UTC calendar weeks (Monday start, all pairs together, seeded): in-sample 95% at 2× fees and 3× slippage; holdout 80%; one-slot 80%. Fewer than 2 calendar weeks gives INSUFFICIENT. Deflation: effective trials come from average-linkage clustering of the variants' daily R series (distance sqrt((1 - rho) / 2), cut 0.5); deflated Sharpe probability ≥ 0.95 (≥ 0.975 for families under 16 variants); PBO ≤ 0.2 by CSCV with 16 splits. Robustness: ≥ 60% of 3-month windows positive, every perturbation keeps the bound ≥ 0, no trade > 10% and no pair > 30% of net R. One-slot max drawdown ≤ 0.8 × risk `max_drawdown`.
- **Verified fact, trial registry.** Every backtest `validate` runs (base, stressed, each perturbation, holdout) is a research trial in the ledger; only the base in-sample run is selecting. A family is the entry-trigger type plus the sorted filter types; for the three hand-written strategies it is the strategy key. Runs from before Phase 8 count as one trial each (`evidence import-legacy`). `evidence trials` lists them.
- **Verified fact, holdout guard.** One access per spec hash and at most 10 granted per overlapping window (rolling quarterly, six months long). A refusal is recorded and stops `validate --holdout` before any backtest runs.
- **Verified fact, promotion.** `strategy promote` recomputes the whole gate from the raw R and the registry, never from the report's own verdict, and refuses schema-1 reports with a reason. `promotion.yaml` and `strategy thresholds-hash` are removed. Comparison with the VALIDATED set is not built (D-44): `validate` stops when any strategy is VALIDATED.
- **Calibration and signature.** `evidence calibrate` runs null tests (zero edge: single trial, best-of-50, clustered) and a power test (0.2 R edge, 400 trades) against the current `gate.yaml`; targets in D-41. It writes `calibration_sha256` only on a pass. `evidence sign` (owner only) writes `approved_sha256` only if the calibration matches the current thresholds and risk values. Any later edit voids both.
- **Open question (D-42, owner decision needed):** calibration with the provisional values fails power (23/100), so the gate is unsigned and no strategy can be promoted. A passing result is still not evidence of future profit.

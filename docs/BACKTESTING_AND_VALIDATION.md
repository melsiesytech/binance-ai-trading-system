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

## Promotion gate (SUPERSEDED by evidence gate v2, last section)

*Superseded in Phase 8: the paragraph below is the old point-estimate gate (D-31) and no longer applies. The one current gate is "Evidence gate v2" at the end of this document.* Old text: a strategy version becomes `VALIDATED` only if, on walk-forward and holdout: profit factor > 1.2 after stressed costs, max drawdown < 5%, at least 50 trades, positive expectancy in at least two distinct periods, and no single trade contributes more than 25% of profit. Then at least **8 weeks of dry-run** with live expectancy within the backtest's confidence band before any further stage. Promotion is always a manual, logged owner decision.

## Implementation status (Phase 5, 2026-12-11) — history; where it conflicts with the last section, the last section wins

- **Verified fact:** `python -m trading_system validate --strategy KEY --datadir … --end YYYYMMDD [--holdout]` runs research backtests on the real Freqtrade backtester: in-sample (everything before the six-month holdout), its trades split into 3-month windows, fee ×2 and slippage ×3 stress, ±20% on each parameter, and the holdout only with `--holdout`.
- **Verified fact:** the report (`reports/validation/<strategy>-<version>-<date>.md` and `.json`) contains every metric listed above, rejected proposals by check code, Monte Carlo drawdown percentiles (1,000 reshuffles), and the cash and buy-and-hold BTC comparison. It states that it is not evidence of future profit and shows each gate threshold as "provisional, owner to approve". It never changes a strategy's status.
- **Superseded (Phase 8):** holdout use used to be logged in `holdout-log.jsonl`. It is now a ledger table (`holdout_accesses`) under the holdout guard (last section); `evidence import-legacy` reads an old `holdout-log.jsonl`. No new lines are written to that file.
- **Verified fact:** `evidence.json` (per strategy and regime expectancy in R) is what ranking reads; its `basis` says in-sample or holdout.
- **Recommendation (Claude Code call):** the windows are calendar slices of one run, not train/test refits, because the baselines have no fitted state. A true walk-forward refit is needed once ML models arrive (Phase 6).
- **Recommendation (Claude Code call):** slippage is charged per side on each trade's stake after the run; Freqtrade fills at candle prices.
- **Superseded (Phase 8):** D-31 and D-32 are replaced by gate v2 (D-40) and the holdout guard; see the last section.

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact:** reports now include `code_hash`, a stressed holdout run, holdout evidence per regime and fundamentals coverage.
- **Verified fact:** `strategy promote` is the only way to VALIDATED; it requires an owner reason and records a `strategy.promoted` event holding the report's sha256 and the holdout evidence. A changed strategy returns to DRAFT and loses that evidence.
- **Superseded (Phase 8):** the check against `promotion.yaml` and its `approved_sha256` (D-31) is gone. `promote` now recomputes evidence gate v2 and needs the signed, calibrated `gate.yaml` (last section). `promotion.yaml` and `strategy thresholds-hash` no longer exist.

## Implementation status (speed-up, 2026-12-12)

- **Verified fact:** `validate --jobs N` runs the base, stressed and perturbation backtests of one strategy in up to N spawned worker processes, then (with `--holdout`) the two holdout backtests the same way. Each backtest writes its own research ledger, so they share no state; the report is the same for any N (contract test `test_parallel_backtests_give_the_same_report`).
- **Verified fact:** research ledgers are throwaway SQLite files written without a disk sync per write; a crash mid-run loses only that run's ledger, which the next run recreates.

## Evidence gate v2 (Phase 8, 2026-12-12)
Replaces the point-estimate promotion gate above and D-31. Values are in `config/intelligence/gate.yaml` and are **provisional** (D-40); design in `docs/superpowers/specs/2026-12-12-autonomous-research-design.md`.

- **Verified fact, report schema 2.** `validate` writes `<strategy>-<version>-<YYYYmmddTHHMMSS>.json` and `.md` with the raw per-trade R (`trades_r`: in-sample, stressed, holdout when run), a daily-R CSV (path and sha256), the perturbation set (single and pairwise ±20% of each parameter), `one_slot` (the stressed backtest's max drawdown, which is the one-slot system run: `max_open_trades` 1, 100 USDT, the real strategy and risk engine) the `gate_v2` verdict and `in_sample_checks` (which checks that do not need the holdout passed and which failed, so a run without `--holdout` that passes all of them is distinguishable from a bad one; also printed by `validate` as `in_sample_checks_passed` / `in_sample_failed`). Trades without `risk_usdt` have no R; they are excluded and counted, and above 5% the verdict is INSUFFICIENT.
- **Verified fact, the checks.** Sample size (300 in-sample, 30 holdout trades). One-sided lower confidence bounds of expectancy in R, from a bootstrap of whole UTC calendar weeks (Monday start, all pairs together, seeded): in-sample 95% at 2× fees and 3× slippage; holdout 80%; one-slot 80%. Fewer than 2 calendar weeks gives INSUFFICIENT. Deflation: effective trials come from average-linkage clustering of the variants' daily R series (distance sqrt((1 - rho) / 2), cut 0.5); deflated Sharpe probability ≥ 0.95 (≥ 0.975 for families under 16 variants); PBO ≤ 0.2 by CSCV with 16 splits. Robustness: ≥ 60% of 3-month windows positive, every perturbation keeps the bound ≥ 0, no trade > 10% and no pair > 30% of net R. One-slot max drawdown ≤ 0.8 × risk `max_drawdown`.
- **Verified fact, trial registry.** Every backtest `validate` runs (base, stressed, each perturbation, holdout) is a research trial in the ledger; only the base in-sample run is selecting. A family is the entry-trigger type plus the sorted filter types; for the three hand-written strategies it is the strategy key. Runs from before Phase 8 count as one trial each (`evidence import-legacy`). `evidence trials` lists them.
- **Verified fact, holdout guard.** One access per spec hash and at most 10 granted per overlapping window (rolling quarterly, six months long). If the guard would refuse, the refusal is recorded and stops `validate --holdout` before any backtest runs. Otherwise the in-sample backtests (base, stressed, perturbations) run first; only after all of them succeed is the access requested and recorded, and then the two holdout backtests run. A crash or error in the in-sample backtests spends no holdout look; no holdout data is read before the access is recorded.
- **Verified fact, promotion.** `strategy promote` recomputes the whole gate from the raw R and the registry, never from the report's own verdict, and refuses schema-1 reports with a reason. `promotion.yaml` and `strategy thresholds-hash` are removed. Comparison with the VALIDATED set (spec 6.4 item 7) is not built; it is deferred to Phase 11 (D-44, recommendation awaiting owner confirmation). While any strategy is VALIDATED: `promote` refuses, `validate --holdout` refuses before the holdout is requested (no look spent), and `validate` without `--holdout` runs and writes its report with `gate_v2` verdict INSUFFICIENT and a `reason` naming Phase 11 (the `one_slot_vs_baseline` check is shown as failed, not built).
- **Calibration and signature.** `evidence calibrate` runs null tests (zero edge: single trial, best-of-50, clustered) and a power test (0.2 R edge, 400 trades) against the current `gate.yaml`; targets in D-41. It writes `calibration_sha256` only on a pass. `evidence sign` (owner only) writes `approved_sha256` only if the calibration matches the current thresholds and risk values. Any later edit voids both.
- **Open question (D-42, owner decision needed):** calibration with the provisional values fails power (23/100), so the gate is unsigned and no strategy can be promoted. A passing result is still not evidence of future profit.
- **Verified fact, perturbations.** Each parameter alone at -20% and +20% (2 runs per parameter), plus every unordered pair of parameters with all four sign combinations (4 runs per pair). `perturbation` in `gate.yaml` sets the 20%; `validate` runs exactly this set and `promote` requires exactly this set. Each perturbation runs at the item-2 stress level (spec 6.4 item 5): the backtest at the stress fee (`stress_fee_multiplier`, 2×), the stress slippage (`stress_slippage_multiplier`, 3×) applied to its trades afterwards, and its lower bound is computed on those trades. The markdown "Parameter sensitivity" table shows the single-parameter runs at these same stressed costs.
- **Verified fact, backtests per validation.** 1 base + 1 stressed + 2p single + 4·C(p,2) pairwise perturbations + 2 holdout (with `--holdout`), for p parameters: trend-pullback (4 parameters) 36, range-reversion (5) 54, vol-breakout (6) 76 (34, 52 and 74 without `--holdout`). One backtest can take minutes, so a validation can take hours; `--jobs` and memory are in `OPERATIONS_RUNBOOK.md` section 3.
- **Verified fact, windows.** The positive-window check cuts the in-sample period into consecutive calendar windows of `robustness.window_months` months (3 in `gate.yaml`), the last one ending at the in-sample end; `validate` and `promote` use the same windows. The holdout window is `holdout.span_days` (182) long and rolls forward in whole `holdout.roll_days` (91) steps from an anchor day that is recorded once in the ledger (`holdout.anchored` event), so re-running cannot move it.
- **Verified fact, where things are written.** Reports (`<strategy>-<version>-YYYYmmddTHHMMSS.json` and `.md`) and the daily-R file (`<strategy>-<version>-<spec8>-<time>-daily-r.csv`, whose path and sha256 are in the report and in the trial row) go to the `--out` folder; the report is written even if the gate evaluation fails (`gate_v2` then has verdict `ERROR`). Trials are in the ledger table `research_trials`, holdout requests (granted and refused) in `holdout_accesses`. Calibration reports go to the `--out` folder of `evidence calibrate`.
- **Verified fact, verdicts.** PASS, FAIL, INSUFFICIENT (too few trades or weeks, or more than 5% of trades without R; in `validate` also while a strategy is VALIDATED and the system comparison is not built, with a `reason`) or ERROR (evaluation raised; `validate` still writes the report, then stops with an error).
- **Verified fact, calibration key.** `calibration_sha256` is a sha256 over the thresholds hash, the gate code version, `max_drawdown` and `risk_per_trade` from `config/risk/provisional.yaml` (canonical decimals). The thresholds hash (which `approved_sha256` signs) covers every value in `gate.yaml` except the two hash lines, plus `GATE_CODE_VERSION` in `src/trading_system/evidence/gate.py` (now `8.0`). So a change to any threshold or to either risk value voids the calibration and, through it, the signature; a bump of the code version voids both directly. **Rule (recommendation):** bump `GATE_CODE_VERSION` in the same change whenever `evaluate_gate`, the calibration scenarios or the clustered-null constants change, then recalibrate and have the owner re-sign. The gate only reads the risk values; it never changes them.
- **Owner workflow, in order (recommendation; commands in `OPERATIONS_RUNBOOK.md` sections 3 and 7).** `evidence import-legacy`, then `validate` per strategy, then `evidence calibrate`, copy `calibration_sha256` to the host `gate.yaml` and rebuild (D-45), `evidence sign`, copy `approved_sha256` to the host and rebuild, then `validate --holdout` (one look per spec), then `strategy promote`.

## Broken research runs are refused (2026-12-21)

- **Verified fact:** a research backtest in which any fail-closed wrapper caught an error, or the ledger and Freqtrade disagreed on any risk decision, raises `ResearchRunBroken`; no report is written from it. In dry-run the same conditions only block new entries.

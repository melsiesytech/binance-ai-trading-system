# Freqtrade Integration Assessment

**Date:** 2026-12-11 · **Assessed release:** Freqtrade **2026.11** (PyPI, published 2026-11-30) · **Decision:** [ADR-0001](ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md)

Labels used: **[Verified]** checked in source code or official docs on the date above; **[Recommendation]** engineering judgement; **[Assumption]** not yet checked.

## 1. Release and compatibility

| Item | Finding |
|---|---|
| Release cadence | Monthly CalVer (2026.6 … 2026.11, one per month). **[Verified: PyPI]** |
| Python | `requires_python >= 3.12`. **[Verified: PyPI metadata]** Recommendation: Python 3.12 or 3.13, matching the official Docker image. |
| Key bundled deps | ccxt ≥ 4.5.76, SQLAlchemy ≥ 2.0.6, pandas ≥ 3.0 < 4, numpy > 2 < 3, FastAPI, pydantic ≥ 2.2, TA-Lib < 0.9 (needs C library). **[Verified: wheel METADATA]** |
| Extras | `freqai`: lightgbm, xgboost, scikit-learn, datasieve, tensorboard. `freqai-rl`: gymnasium, stable-baselines3. `hyperopt`: optuna, scikit-learn. CatBoost is **not** in the extras. **[Verified]** |
| Install method | Official Docker image `freqtradeorg/freqtrade:2026.11` (+ `_freqai` tags) avoids building TA-Lib. **[Recommendation]** Pin the exact tag; upgrade deliberately, at most monthly, behind the adapter contract tests. |

Because Freqtrade already ships FastAPI, pydantic and SQLAlchemy, our package should use **the same libraries at compatible versions** instead of adding alternatives.

## 2. What Freqtrade gives us (reuse)

Exchange connectivity via ccxt (Binance Spot), OHLCV download and caching, dry-run wallet and simulated orders, trade persistence (its own SQLite/PostgreSQL DB), backtesting, hyperopt, pairlists (`StaticPairList` for an allowlist, filters), Protections (cooldown, stoploss guard, max drawdown), REST API + FreqUI, Telegram, FreqAI.

## 3. Hard constraints that shape the architecture

1. **One strategy class per bot**, one wallet, one base timeframe. **[Verified: docs and backtesting source]**
2. **At most one open trade per pair per bot**; `max_open_trades` caps concurrency. **[Verified]**
3. **No shared-wallet multi-strategy backtest.** `--strategy-list` runs strategies separately for comparison. **[Verified: backtesting docs]**
4. **Callbacks run in backtesting.** `bot_loop_start` (once per candle), `custom_stake_amount` and `confirm_trade_entry` are called in `optimize/backtesting.py` (lines ~1103, ~1196, ~1673 in 2026.11). **[Verified: source]**
5. **Point-in-time cross-pair data.** In backtesting, `DataProvider.get_analyzed_dataframe()` returns at most the last 1,000 candles up to the candle being evaluated (`_set_dataframe_max_index`). **[Verified: source]**
6. **Fail-open wrappers.** `strategy_safe_wrapper` returns `default_retval` on exceptions: `True` for `confirm_trade_entry`, the proposed stake for `custom_stake_amount`. **[Verified: source]** → The adapter must catch everything itself and fail closed.
7. **Silent stake bump.** `Wallets` raises a stake to the exchange minimum if `stake × 1.3 ≥ min_stake`. **[Verified: `wallets.py`]** → `confirm_trade_entry` re-checks the final notional.
8. **Signal vectorisation.** `populate_*` methods compute the whole dataframe at once in backtesting. Anything that depends on other pairs or on portfolio state at a moment in time must therefore be decided in the per-candle callbacks (`bot_loop_start`, `confirm_trade_entry`, `custom_stake_amount`), not in `populate_entry_trend`. **[Verified: architecture of backtesting.py]**
9. **Backtest fills** happen at the requested price with no slippage if within the candle range; fees are applied on entry and exit. **[Verified: backtesting docs]** → slippage must be modelled by us (custom entry price offset and stress tests).
10. **FreqAI** trains a model per pair inside one strategy and retrains on a schedule. It cannot be used with dynamic pairlists that change the pair count. **[Verified: FreqAI docs]**
11. **Force-entry** through REST/Telegram is disabled unless `force_entry_enable` is true. **[Verified: `rpc/rpc.py`]**

## 4. How dynamic strategy selection works under option A

```
per pair, vectorised (populate_indicators)
  features → regime (+confidence, abstain) → each registered strategy's signal
  → eligible strategies for this regime → per-pair candidate + opportunity score

per candle, point-in-time (bot_loop_start)
  read every pair's latest row via DataProvider → rank opportunities → remember top-N

per entry attempt (custom_stake_amount → confirm_trade_entry)
  is this pair/strategy the top-ranked, unduplicated proposal?
  portfolio sizing → deterministic risk engine → APPROVED / REJECTED / DEFERRED / REQUIRES_REVIEW
  persist proposal + decision to our ledger → return True only on APPROVED

open trade
  exits and stop-loss come from the strategy recorded in trade.enter_tag
```

Conflicts are prevented structurally: one wallet, one trade per pair, `max_open_trades = 1`, plus an idempotency key (`pair + strategy_id + candle_time`) checked by the risk engine.

## 5. FreqAI assessment against the three intelligence priorities

| Priority | FreqAI fit | Plan |
|---|---|---|
| A. Regime and strategy intelligence | Partial. It can train a per-pair classifier, but has no notion of a strategy registry, abstention or out-of-sample promotion gates. | Phase 6 starts with a rule-based regime classifier in our package. FreqAI may later host an ML regime model; its output becomes one input, still gated by confidence and abstention. |
| B. Opportunity ranking | Partial. Per-pair predictions only; no cross-pair ranking. | Ranking lives in our package. A FreqAI probability can become a ranking feature after validation. |
| C. Portfolio and capital | None. | Entirely ours. |

Model choice (LightGBM vs XGBoost vs others) is deferred until a leakage-free dataset and walk-forward evaluation exist (backlog item in Phase 6). Popularity is not a selection criterion.

## 6. FreqUI

FreqUI is enough for Phase 2–5 operations: open trades, profit, logs, start/stop. It cannot show regimes, rankings or risk decisions. **[Recommendation]** Do not build a separate dashboard yet. Expose our ledger through a small read-only API later (Phase 7) and decide on a UI then.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Callback API changes on upgrade | Exact pin; adapter contract tests; read the changelog before each upgrade. |
| Fail-open hooks | Own try/except, fail-closed tests with injected exceptions. |
| Slow intelligence code stalls the bot loop | Time budget per call; regime and features computed vectorised, not per tick. |
| Backtest optimism (no slippage, perfect fills) | Slippage offset, fee ×2 stress, `--timeframe-detail 5m` for stop realism. |
| Binance API reachability | This development sandbox cannot reach `api.binance.com` (proxy blocks it). Phase 2 connectivity checks must run on the owner's machine or the deployment host. |

# AI and Intelligence Specification

**Status:** Proposed. Owner goal (2026-12-11): slow, steady, capital-preserving growth. The intelligence layer should therefore be biased towards **abstaining**: no trade is the default outcome.

## Separation of responsibilities

| Layer | Does | Never does |
|---|---|---|
| Quant / ML models | Features, regime classification, probability and volatility estimates, opportunity scores | Size positions, approve trades |
| Strategy intelligence | Eligibility, ranking, selection, NO_TRADE | Change risk limits, trade unvalidated strategies |
| Portfolio intelligence | Sizing proposals, exposure and cost assessment | Override risk decisions |
| Risk engine (not AI) | Final approve/reject | Learn, adapt or call models |
| LLM | Reports, explanations, diagnostics, research help, engineering | Generate real-time signals, touch config, call trading code paths |

## Regime classification

Phase 6 v1 is **rule-based and explainable**, on 1h candles with 4h/1d context:

- Trend: ADX(14) and the slope of EMA(50) vs EMA(200) on 4h → `TREND_UP`, `TREND_DOWN`, `RANGE`.
- Volatility (separate axis, built in Phase 12, D-87): ATR(14)/close percentile over 720 1h candles → `HIGH_VOLATILITY`, `LOW_VOLATILITY`, or `UNCERTAIN` while the rank is unknown. See the Phase 12 section.
- Breakout: close outside the 20-period Donchian channel with volume above its 20-period median.
- Stress: BTC 1h return beyond 3 standard deviations, or spread/volume anomalies → `STRESS` (blocks entries).
- Illiquid: quote volume or spread outside thresholds → `ILLIQUID` (blocks entries).

Output: `RegimeClassification{label, confidence 0–1, evidence{feature: value}, ruleset_version, valid_until, status: OK|ABSTAIN|INVALID}`. Confidence is the distance of the evidence from rule thresholds, normalised. Below a configured threshold (provisional 0.6) → `ABSTAIN` → no entries for that pair.

Evaluation: label stability (flip rate), out-of-sample forward return and volatility conditioned on label, and whether strategy performance actually differs by label. A regime model that doesn't change which strategy performs better has no value.

ML options (HMM, clustering, gradient boosting) come later and only if they beat the rule baseline on walk-forward data.

## Regime cells and models (Phase 12)

**Volatility axis (verified fact, code and tests; recommendation D-87).** `classify` (rule set `regime-rules` 1.1.0) adds `vol_rank`, the percentile of `atr_pct` over 720 1h candles, and `vol_label`: `HIGH_VOLATILITY` above 0.5, otherwise `LOW_VOLATILITY`, and `UNCERTAIN` while the rank is unknown (the first label is on the 733rd candle). It is recorded on `RegimeClassification.volatility` (migration 0009). The trend label and confidence are computed as before. It is not an entry filter: the grammar and the registry refuse volatility labels in `regimes`. The values are provisional (D-28). **Known limitation (verified fact):** a pair with fewer than 732 stored candles before a screener range (a new listing, or no earlier data) has `UNCERTAIN` volatility until it has enough.

**Regime cells (verified fact; recommendation D-88).** A cell is trend label × volatility label. Each cell with at least 30 trades on both sides is tested against the rest of the strategy's trades (two-sided weekly-block bootstrap of the difference in mean R), Holm-corrected at α = 0.05. A significant cell keeps its own lower bound; all others share the bound of one pooled group. Input: the `validate` report's in-sample trades at stressed costs. Promotion stores the cells in the `strategy.promoted` event; a report without usable cells is refused.

**Ranking in dry-run (verified fact).** The evidence is only the cells of the promotion of the exact version, config and code now `PAPER` (or legacy `VALIDATED`); holdout evidence no longer drives ranking (it is still required for promotion). With `UNCERTAIN` volatility or no exact cell, the edge is the lowest bound among that trend label's cells; with no cell or no bound it is 0, so there is no trade. A promotion recorded before Phase 12 has no cells and gives no evidence. The cost is not subtracted again, because the bound is already at stressed costs (owner decision 2026-12-22, D-90); equal scores go to the candidate with the lower cost in R. The strategy library shows the cells of the newest promotion of any row with the current spec hash, so it can show cells that ranking does not use (verified fact).

**Owner decision (2026-12-22, D-89: accepted as built).** Spec 6.6 merges regimes that do not differ. This is applied to ranking evidence only; a strategy's entry `regimes` are never changed automatically.

**ML track (verified fact, code and tests; recommendations D-91, D-92).** The one use is a trade filter (meta-labelling: predict R at stressed costs, keep when the prediction is above 0). Inputs: `atr_pct`, `vol_rank`, `rsi14`, `ret_z`, `ref_ret_z`, `h4_adx14`, `h4_ema50_slope`, `h4_ema_sep`, `rel_volume`, `regime_confidence`.

- Ladder: rules → ridge (α 10) → LightGBM (fixed hyperparameters, `config/research/models.yaml`, no search). Sequence models, a regime model and volatility forecasts for stops are not built.
- Training runs only in the research image (`research models train`, or the daily job at 08:00 UTC), on in-sample data: 5 equal time blocks, 4 expanding folds, training trades purged by exit time with a 168 h embargo. One ladder per strategy spec per in-sample window, and the range must end at the current in-sample end.
- Artefacts are canonical JSON on the `models` volume, hashed and recorded (`ModelVersion`, `ModelArtefact`, and `ModelAdoption` with the raw per-fold trades).
- Lifecycle (`RESEARCH → CANDIDATE → VALIDATED → ACTIVE → RETIRED`, D-94): governance recomputes the adoption test from the raw folds. A rung is adopted when the 80% weekly-block lower bound of its kept trades beats the lower rung's in at least 3 of 4 folds (at least 30 kept trades in a fold) and, over all folds together, its kept trades beat the compared ones at 99% confidence (owner decision 2026-12-22, D-92). Forward steps need open promotion (signed rules and gate); retirement does not.

**The filter in trading (verified fact, code and tests; D-95).** Dry-run only; research backtests and parity never load a model. It runs on the winning candidate only and can only remove it: a veto gives `NO_TRADE` (no runner-up), a tie stays `NO_TRADE`, and stop, size and score are unchanged. No `ACTIVE` model: the rules decide. An `ACTIVE` model that cannot be applied (unreadable or altered artefact, hash mismatch, error, missing input) or a failed event write: no entry. One `model.filter` event is recorded per strategy, pair and candle within a process; a restart within a candle may write another, and a candidate dropped after a recorded keep in the same candle writes no second event. The risk engine still decides every entry.

**Measured (verified fact, synthetic data).** The adoption test adopts a model without skill in 1, 1 and 4 of 100 runs (target at most 5) and a planted edge in 93, 95 and 87 (target at least 80) at seeds 0, 1000 and 2000 (D-92).

## Opportunity ranking

`score = expected_edge × regime_confidence × liquidity_factor − cost_penalty`, where `expected_edge` is, since Phase 12 and outside research, the gate's in-sample lower-bound expectancy (stressed costs) of the candidate's regime cell, with no shrinkage, and `cost_penalty` is 0 there because the bound already carries stressed costs (owner decision 2026-12-22, D-90); research mode keeps the shrunk point estimate and the cost penalty (verified fact, code). Ties and scores below a minimum → NO_TRADE. With `max_open_trades = 1`, only the top candidate per candle may become a proposal.

## Technical and fundamental analysis (owner decision 2026-12-11: both must be included)

**Technical analysis** is the core of features, regime and strategy signals (price, volume, trend, momentum, volatility).

**Fundamental and context analysis** is a separate module, `trading_system.intelligence.fundamentals`, producing a `FundamentalAssessment{pair, flags[], context_score, sources[], as_of, valid_until, version}`. Inputs (to be confirmed for availability and cost in Phase 6):

| Category | Examples | Typical source |
|---|---|---|
| Exchange events | Delisting or monitoring-tag notices, new listings, deposit/withdrawal suspensions | Binance announcements |
| Token supply | Large scheduled token unlocks, inflation, circulating vs total supply | Token unlock calendars, CoinGecko |
| Security / project | Hacks, exploits, chain halts, major governance changes | News feeds (LLM-summarised, human-auditable) |
| Macro calendar | US CPI, FOMC, NFP release windows | Economic calendar |
| Market-wide context | BTC dominance, total market cap trend, stablecoin supply, Fear & Greed index | CoinGecko, alternative.me |
| On-chain (later) | Exchange net flows, active addresses | Paid providers; only if justified |

Rules:

1. **Veto first.** Initially fundamentals can only **block or reduce** trading (for example no entries in a coin with a delisting notice or large unlock within 7 days, no entries in the hours around CPI/FOMC). They never create a trade by themselves. A block-only signal can't increase risk, so it is safe to use before it has been backtested.
2. **Score later.** A `context_score` may feed opportunity ranking or regime only after point-in-time historical data exists and walk-forward tests show it improves results. Fundamentals are slow-moving and their history is often revised, so look-ahead bias is a specific risk: every value must be stored with the time it was **known**, not the time it refers to.
3. **LLM role.** An LLM may read news and propose flags with cited sources. Its flags can only block; they are logged with the source text, and they can never approve or size a trade.
4. **Fail closed.** If a required fundamental source is unavailable, the affected checks report `UNKNOWN`; the risk engine treats `UNKNOWN` on a blocking category as a reject (configurable per category).

## FreqAI

Reuse later as a host for per-pair ML models (training, retraining, outlier handling). Its predictions are inputs to our ranking, never direct entry signals. Automatic retraining must not promote a model: promotion is a manual, gated step ([Backtesting and validation](BACKTESTING_AND_VALIDATION.md)).

## Model governance

Every model/ruleset has a `ModelVersion` (code hash, training window, features, metrics). States: `RESEARCH → CANDIDATE → VALIDATED → ACTIVE → RETIRED`. Forward steps (adopt, verify, activate) need the owner-signed rules and gate (spec 6.6, owner-approved design; D-94). Automatic retirement also runs while the rules are unsigned (risk-reducing only, owner decision D-85) and can never promote. The owner may retire a model by command (`governance model-retire`), signed or unsigned. Built in Phase 12; see above. **Not built:** feature-distribution drift checks.

## Implementation status (Phase 5, 2026-12-11)

- **Verified fact:** features (`trading_system.features`, set 1.0.0) use only closed candles; 4h context is resampled from 1h and becomes visible only after the 4h candle closes. Property tests check that no value at candle t changes when later candles are added.
- **Verified fact:** the regime rule set 1.0.0 outputs a label, confidence and its supporting values; missing inputs or confidence below the minimum give `UNCERTAIN` (abstain). Precedence: STRESS > LOW_LIQUIDITY > BREAKOUT > TREND_UP/DOWN > RANGE. Thresholds are provisional (D-28).
- **Verified fact:** ranking implements `score = expected_edge × regime_confidence × liquidity_factor − cost_penalty` with the details of D-30. Outside research, no evidence means no trade, and a tie for first place (outside research: equal score and equal cost) means no trade. In research without evidence the score is `regime_confidence × liquidity_factor` (recorded with the opportunity) so research runs have an order.
- **Verified fact:** with one open trade allowed, only the top candidate across all pairs at a candle becomes a proposal.
- **Assumption:** rule-based regimes are a baseline; ML regime models wait for Phase 6 and a walk-forward pipeline (see BACKTESTING_AND_VALIDATION.md).

## Implementation status (Phase 6, 2026-12-11)

- **Owner decision (2026-12-11):** fundamentals come from free sources plus curated files.
- **Verified fact:** `trading_system.intelligence.fundamentals` assesses macro, token-unlock and exchange-event categories per pair and decision time. Flags are CLEAR, BLOCK or UNKNOWN and reach only the `FUNDAMENTAL_BLOCK` risk check. Observations are used only when `known_at` ≤ decision time (property-tested). Dry-run: a missing, stale or unreadable source → UNKNOWN → no entry. Backtests: no staleness; categories without coverage are listed in the validation report. Every assessment is stored (`fundamental_assessments`).
- **Recommendation (Claude Code calls):** thresholds D-33; announcements source D-34 (assumption); macro calendar coverage D-37.
- **Verified fact:** `intelligence.evaluation` reports label stability (flip rate), forward return and volatility per label, a rank-based separation score, strategy expectancy by regime and ranking calibration (Spearman, quintiles). The walk-forward harness refits a model per fold on earlier data only; the rule baseline is the only model. Reports change nothing.
- **Not done (by design):** no ML model, no `context_score`, no LLM news flags. They need point-in-time history and must beat the rules walk-forward first.

## Market-state model (Phase 10)

- **Verified fact:** the market state is described by the rule-based regime (above) and the state feature library, `trading_system.features.state` (set 1.0.0): structure, trend, momentum, volume, volatility, liquidity and context features on 1h, 4h and 1d, each listed with its definition, scope and warm-up in [Market-state features](MARKET_STATE_FEATURES.md) (generated from the code). Higher timeframes use complete buckets only and become visible after they close.
- **Verified fact:** the features are inputs to grammar conditions in the screener and, in research backtests only, in `ConductorStrategy`. Phase 10 adds no model, no score and no change to how dry-run decides.
- **Recommendation (D-56):** all feature parameters are provisional. **Open question (D-57):** research-only features cannot be confirmed in Freqtrade.
- **Owner decision:** an LLM writes no executable code in the trading process. The weekly research session proposes hypotheses as data (`research/WEEKLY_RESEARCH_SESSION.md`); a screened result is a trial, not evidence of profit.

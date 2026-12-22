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
- Volatility: ATR(14)/close percentile over a rolling 90-day window → `HIGH_VOL`, `LOW_VOL`, `NORMAL`.
- Breakout: close outside the 20-period Donchian channel with volume above its 20-period median.
- Stress: BTC 1h return beyond 3 standard deviations, or spread/volume anomalies → `STRESS` (blocks entries).
- Illiquid: quote volume or spread outside thresholds → `ILLIQUID` (blocks entries).

Output: `RegimeClassification{label, confidence 0–1, evidence{feature: value}, ruleset_version, valid_until, status: OK|ABSTAIN|INVALID}`. Confidence is the distance of the evidence from rule thresholds, normalised. Below a configured threshold (provisional 0.6) → `ABSTAIN` → no entries for that pair.

Evaluation: label stability (flip rate), out-of-sample forward return and volatility conditioned on label, and whether strategy performance actually differs by label. A regime model that doesn't change which strategy performs better has no value.

ML options (HMM, clustering, gradient boosting) come later and only if they beat the rule baseline on walk-forward data.

## Opportunity ranking

`score = expected_edge × regime_confidence × liquidity_factor − cost_penalty`, where `expected_edge` is the strategy's out-of-sample expectancy in this regime, shrunk towards zero when the sample is small. Ties and scores below a minimum → NO_TRADE. With `max_open_trades = 1`, only the top candidate per candle may become a proposal.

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

Every model/ruleset has a `ModelVersion` (code hash, training window, features, metrics). States: `RESEARCH → CANDIDATE → VALIDATED → ACTIVE → RETIRED`. Only an owner-approved promotion moves CANDIDATE to VALIDATED. Drift checks (feature distributions, live vs backtest expectancy) can demote to RETIRED automatically; they can never promote.

## Implementation status (Phase 5, 2026-12-11)

- **Verified fact:** features (`trading_system.features`, set 1.0.0) use only closed candles; 4h context is resampled from 1h and becomes visible only after the 4h candle closes. Property tests check that no value at candle t changes when later candles are added.
- **Verified fact:** the regime rule set 1.0.0 outputs a label, confidence and its supporting values; missing inputs or confidence below the minimum give `UNCERTAIN` (abstain). Precedence: STRESS > LOW_LIQUIDITY > BREAKOUT > TREND_UP/DOWN > RANGE. Thresholds are provisional (D-28).
- **Verified fact:** ranking implements `score = expected_edge × regime_confidence × liquidity_factor − cost_penalty` with the details of D-30. Outside research, no evidence means no trade, and a tie for first place means no trade. In research without evidence the score is `regime_confidence × liquidity_factor` (recorded with the opportunity) so research runs have an order.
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

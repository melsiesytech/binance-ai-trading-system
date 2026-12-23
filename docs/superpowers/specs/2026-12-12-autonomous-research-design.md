# Autonomous strategy research system: design

Date: 2026-12-12. Status: direction approved by the owner 2026-12-12 with seven clarifications (section 4a), which this version includes. Thresholds remain provisional (section 6.4). Repo target path: `docs/superpowers/specs/2026-12-12-autonomous-research-design.md`.

Companion document: the audit, evidence and full acceptance tables are in *Autonomous trading vision: architecture assessment* (https://claude.ai/artifact/MbQg3tED8MjbDUSwPHe6bK). This document is the builder's spec: what to build, in what order, and which calls are already made.

## 1. Intent

The owner wants a system that discovers which spot trading strategies work, under which market conditions, and notices when they stop working, instead of a bot running three fixed strategies. Success is long-term, risk-adjusted profitability measured in R (multiples of the risk taken per trade), with capital preservation first. The project stays in research, backtesting and dry-run; nothing here authorises live trading.

The binding constraint is statistical, not technical: one open trade on 1h candles produces a few dozen trades per strategy per six months, too few to tell a modest edge from luck. Every part of this design serves one rule: **a strategy reaches the trading loop only on evidence that survives counting how many ideas were tried.**

## 2. Goals, non-goals, anti-goals

Goals
- Research loop: hypothesis with sources → rule-block strategy → fast screen → Freqtrade confirmation → statistical gate → dry-run → ongoing drift review → suspend or retire.
- Autonomous governance: promotion, suspension and retirement happen without per-strategy owner sign-off, under one owner-signed rule set.
- Strategy library: every version, every trial, its results by regime, and its current state, queryable.
- Regime layer that is used for selection only where it is shown to change which strategy works.
- Rule-based trading universe of about 30 Binance Spot USDT pairs.

Non-goals (this design)
- Live trading, API keys with trading permission, exchange-side order handling for live (Phase 13, separate authorisation).
- Tick-level, order-book-signal or market-making strategies.
- Paid data or paid LLM API usage.
- Replacing Freqtrade.

Anti-goals (failure even if it "works")
- A system that promotes strategies because they look good in backtests that were tried many times on the same data.
- Any LLM or ML output that can create, size or approve a trade, or change config, limits or rules.
- LLM-written code executing in the trading process.
- Automation whose decisions can't be reconstructed from the ledger.
- Running costs that exceed what the wallet can plausibly earn.

## 3. Constraints (owner, non-negotiable)

Binance Spot only; one wallet; one open trade at a time; no futures, margin, leverage, borrowing, withdrawals or transfers; dry-run only; the deterministic risk engine is the final authority and nothing bypasses it; existing risk limits unchanged unless the owner changes them. Commits and merges still need owner approval (CLAUDE.md); only the *strategy status* rule changes (section 6).

## 4. Owner decisions (2026-12-12, brainstorming thread)

| Topic | Decision |
|---|---|
| Promotion | Fully autonomous and evidence-driven. Owner signs a hashed rule set once; the system promotes, suspends and retires under it. Rule change → signature void until re-signed. Kill switch and forced demotion kept. |
| Source of ideas | LLM researches and writes hypotheses in a vetted rule-block grammar. New blocks need code review. No LLM code runs in the trading process. |
| AI budget | No extra spend. Research runs as scheduled Claude Code sessions on the existing subscription. Capped API budget reconsidered only after a paper edge is shown. |
| Universe | Rule-based list of up to 30 USDT pairs: top by 30-day quote volume, listed ≥ 1 year, spread limit, no delisting or monitoring tag, refreshed weekly. |
| Build approach | A: Freqtrade executes and confirms; our own fast research engine discovers. |
| Sequencing and holdout | Phase 8 starts before any new strategy work. D-31 point thresholds are replaced by the Phase 8 gate (not signed as they stand). The holdout stays unspent until that gate exists; runs already made count as one trial each. |
| Status rule | CLAUDE.md "status changes only with owner approval" becomes "only under the owner-signed rule set". |
| Everything else | "Follow the recommendation all the way": the calls in section 7 are Claude's, made on that instruction. |

## 4a. Owner clarifications on approval (2026-12-12)

1. Governance rules and thresholds are tested and fully documented **before** the owner signs them (6.5, rulebook).
2. The research engine models market state (structure, trend, momentum, volume, volatility, liquidity, multi-timeframe, context), not just indicator combinations (6.2a).
3. Promotion also requires a satisfactory **one-slot portfolio simulation**: 100 USDT wallet, current position limits, fees, slippage, drawdown (6.4 item 7).
4. All statistical thresholds are provisional until the Phase 8 null tests, planted-edge power tests and validation show the gate works (6.4).
5. Universe of about 30 pairs, subject to liquidity, data-quality and realistic execution-cost checks (6.1).
6. LLMs stay out of trade authorisation, sizing and risk enforcement; the quantitative and ML side must be able to develop increasingly sophisticated market models (6.6).
7. Phase 13 stays separate and needs explicit owner authorisation; nothing here authorises real-money trading.

Standing instruction: no change to existing risk limits, no live trading, no unapproved change to the current execution system.

## 5. Approaches considered

| | A. Freqtrade executes + own research engine (chosen) | B. Everything in Freqtrade (backtester, Hyperopt, FreqAI) | C. Replace Freqtrade (NautilusTrader or own engine) |
|---|---|---|---|
| Screening speed | Thousands of variants/hour | Hours per variant with our per-candle pipeline | Fast, after a rebuild |
| Overfitting control | Every trial registered | Hyperopt searches without counting trials | Possible |
| Execution path | Unchanged, tested 7 phases | Unchanged | Rebuilt: execution, dry-run, recovery, guards |
| Cost | Parity between two backtesters | Low build, unusable for discovery | Months |

A was chosen because Freqtrade is the right executor for Spot, one wallet and one trade, and what is missing is a research engine beside it. Revisit C only if a validated strategy's edge depends on sub-candle or order-book fills.

## 6. Architecture

```
            RESEARCH (no keys, no order code)                 GOVERNANCE                    TRADING LOOP (unchanged path)
 sources ─► hypothesis log ─► block spec ─► screener ─┐
 (weekly Claude Code session,   (JSON,       (vector,  │
  data-only inbox)              schema)      trial reg)│
                                                      ▼
                                   Freqtrade confirm backtest ─► evidence gate ─► state machine ─► registry ─► ConductorStrategy
                                   (parity check)                (signed rules)    (auto promote/   (PAPER only)   regime → select → rank
                                                                                    suspend/retire)                 → RISK ENGINE → Freqtrade
                                                                       ▲                                              │
                                                                       └──────── drift review (dry-run trades) ◄──────┘
```

### 6.1 Data layer
- **Research store:** Parquet files per pair and timeframe, queried with DuckDB. Full Binance archive history (data.binance.vision) for 1h klines on the research universe; 1m klines for the parity and fill-realism checks. Every row has `open_time`, `close_time` and `known_at` (= close_time for candles; publication time for events).
- **Universe eligibility (owner clarification 5):** a pair enters the list only if (a) 30-day median daily quote volume ≥ 20M USDT, (b) listed ≥ 365 days, (c) estimated round-trip cost (2 × 0.1% fee + estimated spread + modelled slippage) ≤ 10% of the median 1R stop distance of the library's strategies on that pair, and (d) data quality: ≤ 0.1% missing 1h candles over the last year and no gap longer than 6 h. Then top 30 by volume. Values provisional; reported each week with the pairs dropped and why.
- **Universe history:** the weekly universe list is itself stored point-in-time, so backtests use the universe as it would have been chosen then, including pairs later delisted (avoids survivorship bias from today's top 30). For past dates, volume and listing age come from klines and the spread filter uses a high-low spread estimate (Corwin–Schultz); monitoring-tag history is not available before capture starts and is a stated limitation of past universes.
- **Live capture (start in Phase 9):** WebSocket `bookTicker` and 20-level depth snapshots once a minute for universe pairs, to Parquet. Used for spread, slippage and fill-rate calibration first; as signal input only as a later hypothesis.
- **Ledger:** PostgreSQL ledger stays the system of record for decisions, trials, gate verdicts and state transitions.

### 6.2a Market-state model (owner clarification 2)
The grammar is built on a **market-state feature library**, so hypotheses are statements about market conditions, not indicator recipes. All features are causal, computed on closed candles, multi-timeframe (1h, 4h, 1d), and stored with `known_at`.

| Dimension | Features (first set) |
|---|---|
| Structure | Swing highs/lows (fractal, confirmed only after k candles), higher-high/higher-low sequence state, distance to nearest support/resistance zone (pivot clusters and volume-profile nodes) in ATR, range position |
| Trend | Multi-horizon slope and R² of log price (24h, 7d, 30d), EMA stack order across timeframes, ADX, trend age |
| Momentum | Returns over several horizons, cross-sectional momentum rank within the universe, RSI and its divergence from price, acceleration |
| Volume | Relative volume by hour-of-day, taker-buy share (from Binance klines' taker buy volume), volume-profile point of control and value area, volume on up vs down candles |
| Volatility | ATR %, realised vol (Parkinson / Garman–Klass), vol percentile, compression and expansion state, vol-of-vol |
| Liquidity | Quote volume, Corwin–Schultz spread estimate, Amihud illiquidity, and from Phase 9 capture: real spread and depth within 0.5% |
| Context | BTC trend and vol state, alt-vs-BTC relative strength, universe breadth (share above 4h EMA50), average cross-pair correlation, macro and exchange-event windows |

- Grammar conditions reference these features and the regime/state outputs, so a hypothesis reads as "in a compressed-volatility, rising-structure market with strong breadth, a range break on high taker-buy share continues". Each hypothesis must state the **mechanism** it expects (why the edge should exist) and the market state it applies to; the gate's evidence is recorded per state, building the library's "where it works" record.
- The same feature library feeds regime and ML models (6.6), so better market models directly improve every strategy that conditions on them.

### 6.2 Rule-block grammar and shared block library
- A strategy is a JSON document validated by a JSON Schema: `entry` (one trigger + 0–3 confirmations), `filters` (regime labels, trend context, volatility percentile, BTC context, liquidity), `stop` (ATR, swing low, percent; must keep the existing 4.5% tradeable-stop rule), `exits` (R target, ATR trail, time stop, opposite signal), and `params` with allowed ranges.
- Each block is a pure, causal Python function in `trading_system.strategies.blocks` over closed-candle features. **The screener and `ConductorStrategy` call the same block functions**, so parity differences can only come from fills and accounting, not from signal logic.
- The three existing strategies are re-expressed in the grammar as the first library entries; their current modules stay until parity is shown, then are retired in favour of the grammar versions.
- A new block = a normal code change: tests including a look-ahead test (truncate the data at t, the value at t must not change), code review, owner-approved merge.

### 6.3 Research engine (new package `trading_system.research`, separate Docker image)
- **Screener:** vectorised signal computation per pair, then an event loop that simulates fills at next-candle open with the research cost model (fees, half-spread, slippage) and stops/targets checked on 1h high/low with the conservative "stop first" assumption when both are hit in one candle. Reports per-pair and pooled trades, expectancy in R with confidence interval, and results by regime label.
- **Evaluation unit:** each strategy is judged standalone across the universe (all its signals, unlimited slots) for evidence, and separately through a one-slot portfolio simulation for the realistic system view. Gate statistics use the standalone trades.
- **Trial registry:** every evaluated spec (hash of spec + params + data range + engine version) is a ledger row. Nothing is evaluated without being registered. Robustness runs of one candidate (the ±20% perturbations, cost stress) are recorded but flagged as non-selecting: they test a chosen spec, they don't choose one.
- **Effective trial count:** the DSR in the gate uses the *effective* number of independent trials, not the raw count. Variants' daily R series are clustered by correlation (hierarchical clustering, distance = sqrt((1−ρ)/2)), and the number of clusters is N. This keeps a 1,000-variant parameter sweep of one idea from counting as 1,000 independent ideas, while ten genuinely different ideas count as ten.
- **Hypothesis family:** assigned by the runner from the spec, never by the LLM: same entry-trigger block type + same set of filter block types = one family; parameters may differ. PBO needs ≥ 16 variants in a family; a smaller family skips PBO and must instead reach DSR ≥ 0.975.
- **Parity check:** each candidate passing the screen is re-run in the Freqtrade backtester. Pass = ≥ 95% of trades match on entry candle and exit candle, and expectancy differs by < 0.05 R. A standing CI job runs parity on fixed data for the library.
- **Research sessions:** a weekly scheduled Claude Code session reads the hypothesis log, recent results and sources, and writes new hypotheses (markdown rationale with sources and evidence labels + grammar JSON) to a data-only GitHub repository (the inbox). The PC's research runner pulls the inbox, validates against the schema, registers and screens. The inbox can hold only `.md` and `.json`; the runner rejects anything else. Prompt-injection exposure is limited to proposing specs that still have to pass the gate.

### 6.4 Evidence gate (Phase 8; replaces D-31 point thresholds)
All values provisional until signed. A candidate passes only if all hold:
1. **Sample:** ≥ 300 standalone trades in-sample across the universe; ≥ 30 in the holdout.
2. **Expectancy:** one-sided 95% lower bound of in-sample expectancy in R > 0, with costs at 2× fees and 3× slippage. The bootstrap resamples whole calendar weeks with all pairs' trades of that week together, so trades taken at the same time on correlated pairs stay together.
3. **Multiple testing:** Deflated Sharpe Ratio probability ≥ 0.95 using the effective trial count (6.3); Probability of Backtest Overfitting (CSCV, 16 splits) ≤ 0.2 within the family (or DSR ≥ 0.975 for families under 16 variants).
4. **Holdout:** at stressed costs, holdout expectancy > 0 and its one-sided 80% lower bound > 0. The holdout is the most recent 6 months, fixed at the first Phase 8 run (it is untouched today: D-32 was never spent). Each spec hash may touch it once; at most 10 holdout accesses per window in total, across all families, so the window can't be mined. The window rolls forward each quarter; data that leaves the holdout becomes ordinary in-sample data.
5. **Stability:** ≥ 60% of 3-month walk-forward windows positive; ±20% on each parameter and on pairs of parameters keeps the lower bound ≥ 0; no single trade > 10% of net R; no single pair > 30% of net R.
6. **Parity** passed (6.3).
7. **One-slot portfolio simulation (owner clarification 3):** the candidate is added to the current PAPER set and the whole system is run in the Freqtrade backtester through `ConductorStrategy` with the real selection, ranking and risk engine, 100 USDT wallet, current position limits unchanged, fees at 2×, slippage at 3×. Passes only if: system max drawdown ≤ the current drawdown-breaker limit with margin (≤ 80% of it), system expectancy one-sided 80% lower bound > 0, and adding the candidate does not lower the system's expectancy or raise its max drawdown compared with the PAPER set alone (this is the "compare with existing approved strategies" step). When the PAPER set is empty, the comparison is against holding cash.

**Thresholds are provisional (owner clarification 4).** None of the numbers above can be signed until Phase 8 shows, for that exact threshold set, that zero-edge strategies pass in ≤ 5 of 100 simulated runs and a planted 0.2 R edge over 400 trades passes in ≥ 80 of 100. If the power test fails, the thresholds (or the data requirements) change, not the test.

- Owner decision 2026-12-22 (D-42), after the power test failed: ≥ 600 in-sample trades and the planted edge tested over 600 (items 1 and thresholds); a 12-month holdout whose expectancy must be > 0, without a lower bound (item 4); instead of the 30% pair share, an 80% lower bound > 0 without the best pair (item 5); the drawdown of a typical 12 months instead of the whole history's (item 7); a leftover shorter than a 3-month window joins the window before it (item 5); 1,000 calibration runs per scenario at the same rates. See D-42.
- Owner decision 2026-12-22 (D-97): one holdout look per strategy, whatever its version, until the window has rolled past that data (item 4).

### 6.5 Governance and state machine (Phase 11)
States: `DRAFT → SCREENED → CONFIRMED → PAPER → (LIVE: never without separate owner authorisation)`, plus `SUSPENDED` and `RETIRED`.
- `SCREENED → CONFIRMED`: parity passed. `CONFIRMED → PAPER`: evidence gate passed. Automatic, with an evidence record (report hashes, trial counts, metrics, rule-set hash).
- `PAPER → SUSPENDED`: after ≥ 20 dry-run trades, if dry-run expectancy is below the 5th percentile of the **one-slot simulation** (the same trading the dry-run does, not the standalone evidence run). Also on data or parity failure. This replaces the D-39 drift pause in Phase 11; the owner can still force any state.
  - Owner decision 2026-12-22 (D-82): the percentile rule is replaced by the CUSUM shortfall rule; see D-82.
  - Owner decision 2026-12-22 (D-82): the replay is judged on the mean over 100 independent replays (seeds 0 to 99), targets unchanged; see D-82.
- `SUSPENDED → PAPER`: only on forward evidence, never the old holdout: ≥ 30 standalone trades on data that arrived after the suspension, with expectancy one-sided 80% lower bound > 0 at stressed costs.
- `→ RETIRED`: suspended twice, or 90 days suspended. Retired specs cannot be re-promoted; a changed spec is a new hash and counts as a new trial.
- **Rulebook before signature (owner clarification 1):** `docs/GOVERNANCE_RULEBOOK.md` is generated from `config/intelligence/governance.yaml` and lists every rule and threshold in plain words, with its rationale and the test evidence for it (Phase 8 null and power results for the gate, the Phase 11 replay results for suspension and retirement). The signing command refuses unless the rulebook was generated from the current rules and its evidence section is complete and passing.
- The rule set (`config/intelligence/governance.yaml`) is hashed; the owner signs the hash with a CLI command. Any change voids the signature and freezes promotion (suspension and retirement keep working: they reduce risk). Kill switch: one command stops all new entries within one candle; forced demotion of any strategy by the owner.
- CLAUDE.md rule "status changes only with owner approval" becomes "status changes only under the owner-signed rule set or by explicit owner command" (owner decision).

### 6.6 Regime and selection (Phase 12)
- Add the volatility labels that exist but are never produced (LOW_VOLATILITY, HIGH_VOLATILITY) as a separate axis from trend.
- A strategy's regime filter is kept only if its expectancy differs between regimes at 95% confidence on in-sample data, Holm-corrected across that strategy's regime cells; otherwise the regimes are merged for that strategy.
- Selection and ranking stay as built, with `expected_edge` = the gate's lower-bound expectancy for that regime cell, not the point estimate.
- **ML research track (owner clarification 6):** a model ladder, each rung adopted only if it beats the rung below on walk-forward out-of-sample data: rules → regularised linear/logistic models → gradient-boosted trees → sequence models (only if data volume supports them). Uses: market-state/regime model, trade-quality filter on a PAPER strategy (meta-labeling), and volatility forecasts for stops. Adoption test: raises the out-of-sample expectancy lower bound in ≥ 3 of 4 folds (provisional, same calibration rule as the gate).
  - Owner decision 2026-12-22 (D-92): the kept trades must also beat the compared ones over all folds together at 99% confidence.
  - Owner decision 2026-12-22 (D-89, D-90): a strategy's regimes are never widened automatically, and outside research the ranking no longer subtracts costs a second time.
- Models are trained only in the research image, on purged and embargoed walk-forward splits, and exported as versioned, hashed artefacts with a `ModelVersion` record (`RESEARCH → CANDIDATE → VALIDATED → ACTIVE → RETIRED`). The trading process only loads an approved artefact read-only and uses its output as a feature or filter; a missing or failing model means the rule fallback, never a trade. Model promotion follows the same signed rulebook.
- LLMs never authorise trades, size positions or enforce risk.

### 6.7 Where each technique is used
LLM: research reading, hypothesis writing (grammar only), news-to-block-flag classification, reports. ML: regime model and trade filter, only after beating the rule baseline. Deterministic: signals, stops, exits, sizing, risk, gate, governance. Full table in the assessment.

## 7. Calls made by Claude ("follow the recommendation")
- Research store Parquet + DuckDB; ledger stays PostgreSQL.
- Screener and Conductor share block functions (parity by construction).
- Gate values in 6.4, including ≥ 300 / ≥ 30 trades, DSR ≥ 0.95, PBO ≤ 0.2, rolling holdout.
- Standalone trades for evidence, one-slot simulation for system view.
- Weekly research cadence; data-only GitHub inbox between cloud sessions and the PC. The inbox repo is exempt from per-commit owner approval (it can hold only `.md` and `.json` that the runner schema-checks); the code repo keeps the approval rule. You approve this once when the inbox is created.
- Effective trial count by correlation clustering; families assigned by the runner; holdout cap of 10 accesses per window; re-promotion only on post-suspension data; Holm correction for regime cells.
- Gate checked against a zero-edge null and a planted-edge power test, not just random entries.
- Universe eligibility numbers (20M USDT volume, cost ≤ 10% of 1R, data-quality limits), the one-slot margin (≤ 80% of the breaker limit), the feature list in 6.2a and the ML ladder.
- Suspension after ≥ 20 dry-run trades; retirement after two suspensions or 90 days.

## 8. Phases and acceptance criteria

| Phase | Builds | Done when (all) |
|---|---|---|
| 8 Evidence gate | Trial registry; gate 6.4 (items 1–5 and 7; the existing `validate` backtest is already one-slot) as a library; threshold calibration harness (null and power tests); holdout ledger with rolling window; reports with CI, DSR, PBO; validation under 1 h per strategy. Runs on the existing Freqtrade `validate` output and current pairs; the pooled 30-pair evidence arrives with Phases 9–10 | Every run registered. **Null test:** strategies with zero true edge (randomised entries, R outcomes de-meaned to zero after costs) pass in ≤ 5 of 100 runs. **Power test:** a planted edge of 0.2 R over 400 trades passes in ≥ 80 of 100. The three current strategies each get a verdict with a confidence interval; "insufficient trades" is an acceptable verdict. |
| 9 Data platform | Universe selector with the eligibility checks of 6.1 and point-in-time history; full archive download for the universe; Parquet/DuckDB store; live book capture; macro calendar backfill to 2023 | ≥ 30 pairs with no unreported gaps. Capture uptime ≥ 99% over 30 days. Look-ahead test over every feature passes. Disk use within a stated budget. |
| 10 Research engine | Market-state feature library (6.2a); grammar + schema with mechanism and market-state fields; shared blocks; screener; parity job; hypothesis log; inbox + weekly session | ≥ 1,000 variants/hour on the PC. Parity ≥ 95% trade match on the library. Every hypothesis has sources and an evidence label. CI proves the trading image contains no research or LLM code. |
| 11 Governance | State machine; rulebook generated with its test evidence; signed rule set; auto promote/suspend/retire; library view; kill switch | Every transition has an evidence record. Editing a rule freezes promotion until re-signed. A 2-year replay suspends a decaying strategy within the stated trade count. Kill switch stops entries within one candle. |
| 12 Regime + ML | Volatility axis; differentiation test; ML ladder, model registry and read-only artefact loading | Regime used only where significant. ML adopted only if it beats rules in ≥ 3 of 4 folds; otherwise rules stay. |
| 13 Live readiness | Legal and account answers (D-09, D-10); server; stops on exchange; trade-only key | Separate, explicit owner authorisation; not covered by this approval. Nothing here authorises real-money trading. |

Phases 9 and 10 may run in parallel after 8. Each phase ends with an owner review.

## 9. Left to the builder
Module and file layout inside the named packages; Parquet partitioning; bootstrap implementation details; schema field names; how the library view is shown (CLI table or daily report section); the exact WebSocket client; CI job layout.

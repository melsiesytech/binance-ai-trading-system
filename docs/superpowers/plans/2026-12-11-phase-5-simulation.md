# Phase 5 — First End-to-End Research and Simulation Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The roadmap's Phase 5 chain: data quality → features → rule-based regime → three baseline strategies → selection → ranking → portfolio snapshot → risk gate → Freqtrade (backtest or dry-run) → ledger. It also adds a validation-report command that produces the first evidence per `BACKTESTING_AND_VALIDATION.md`. Untested (`DRAFT`) strategies can trade **only in historical backtests** (owner decision 2026-12-11). Dry-run still trades only `VALIDATED` strategies, so it stays at zero trades until the owner promotes one.

**Architecture:** Pure modules carry the intelligence: `features/`, `intelligence/regime/`, `strategies/`, `intelligence/selection.py`, `portfolio/snapshot.py`. None of them imports Freqtrade.
- `ConductorStrategy` computes features, regime, signals and the selected candidate as dataframe columns.
- On an entry attempt, `PipelineProposalSource` (in `integrations/freqtrade/`) does three things:
  - turns the selected row into the ledger lineage (observation → features → regime → evaluation → opportunity → proposal);
  - builds the portfolio and market snapshots;
  - calls `RiskGate.assess` on every call.
- The Phase 4 bridge then sizes and re-checks the entry.
- Each backtest writes to its own SQLite research ledger, so every trade can be reconstructed.

**Tech Stack:** pandas 3 (vectorised indicators written by us; no new indicator dependency), Freqtrade 2026.11 (backtester, `merge_informative_pair`, `custom_stoploss`, `custom_exit`, trade custom data), pydantic 2, Hypothesis, existing ledger and risk gate.

**Spec:**
- `docs/STRATEGY_BASELINES.md`: owner accepted it 2026-12-11.
- `docs/STRATEGY_ENGINE_SPECIFICATION.md`, `docs/AI_INTELLIGENCE_SPECIFICATION.md` (regime rules, ranking), `docs/PORTFOLIO_MANAGEMENT_SPECIFICATION.md`, `docs/BACKTESTING_AND_VALIDATION.md`, `docs/MARKET_DATA_SPECIFICATION.md`, `docs/RISK_MANAGEMENT_SPECIFICATION.md`.
- ADR-0001.
- Owner decisions 2026-12-11:
  - research mode is for backtests only (card);
  - a breaker reset makes current equity the new peak (D-27);
  - one open trade; 100 USDT wallet.

## Global Constraints

- No live trading, no API keys, Spot only, long-only. No change to existing risk limits. `dry_run` stays true; the guard is unchanged.
- **Research mode** relaxes exactly one check: `STRATEGY_ELIGIBLE` accepts `DRAFT`/`BACKTESTED` strategies that are enabled. It is on only when Freqtrade's runmode is `backtest`. Every decision records `research=true|false`. In any other runmode, a research flag is refused at startup.
- Strategies never size, read wallets or place orders. A setup whose stop is more than 4.5% from entry emits no signal. Every trade has a time stop. No averaging down.
- Signals use closed candles only; entry at the next open. No feature may depend on a later row.
- Regime ruleset `regime-rules` 1.0.0. Confidence below 0.6 (provisional, from the AI spec) gives `UNCERTAIN`, which means no entries.
- Costs in research: fee 0.1% per side, plus slippage 0.05% per side. Slippage is modelled as extra fee in Freqtrade's `--fee`. An assumed half-spread per pair comes from config (provisional 0.02% BTC/ETH, 0.05% others).
- Holdout: the most recent 6 months before the data end date stay locked. A holdout run writes a `validation.holdout_used` `SystemEvent` naming the strategy version; a second use is reported as in-sample.
- Promotion to `VALIDATED` is not implemented. It stays a manual owner decision (D-16 thresholds open).
- No commit or push without owner approval.

## Review Focus

1. Research mode must never be active outside a backtest: not in dry-run, not through `FREQTRADE__*` overrides, not by default. (Tasks 1, 7)
2. Look-ahead: no feature, regime label, signal or 4h context value at candle *t* may change when rows after *t* are added. Property test on every column. (Tasks 2–4)
3. A selected candidate that the risk gate rejects must produce no trade, and every trade in a backtest must have a full ledger lineage ending in an APPROVED decision. (Task 7)
4. Exits and stops must work even if the pipeline, the ledger or the risk gate fails. `custom_stoploss` and `custom_exit` never depend on the gate. (Task 7)
5. After the owner resets a tripped breaker, the snapshot's peak becomes current equity and the next proposal can pass DRAWDOWN_BREAKER. (Task 6)

---

### Task 1: Research mode in the risk engine

**Files:**
- Modify `domain/risk_inputs.py`, `risk/engine.py` (ENGINE_VERSION 1.1.0), `risk/service.py`, `integrations/freqtrade/guard.py`.
- Tests: `tests/unit/risk/test_engine.py`, `tests/integration/test_risk_gate.py`, `tests/unit/integrations/test_guard.py`.

**Interfaces — Produces:**
- `RiskContext.research: bool = False`.
- `RiskGate(..., research: bool = False)`.
- `research_allowed(config: dict) -> bool` in `guard.py`: True only when `runmode` is `backtest`.

- [ ] Failing tests:
  - a DRAFT strategy is REJECTED by STRATEGY_ELIGIBLE without research, and passes with it;
  - a disabled or RETIRED/SUSPENDED strategy fails even in research;
  - `inputs["research"]` is recorded;
  - `research_allowed` returns False for `dry_run`/`live`/`webserver`/a missing runmode;
  - 100% branch coverage holds.
- [ ] Implement, GREEN.

### Task 2: Feature pipeline

**Files:** Create `features/indicators.py`, `features/pipeline.py`. Test `tests/unit/features/`.

**Interfaces — Produces:**
- Pure functions on pandas Series/DataFrame: `ema`, `rsi` (Wilder), `atr` (Wilder), `adx`, `bollinger` (mid, upper, lower), `donchian_high`/`donchian_low` (previous *n* candles, excluding the current one), `volume_sma`, `atr_percentile` (rolling 90 days).
- `build_features(df_1h, df_4h) -> DataFrame` merges 4h context onto 1h without look-ahead. A 4h candle is visible only after it closes.
- `FEATURE_SET_VERSION = "1.0.0"`.

- [ ] Failing tests:
  - known values against hand-computed fixtures;
  - NaN during warm-up, never a forward fill;
  - the look-ahead property: Hypothesis appends random rows, and values at earlier rows are unchanged;
  - 4h alignment: the 1h row at 05:00 sees the 4h candle that closed at 04:00, not the one closing at 08:00.
- [ ] Implement, GREEN.

### Task 3: Rule-based regime classifier

**Files:** Create `intelligence/regime/rules.py`. Test `tests/unit/intelligence/test_regime.py`.

**Interfaces — Produces:**
- `classify(features: DataFrame, cfg: RegimeConfig) -> DataFrame`, with columns `regime_label`, `regime_confidence` and `regime_evidence` (dict per row).
- Precedence: STRESS > LOW_LIQUIDITY > BREAKOUT > TREND_UP / TREND_DOWN (4h ADX ≥ 25 and EMA50 vs EMA200 slope) > RANGE (ADX < 20).
- ADX between 20 and 25 → UNCERTAIN.
- Confidence is the normalised distance from thresholds. Confidence < 0.6 → UNCERTAIN.
- Volatility percentile is evidence only, not a label (ruling: one label per row).
- `RULESET = ModelVersion(name="regime-rules", version="1.0.0", kind="ruleset", code_hash=<module hash>)`.
- `RegimeConfig` thresholds live in `config/intelligence/regime.yaml`, marked provisional.

- [ ] Failing tests:
  - one fixture per label;
  - the precedence order;
  - abstention at the band edges;
  - the look-ahead property from Task 2;
  - STRESS from a 3σ BTC return.
- [ ] Implement, GREEN.

### Task 4: The three baseline strategies and the registry

**Files:**
- Create `strategies/base.py`, `strategies/trend_pullback.py`, `strategies/range_reversion.py`, `strategies/vol_breakout.py`, `strategies/registry.py`.
- Create `config/strategies/{trend-pullback,range-reversion,vol-breakout}.yaml`.
- Test `tests/unit/strategies/`.

**Interfaces — Produces:**
- `StrategySpec` protocol:
  - `key`, `regimes`;
  - `signals(features, params) -> DataFrame` with `entry` (bool), `stop` (price) and `target` (price or NaN);
  - `exit_reason(trade_view, row, params) -> str | None` (trend break, middle band, Donchian exit, time stop);
  - `trailing_stop(trade_view, row, params) -> Price | None`.
- `load_registry(dir) -> dict[str, (StrategySpec, StrategyDefinition)]`:
  - validates params against the YAML ranges (out of range → refuse);
  - computes `code_hash` from the module source;
  - status DRAFT.
- Rules exactly as in `docs/STRATEGY_BASELINES.md`. The 4.5% tradeable-stop rule lives in `base.py`.

- [ ] Failing tests:
  - per strategy, a crafted series that must signal and a near-miss that must not;
  - the stop above 4.5% suppressed;
  - each exit reason;
  - the trailing stop only rises;
  - a parameter out of range is refused;
  - a code change changes the hash;
  - the look-ahead property.
- [ ] Implement, GREEN.

### Task 5: Selection and ranking

**Files:** Create `intelligence/selection.py`. Test `tests/unit/intelligence/test_selection.py`.

**Interfaces — Produces:**
- `select(row, registry, research: bool) -> Selection(strategy_key | None, reasons: dict[key, str])`:
  - eligible = enabled ∧ (VALIDATED, or research ∧ DRAFT/BACKTESTED) ∧ label ∈ regimes ∧ entry ∧ tradeable stop;
  - more than one eligible → the highest expected edge.
- `rank(candidates, evidence) -> list[Ranked]`, with `score = expected_edge × regime_confidence × liquidity_factor − cost_penalty` (AI spec).
  - `expected_edge` is the strategy's per-regime expectancy in R from an evidence file. It is shrunk by `n / (n + 30)` and is 0 without evidence.
  - In research mode with no evidence, score = `regime_confidence × liquidity_factor` (ruling: research needs some order; recorded in the decision inputs).
- With one slot, only the top candidate per candle becomes a proposal. Score ≤ 0 outside research → NO_TRADE.

- [ ] Failing tests:
  - exclusion reasons for each rule;
  - a tie broken by strategy key (deterministic);
  - no evidence outside research → NO_TRADE;
  - the shrinkage maths.
- [ ] Implement, GREEN.

### Task 6: Portfolio snapshot builder and the breaker reset baseline

**Files:** Create `portfolio/snapshot.py`. Modify `risk/controls.py`, the `__main__.py` `breaker-reset`. Tests: `tests/unit/portfolio/test_snapshot.py`, `tests/integration/test_risk_controls.py`.

**Interfaces — Produces:**
- `build_snapshot(now, cash, open_positions: list[MarkedPosition], closed: list[ClosedTrade], fees_paid, previous: PortfolioSnapshot | None, reset_baseline: Decimal | None, consistent: bool) -> PortfolioSnapshot`:
  - equity = cash + marked positions;
  - day start equity at 00:00 UTC and week start equity at Monday 00:00 UTC, from realised P&L and marks;
  - peak = max(equity, the previous peak since the latest reset, the reset baseline).
- `reset_breaker` gains `equity: Decimal` (from the newest `PortfolioSnapshot` in the ledger; refused if there is none). It stores `peak_baseline` in the event (owner decision D-27, option "reset sets a new peak").

- [ ] Failing tests:
  - equity and P&L arithmetic;
  - the day and week boundaries;
  - peak monotonic between resets;
  - after a trip and a reset, the next snapshot's peak equals equity and the gate APPROVES a fresh proposal;
  - a reset with no snapshot is refused.
- [ ] Implement, GREEN.

### Task 7: Pipeline wiring in ConductorStrategy

**Files:**
- Create `integrations/freqtrade/pipeline.py`.
- Modify `user_data/strategies/ConductorStrategy.py`, `config/freqtrade/config.json` (`informative 4h`, research spreads).
- Test `tests/contract/test_pipeline_contract.py`.

**Interfaces — Produces:**
- `PipelineProposalSource(ledger, gate, registry, dataframe_provider, wallet_view, market_view)`:
  - implements `decision_for(pair, candle_open)`. It records the lineage and calls `RiskGate.assess` on every call (Phase 4 protocol).
  - market view: in backtest, bid/ask = close ± assumed half-spread and slippage = config; in dry-run, from Freqtrade's ticker.
  - data status: the `data.quality` check on the analysed dataframe.
- `ConductorStrategy`:
  - `populate_indicators` → features + regime + signals + selection columns;
  - `populate_entry_trend` → `enter_long` where a candidate is selected, `enter_tag` = strategy key;
  - `custom_stoploss` from the trade's stored stop and trailing stop;
  - `custom_exit` from the opening strategy's `exit_reason`;
  - research = `research_allowed(config)`;
  - research ledger = `user_data/research/<run-id>.sqlite` in backtest, and `DATABASE_URL` in dry-run.
- Fail-closed: an error in the entry path gives no entry. An error in the exit helpers falls back to the stored stop and Freqtrade's own stoploss, never "hold forever".

- [ ] Failing contract tests on the real backtester with synthetic trending and ranging data:
  - a research backtest makes ≥ 1 trade, and every trade's `enter_tag` maps to an APPROVED decision with complete `Ledger.lineage`;
  - the same data in a `dry_run` runmode configuration gives research false and 0 trades (DRAFT strategies);
  - a gate rejection (emergency stop set in the research ledger) gives 0 trades;
  - exits fire when the ledger is unreadable;
  - the stop is respected (loss per trade ≤ the risk budget plus costs on gap-free data);
  - the existing contract tests stay green.
- [ ] Implement, GREEN.

### Task 8: Validation report command

**Files:** Create `integrations/freqtrade/validation.py`, plus the `__main__.py` command `validate`. Test `tests/contract/test_validation_contract.py`.

**Interfaces — Produces:** `python -m trading_system validate --strategy KEY --datadir … --end YYYYMMDD [--holdout]`.
- It runs research backtests for one strategy over:
  - in-sample (everything before the holdout);
  - rolling 3-month windows;
  - fee × 2 and slippage × 3 stress;
  - ±20% on each parameter;
  - holdout only with `--holdout`, and logged.
- Metrics:
  - net return, max drawdown, profit factor, expectancy (R and USDT), Sharpe, Sortino;
  - win/loss distribution, average duration, trades per month, exposure, fees;
  - share of positive months, per-regime breakdown;
  - rejected proposals by check code;
  - Monte Carlo (1,000 reshuffles) drawdown percentiles;
  - comparison with cash and buy-and-hold BTC.
- Output: `reports/validation/<strategy>-<version>-<date>.{md,json}`. The report states it is not evidence of future profit and shows each promotion-gate threshold as "provisional, owner to approve".
- It also writes the per-regime expectancy evidence file that Task 5 reads.

- [ ] Failing tests on synthetic data:
  - the report has every required metric;
  - the holdout run writes the event, and a second run is labelled in-sample;
  - stress runs are at least as bad as the base on costs;
  - the evidence file round-trips into `rank`.
- [ ] Implement, GREEN.

### Task 9: Docs, runbook and CI

**Files:**
- Docs: `STRATEGY_ENGINE_SPECIFICATION.md`, `AI_INTELLIGENCE_SPECIFICATION.md`, `PORTFOLIO_MANAGEMENT_SPECIFICATION.md`, `BACKTESTING_AND_VALIDATION.md` (implemented status, rulings), `OPEN_TECHNICAL_DECISIONS.md` (D-06 accepted, D-27 decided, regime thresholds, spreads), `OPERATIONS_RUNBOOK.md` (download 1h and 4h; run `validate` for each strategy; send back the report files), `PROJECT_STATUS.md`, `CHANGELOG.md`, `STRATEGY_BASELINES.md` (owner accepted).
- Make the CI coverage step include the new pure modules: `--cov=trading_system.features --cov=trading_system.intelligence --cov=trading_system.strategies` at ≥ 95% branch (risk stays at 100%).

- [ ] Failing CI test; docs; full suite on 3.12/3.13/3.14 with Freqtrade and PostgreSQL; ruff, mypy.

## After this plan (owner's machine)

The sandbox cannot reach Binance. The first real validation reports come from the owner running the runbook's `validate` commands on real data. I then analyse the report files. No strategy is promoted without the owner's logged decision.

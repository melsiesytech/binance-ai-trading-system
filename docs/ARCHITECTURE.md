# System Architecture

**Status:** Integration model accepted ([ADR-0001](ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md)). Component internals below are **proposed** until each phase's design is reviewed.

## Design objective

An independently running, modular Binance **Spot** system. Freqtrade is the trading framework; the intelligence (regime, strategy selection, opportunity ranking, portfolio allocation) and the deterministic risk engine are ours. Claude Code is the development tool, never the runtime. Current mode: backtesting and dry-run only.

## Owner decisions that shape the design

| Decision | Source |
|---|---|
| Integration model A (single bot + conductor adapter) | Owner, 2026-12-11 |
| One wallet, **one open trade at a time** | Owner, 2026-12-11 |
| Minimum wallet capital to enable trading: **100 USDT equivalent**; below this, no new entries. The full actual wallet equity is the trading capital and the basis for percentage risk/sizing (not a fixed 100 USDT wallet cap). | Owner clarification, 2026-12-25 |
| Goal: slow, steady, capital-preserving growth; prefer no trade over a doubtful trade | Owner, 2026-12-11 |
| Both technical **and fundamental** analysis must be included | Owner, 2026-12-11 |
| Holding period hours to days; 1h decision candles, 4h and 1d context | Owner delegated; Claude Code recommendation |

## Process view

Target design. As of Phase 2: the `trading_system` foundation, the Freqtrade dry-run config, the config guard (run by a launcher before Freqtrade starts and in the strategy constructor) and an empty `ConductorStrategy` (entries always refused) exist. As of Phase 3 the domain records and the append-only ledger exist (`trading_system.domain`, `trading_system.persistence.ledger`). Intelligence modules and the risk engine do not exist yet.

```
┌──────────────────────── one container / process ────────────────────────┐
│ Freqtrade 2026.11 (dry_run=true, spot, max_open_trades=1, no API keys)  │
│   exchange (ccxt, public data) · dry-run wallet · backtester · FreqUI   │
│                     │ strategy callbacks                                │
│   ConductorStrategy (thin adapter, fail-closed wrappers)                │
│                     │ plain Python calls                                │
│   trading_system package (no Freqtrade imports)                         │
│     data quality · features · regime · strategy registry + library      │
│     selection · opportunity ranking · portfolio · RISK ENGINE · ledger  │
└─────────────────────────────────────────────────────────────────────────┘
          │ Freqtrade trade DB                  │ project ledger DB
          └──────────── PostgreSQL (two databases) ────────────┘
```

## Components

| # | Component | Responsibility | Where |
|---|---|---|---|
| 1 | Market data | Freqtrade downloads/refreshes OHLCV. Our data-quality module checks freshness, gaps, duplicates and timestamps, and labels data `OK / STALE / MISSING / INACTIVE`. Spread and order-book observations come from ccxt tickers in dry-run. | Freqtrade + `trading_system.data` |
| 2 | Features | Small, documented feature set computed only from closed candles. | `trading_system.features` |
| 2b | Fundamentals and context | Exchange events, token unlocks, security incidents, macro calendar, market-wide sentiment. Block-only at first; a ranking input only once validated. | `trading_system.intelligence.fundamentals` |
| 3 | Regime | Classifies trend-up, trend-down, range, high-vol, low-vol, breakout, stress, illiquid; emits confidence, evidence, version; may **abstain**. | `trading_system.intelligence.regime` |
| 4 | Strategy registry | Versioned definitions (YAML metadata + Python signal module) with supported regimes, parameters, validation status, enabled flag. | `trading_system.strategies` + `config/strategies/` |
| 5 | Strategy selection | Picks one eligible, validated strategy per pair or returns NO_TRADE, with an explanation. | `trading_system.intelligence.strategy_selection` |
| 6 | Opportunity ranking | Ranks pair+strategy candidates per candle; deduplicates. | `trading_system.intelligence.opportunity` |
| 7 | Portfolio | Equity, exposure, sizing proposal, cost awareness. | `trading_system.intelligence.portfolio`, `trading_system.portfolio` |
| 8 | **Risk engine** | Deterministic, final authority. Pure functions over an immutable snapshot + config. Returns APPROVED / REJECTED / DEFERRED / REQUIRES_REVIEW with reasons. | `trading_system.risk` |
| 9 | Execution boundary | `ConductorStrategy` adapter + Freqtrade dry-run. No other code reaches exchange order endpoints. | `trading_system.integrations.freqtrade`, `user_data/strategies/` |
| 10 | Ledger | Append-only records linking candle → features → regime → evaluation → proposal → risk decision → order/fill → P&L. | `trading_system.persistence` |
| 11 | Monitoring | FreqUI, structured logs, health endpoint. The `dashboard` service is a local, read-only page of historical and paper trades (D-04): it reads run files (`reports/runs`), validation reports, Freqtrade's dry-run database and the ledger, and nothing reads its files back into a decision. | `trading_system.monitoring`, `trading_system.dashboard` |
| 12 | Evaluation | Backtest orchestration, walk-forward, metrics, promotion gates. | `trading_system.backtesting` |
| 13 | Operations (Phase 7) | Separate `ops` container: scheduler, health checks, send-only Telegram alerts, delisting refresh, Freqtrade DB backup, daily report, governance job (Phase 11; it replaced the drift pause). A `backup` sidecar dumps the ledger; a one-shot `migrate` service applies migrations and the app role. Reads the ledger; writes `ops.*` events and, through the governance job, strategy status changes. | `trading_system.ops`, `docker-compose.yml` |

### Research data platform (Phase 9)

| # | Component | Responsibility | Where |
|---|---|---|---|
| 14 | Research | Archive client, Parquet + DuckDB store (every row has `known_at`; reads through `ResearchStore.connect(as_of)`), point-in-time weekly universe, research service (jobs). Research data only: it never edits the trading allowlist, risk limits or `dry_run`. | `trading_system.research`, services `research`, volume `marketdata` |
| 15 | Capture | Sidecar writing per-minute `bookTicker` summaries and depth-20 snapshots for the universe pairs from Binance's public stream; reads the universe from `universe/current.json`; imports nothing from `research`. | `trading_system.ops.capture`, service `capture` |

**Import boundary (verified fact, AST test).** Only `trading_system.research` itself and `__main__.py` (lazily, inside the command branch) may import `trading_system.research`. `research` may import trading code (strategies, features, fundamentals) but never `freqtrade`, `ccxt` or (Phase 10) `trading_system.integrations.freqtrade`. The trading loop, risk engine, Freqtrade config and allowlist are unchanged. The `ops` service mounts `marketdata` read-only for health checks.

### Research engine (Phase 10)

| # | Component | Responsibility | Where |
|---|---|---|---|
| 16 | State feature library | Causal `st_` columns on 1h, 4h and 1d ([Market-state features](MARKET_STATE_FEATURES.md)). | `trading_system.features.state` |
| 17 | Blocks and grammar | One function per rule, shared by the three module strategies, the screener and `ConductorStrategy`; hypotheses are data (JSON) compiled to a `StrategySpec`. | `trading_system.strategies.blocks`, `.grammar`, `config/strategies/grammar/` |
| 18 | Screener, trials, inbox | Vectorised screener (standalone and one-slot views), trial registration, the data-only hypothesis inbox and the results pushed back to its `results/` (D-66). | `trading_system.research.screener`, `.inbox`, `.inbox_results` (research image only) |
| 19 | Parity | Trade matching and gate item 6 in `evidence/`; the Freqtrade side in `integrations/freqtrade/parity.py`; only `__main__.py` wires the screener to it. | `trading_system.evidence.parity`, `trading_system.integrations.freqtrade.parity` |

**Images (verified fact from the Dockerfiles; recommendation D-67).** `Dockerfile` (trading: `freqtrade`, `ops`, `capture`, `migrate`, `app`) removes `trading_system/research` before installing and installs no extra, so no DuckDB. `Dockerfile.research` (service `research`) is built on Freqtrade 2026.11 with `git` and the `research` extra. **Open question:** neither image has been built by CI yet (GitHub Actions billing, `PROJECT_STATUS.md`). **Verified fact (known limitation):** the trading image's `COPY src` layer still contains the research source; a multi-stage build would remove it (not yet done).

**Import boundaries (verified fact, tests).** `features`, `strategies`, `evidence`, `intelligence` and `integrations` never import `trading_system.research`; `research` never imports `freqtrade` or `integrations.freqtrade`; only `__main__.py` wires both. Inbox content is parsed as JSON or text and never imported or executed. No LLM SDK is in any dependency or image (owner decision: LLMs write no executable code in the trading process).

## Mandatory decision flow

Market data → quality check → technical features + fundamental assessment → regime → eligible strategies → selection → opportunity ranking → portfolio sizing → **risk engine** → Freqtrade dry-run order → ledger.

No model, strategy or LLM may call an exchange order endpoint. A risk rejection is final for that proposal. Uncertain state means no new entry.

## Core data models (Phase 3)

TradingPair, Candle, MarketObservation, DataQualityStatus, FeatureSnapshot, RegimeClassification, StrategyDefinition, StrategyEvaluation, Opportunity, TradeProposal, RiskDecision, PortfolioSnapshot, Position, Order, Fill, PerformanceRecord, ModelVersion, ConfigVersion, SystemEvent.

Every record has a UUID, a UTC timestamp, and the IDs of the records it was derived from. `ConfigVersion` stores a hash of risk and strategy config so any decision can be replayed.

**Implemented in Phase 3 (verified fact, tested on SQLite and PostgreSQL 17):**
- Records are frozen pydantic models in `trading_system.domain` (no database or Freqtrade imports). Money, prices and ratios are `Decimal` from strings only; datetimes must be timezone-aware and are stored as UTC.
- The ledger is append-only: database triggers refuse `UPDATE` and `DELETE` on every ledger table (and `TRUNCATE` on PostgreSQL). A change of state (order status, strategy status, position) is a new row; the newest row is the current state (`Ledger.latest`).
- Foreign keys link each record to its parents; SQLite connections made by `make_engine` turn on foreign keys and recursive triggers (so `REPLACE` cannot bypass the append-only rule).
- Limit: the database owner can drop or disable triggers; separate owner and application roles are open decision D-24.
- `Ledger.record` re-validates every record before inserting it, and checks that a proposal's idempotency key matches its strategy, pair, timeframe and candle (UTC). A new order or strategy state must be strictly later than the current one, so `Ledger.latest` is unambiguous. Decimals are limited to 20 integer digits and 18 decimal places on both databases.
- `Ledger.record` stores a trade proposal once per idempotency key (strategy, version, pair, timeframe, candle, side); a retry returns the stored proposal. A feature snapshot must be dated at its candle's close (no look-ahead).
- `Ledger.lineage(decision_id)` returns decision → proposal → opportunity → evaluation → strategy, regime → model version, features → market observation, and config version, or raises `LineageBroken`.
- `Candle` and `TradingPair` are value objects, not ledger rows: candles stay in Freqtrade's files.
- `Order`, `Fill` and `Position` mirror Freqtrade's trade DB (the source of truth) and keep its IDs.

## Proposed repository layout

```
CLAUDE.md  README.md  pyproject.toml  uv.lock  Dockerfile  docker-compose.yml  .env.example
config/            settings/  risk/  strategies/  freqtrade/ (config.dryrun.json, config.backtest.json)
src/trading_system/
  core/ config/ data/ features/
  intelligence/{regime,opportunity,strategy_selection,portfolio}/
  strategies/ risk/ portfolio/ backtesting/ persistence/ monitoring/
  integrations/freqtrade/   (adapter helpers; the only package allowed to import freqtrade)
user_data/strategies/ConductorStrategy.py   (thin; imports trading_system)
tests/{unit,integration,backtesting,security,contract}/
scripts/   (Alembic migrations: src/trading_system/persistence/migrations/)   deployment/   docs/
```

Change from the original proposal: `execution/` is dropped (Freqtrade is the executor); a `tests/contract/` suite pins Freqtrade callback behaviour; `user_data/` follows Freqtrade conventions.

## Reliability and auditability

Idempotent proposal keys; fail closed on stale data, missing candles, inconsistent balances, risk-engine errors or timeouts; structured JSON logs; health checks; restart recovery from the two databases; global emergency stop (file/DB flag checked by the risk engine, plus Freqtrade `stopentry`).

## Governance (Phase 11)

| # | Component | Responsibility | Where |
|---|---|---|---|
| 20 | Governance | Rule set and signature, pure decision rules, the one transition writer, owner commands, replay, rulebook, strategy library. Imports nothing from `research`. | `trading_system.governance`, `config/intelligence/governance.yaml` |
| 21 | Governance job | Hourly in `ops`: suspends and retires first (signed or not), then at most one promotion step per strategy while nothing freezes promotion. Never creates, sizes or approves a trade, and never writes `config/`. | `trading_system.ops.governance` |
| 22 | Governance evidence | Daily in `research`: the one-slot reference, the post-suspension forward test and the quarterly parity of `PAPER` strategies. Writes no status. | `trading_system.research.governance`, `research.service` |

**Data handover (verified fact, code).** The trading image has no research code, so the research image hands its two computed inputs over through the ledger: `governance_evidence` rows (migration 0008) hold raw per-trade R with a hash of the trades, never a statistic, and `ops` recomputes every statistic from them. Parity results go through `parity_checks`. Every governance status change is one transaction of three rows: the new strategy row, a `strategy_transitions` evidence row and a system event.

**Config mounts (recommendation, D-84).** `ops` mounts `config/intelligence` read-only; the commands that write rule files or the rulebook run as one-off `app` containers with it, `docs` and `reports` mounted read-write (not `ops`: its read-only mount wins on Docker Desktop for Windows). The `research` and `freqtrade` images hold the copy of `config/` they were built with.

## Regime and models (Phase 12)

| # | Component | Responsibility | Where |
|---|---|---|---|
| 23 | Volatility axis and regime cells | `vol_label` beside the trend label; the cell differentiation test (pure). | `trading_system.intelligence.regime`, `trading_system.evidence.regime_cells` |
| 24 | Models (trading side) | Artefact format, verified read-only loading, numpy-only evaluation, model inputs, registry queries. Imports no training library. | `trading_system.models` |
| 25 | Model training | Labelled in-sample trades, purged walk-forward, ridge and LightGBM ladder. Research image only; writes no status. | `trading_system.research.ml` |
| 26 | Model governance | Adoption test, lifecycle under the signed rules, owner retire. | `trading_system.governance.adoption`, `.models` |

**Data flow (verified fact, code and tests).**

1. `research` (job at 08:00 UTC, or `research models train`) reads the store, writes JSON artefacts to the `models` volume and `ModelVersion`, `ModelArtefact` and `ModelAdoption` rows to the ledger (migration 0009).
2. `ops` (hourly governance job) recomputes the adoption test from the raw folds, checks the artefact (volume mounted read-only) and records `ModelTransition` rows with system events.
3. `freqtrade` (`PipelineProposalSource`, dry-run only) reads the `ACTIVE` model, checks the artefact's sha256 on every use and may veto the winning candidate before the risk engine; it records `model.filter` events.

**Boundaries (verified fact, tests).** `lightgbm` is imported only under `research.ml` and is in the `research` extra only; only `research` and `__main__.py` import `research.ml`; the trading-image check refuses `lightgbm`, `xgboost`, `catboost` and `torch`. **Recommendation (D-93):** artefacts are data (canonical JSON), never pickle or code.


## Multi-agent operations, telemetry and pre-trade integrity (Version 1.3)

The approved design direction for the three borrowed capabilities—specialized agent roles, read-only operational telemetry, and block-only pre-trade asset/market-integrity screening—is specified in [Multi-Agent Operations Specification](MULTI_AGENT_OPERATIONS_SPECIFICATION.md).

This is an extension of the existing architecture:
- Conductor schedules logical workers; it remains the only orchestrator.
- Freqtrade remains the only execution framework and the single-bot/single-wallet/single-position model is unchanged.
- The existing dashboard is extended; it remains localhost-only, GET-only and read-only.
- Integrity checks extend existing data-quality and fundamentals context. They may veto but never originate, rank upward or size trades.
- The deterministic Risk Engine remains the final authority.
- Research, paper and live boundaries, signed evidence governance and owner approval requirements remain unchanged.

All capabilities in the Version 1.3 specification are proposed until their implementation and acceptance tests are merged.

# Phase 3 — Core Domain and Ledger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Typed, validated domain models for the 19 core records in `docs/ARCHITECTURE.md` ("Core data models"), an append-only ledger schema with Alembic migrations, and a ledger API that can reconstruct how any risk decision was reached, from the market observation to the outcome. Nothing in this phase trades, decides or calls Freqtrade.

**Architecture:** A new pure package `trading_system.domain` (pydantic v2, frozen models, no database or Freqtrade imports) holds the records and their lifecycle rules. `trading_system.persistence` gains SQLAlchemy tables, migration `0002`, and a `Ledger` class that only inserts and reads. Ledger tables are append-only, enforced in the database by triggers (SQLite and PostgreSQL). Records that change over time (orders, positions, strategy status) are stored as new immutable rows; "current state" is the newest row. Freqtrade's trade DB stays the source of truth for orders and trades (portfolio spec); our `Order`, `Fill` and `Position` rows mirror it and keep the Freqtrade IDs.

**Tech Stack:** pydantic 2, SQLAlchemy 2, Alembic, SQLite (tests), PostgreSQL 17 (runtime and a new CI job), pytest.

**Spec:** `docs/ARCHITECTURE.md` (Core data models, Reliability and auditability), `docs/RISK_MANAGEMENT_SPECIFICATION.md` (decision outcomes, audit), `docs/STRATEGY_ENGINE_SPECIFICATION.md` (registry fields, validation status), `docs/PORTFOLIO_MANAGEMENT_SPECIFICATION.md` (snapshot fields, source of truth), `docs/MARKET_DATA_SPECIFICATION.md` (candles referenced by `(pair, timeframe, open_time)`, not duplicated), `docs/AI_INTELLIGENCE_SPECIFICATION.md` (regime output: label, confidence, features, version, validity, abstain), `docs/IMPLEMENTATION_ROADMAP.md` (Phase 3, backlog 9).

## Global Constraints

- Every ledger record has `id: UUID` and `recorded_at` (UTC), plus the IDs of the records it was derived from (architecture spec).
- All datetimes are timezone-aware UTC; naive datetimes are refused at model construction.
- Money, prices, amounts and ratios are `Decimal`; `float` and `bool` are refused for them (same rule as `RiskConfig`).
- Pairs are spot `BASE/USDT` only (no `:` settle suffix).
- Risk outcomes exactly `APPROVED`, `REJECTED`, `DEFERRED`, `REQUIRES_REVIEW`; strategy status exactly `DRAFT → BACKTESTED → VALIDATED → SUSPENDED → RETIRED` (strategy spec).
- `trading_system.domain` imports neither SQLAlchemy nor Freqtrade; nothing in this phase imports Freqtrade.
- No risk-limit, pair, strategy or owner-decision change. No commit or push without owner approval.

## Review Focus

1. A ledger row changed or deleted after insert (ORM update, raw SQL `UPDATE`/`DELETE`) must fail in both SQLite and PostgreSQL. (Task 5, Task 7)
2. The same trade proposal recorded twice (a retried callback) must yield one row, and the second call must return the first record. (Task 6)
3. A record that names a parent ID that does not exist must be refused by the database (foreign keys on in SQLite too). (Task 5)
4. Naive timestamps, `float` money, negative amounts, confidence outside 0–1, and an `APPROVED` decision that lists failed checks must all be refused before reaching the database. (Tasks 1–4)
5. Lineage of a risk decision must come back complete and in order, and a missing link must be reported, never silently skipped. (Task 6)

---

### Task 1: Domain primitives and enums

**Files:** Create `src/trading_system/domain/__init__.py`, `domain/types.py`, `domain/enums.py`; Test `tests/unit/domain/test_types.py`; Modify `tests/unit/test_package.py` (domain must not import sqlalchemy or freqtrade).

**Interfaces — Produces:**
- `UtcDatetime` (annotated `datetime`: rejects naive, normalises to UTC), `Money`/`Price`/`Amount` (annotated `Decimal`, quoted strings or Decimal only, `Amount` ≥ 0), `Ratio` (Decimal 0–1), `Pair` (str matching `^[A-Z0-9]+/USDT$`), `Timeframe` (validated with `data.quality.timeframe_delta`).
- `class Record(BaseModel)`: frozen, `extra="forbid"`, fields `id: UUID = uuid4()`, `recorded_at: UtcDatetime`.
- Enums: `RegimeLabel` (TREND_UP, TREND_DOWN, RANGE, HIGH_VOLATILITY, LOW_VOLATILITY, BREAKOUT, STRESS, LOW_LIQUIDITY, UNCERTAIN), `StrategyStatus`, `RiskOutcome`, `OrderSide` (BUY, SELL), `OrderStatus` (OPEN, PARTIALLY_FILLED, FILLED, CANCELLED, REJECTED), `PositionStatus` (OPEN, CLOSED), `DataQualityStatus` = re-export of `data.quality.DataStatus`.

- [ ] Step 1: failing tests — naive datetime refused; non-UTC aware converted to UTC; `0.1` float refused for Money, `"0.1"` accepted; negative Amount refused; Ratio 1.01 refused; `BTC/USDT:USDT` and `btc/usdt` refused; `Record` is frozen (assignment raises) and forbids extra fields; package test fails if `domain` imports `sqlalchemy`.
- [ ] Step 2: run `uv run pytest tests/unit/domain -q` → FAIL (module missing).
- [ ] Step 3: implement.
- [ ] Step 4: run → PASS. Commit `feat(domain): primitives and enums`.

### Task 2: Market and versioning records

**Files:** Create `domain/market.py`, `domain/versions.py`; Test `tests/unit/domain/test_market.py`, `test_versions.py`.

**Interfaces — Consumes:** Task 1. **Produces** (all subclass `Record` unless noted):
- `TradingPair` (value model, not a Record): `pair`, `base`, `quote="USDT"`, `price_step`, `amount_step`, `min_notional` (Decimal > 0), `active: bool`.
- `Candle` (value model): `pair`, `timeframe`, `open_time`, `open/high/low/close: Price`, `volume: Amount`; validator: high ≥ max(open, close, low), low ≤ min(open, close), prices > 0. Not stored in the ledger.
- `MarketObservation`: `pair`, `timeframe`, `candle_open_time`, `quality: DataQualityStatus`, `detail: str`, `last_price: Price | None`, `spread_bps: Decimal | None`, `quote_volume_24h: Money | None`.
- `ConfigVersion`: `kind` (`risk` | `strategy` | `freqtrade`), `config_hash` (64 hex), `content: dict`. Classmethod `ConfigVersion.for_risk(cfg: RiskConfig, recorded_at)` uses the existing `config_hash`.
- `ModelVersion`: `name`, `version`, `kind` (`ruleset` | `ml`), `code_hash`, `trained_until: UtcDatetime | None`, `metrics: dict`.

- [ ] Step 1: failing tests — candle with high < close refused; `MarketObservation` keeps quality as enum and round-trips JSON; `ConfigVersion.for_risk(provisional)` hash equals `config_hash(provisional)`; hash not 64 hex refused.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(domain): market and version records`.

### Task 3: Intelligence and decision records

**Files:** Create `domain/intelligence.py`, `domain/decisions.py`; Test `tests/unit/domain/test_intelligence.py`, `test_decisions.py`.

**Interfaces — Produces:**
- `FeatureSnapshot`: `observation_id`, `pair`, `timeframe`, `as_of: UtcDatetime` (must equal the observation's candle close, checked by the ledger in Task 6), `features: dict[str, Decimal]`, `feature_set_version`.
- `RegimeClassification`: `feature_snapshot_id`, `model_version_id`, `label: RegimeLabel`, `confidence: Ratio`, `supporting: dict[str, Decimal]`, `valid_until: UtcDatetime`; property `abstained` = label is UNCERTAIN; validator: `valid_until > recorded_at`.
- `StrategyDefinition`: `strategy_key` (slug), `name`, `version` (semver), `category`, `description`, `supported_regimes: list[RegimeLabel]`, `timeframes`, `parameters: dict`, `code_hash`, `status: StrategyStatus`, `enabled: bool`, `config_version_id`. Function `transition(current: StrategyDefinition, to: StrategyStatus, at) -> StrategyDefinition` returns a new row; allowed: DRAFT→BACKTESTED→VALIDATED→SUSPENDED→(VALIDATED|RETIRED), any→RETIRED, anything else raises `InvalidTransition`. Function `revise(current, *, code_hash=..., parameters=...)` returns a new row with status DRAFT. Property `eligible` = VALIDATED and enabled.
- `StrategyEvaluation`: `strategy_definition_id`, `regime_id`, `pair`, `eligible: bool`, `score: Decimal`, `reasons: list[str]`.
- `Opportunity`: `evaluation_id`, `pair`, `rank: int ≥ 1`, `expected_edge_bps: Decimal`, `reasons`.
- `TradeProposal`: `opportunity_id`, `strategy_definition_id`, `pair`, `side=BUY` (long-only), `candle_open_time`, `entry_price: Price`, `stop_price: Price` (< entry), `proposed_notional: Money > 0`, `idempotency_key` = sha256 of `(strategy_key, strategy version, pair, timeframe, candle_open_time, side)` built by `TradeProposal.key_for(...)`.
- `RiskCheckResult` (value): `code`, `passed: bool`, `measured: Decimal | None`, `limit: Decimal | None`, `detail`.
- `RiskDecision`: `proposal_id`, `config_version_id`, `engine_version`, `outcome: RiskOutcome`, `checks: list[RiskCheckResult]`, `approved_notional: Money | None`, `inputs: dict`; validators: APPROVED ⇒ every check passed and `approved_notional` > 0; any other outcome ⇒ at least one failed check and `approved_notional` is None.

- [ ] Step 1: failing tests — confidence 1.5 refused; UNCERTAIN ⇒ `abstained`; every allowed and a sample of forbidden strategy transitions; `revise` resets to DRAFT and keeps the key; DRAFT not `eligible`; stop ≥ entry refused; same inputs ⇒ same idempotency key, different candle ⇒ different key; APPROVED with a failed check refused; REJECTED with no failed check refused.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(domain): intelligence and decision records`.

### Task 4: Portfolio and execution records

**Files:** Create `domain/portfolio.py`, `domain/execution.py`, `domain/events.py`; Test `tests/unit/domain/test_portfolio.py`, `test_execution.py`.

**Interfaces — Produces:**
- `PortfolioSnapshot`: `as_of`, `cash`, `positions_value`, `equity` (must equal cash + positions_value), `available_cash ≤ cash`, `realised_pnl`, `unrealised_pnl`, `fees_paid ≥ 0`, `peak_equity ≥ equity`, `day_start_equity`, `week_start_equity`, `open_positions: int ≥ 0`, `state_consistent: bool`.
- `Order`: `proposal_id: UUID | None` (None only for exits), `freqtrade_trade_id: int`, `freqtrade_order_id: str`, `pair`, `side`, `status: OrderStatus`, `price`, `amount`, `filled ≤ amount`; function `advance(current, status, filled, at) -> Order` (new row): allowed OPEN→PARTIALLY_FILLED→FILLED, OPEN/PARTIALLY_FILLED→CANCELLED, OPEN→REJECTED; terminal states final; `filled` never decreases.
- `Fill`: `order_id`, `price > 0`, `amount > 0`, `fee ≥ 0`, `fee_currency`, `filled_at`.
- `Position`: `freqtrade_trade_id`, `pair`, `status`, `entry_order_id`, `amount`, `avg_entry_price`, `stop_price`, `exit_price | None`, `realised_pnl | None`; CLOSED ⇒ exit_price and realised_pnl set; OPEN ⇒ both None.
- `PerformanceRecord`: `strategy_definition_id`, `period_start < period_end`, `trades ≥ 0`, `net_pnl`, `fees`, `max_drawdown: Ratio`, `metrics: dict`.
- `SystemEvent` (domain mirror of the existing table): `kind`, `payload`.

- [ ] Step 1: failing tests — equity mismatch refused; peak < equity refused; order FILLED→OPEN refused; `filled` decrease refused; filled > amount refused; CLOSED position without exit price refused.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(domain): portfolio and execution records`.

### Task 5: Ledger schema, migration and append-only enforcement

**Files:** Modify `persistence/models.py`; Create `persistence/migrations/versions/0002_ledger.py`; Test `tests/integration/test_ledger_schema.py`; Modify `persistence/db.py` (SQLite connections get `PRAGMA foreign_keys=ON`).

**Interfaces — Produces:** one table per Record type (`market_observations`, `config_versions`, `model_versions`, `feature_snapshots`, `regime_classifications`, `strategy_definitions`, `strategy_evaluations`, `opportunities`, `trade_proposals`, `risk_decisions`, `portfolio_snapshots`, `orders`, `fills`, `positions`, `performance_records`; `system_events` exists). Columns mirror the domain fields; Decimal columns `Numeric(38, 18)`; enums stored as strings with CHECK constraints; foreign keys for every `*_id` link; unique constraints: `trade_proposals.idempotency_key`, `config_versions(kind, config_hash)`, `model_versions(name, version)`. Constant `LEDGER_TABLES` lists them all. Migration creates BEFORE UPDATE and BEFORE DELETE triggers on every ledger table (including `system_events`) that raise `ledger is append-only`, with dialect-specific SQL for SQLite and PostgreSQL (a plpgsql function).

- [ ] Step 1: failing tests — after `run_migrations`, every name in `LEDGER_TABLES` exists; ORM metadata matches the migrated schema (Alembic `compare_metadata` is empty); raw `UPDATE` and `DELETE` on each table raise; inserting a row whose foreign key points nowhere raises `IntegrityError`; duplicate idempotency key raises; downgrade to base removes everything.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(persistence): append-only ledger schema`.

### Task 6: Ledger API

**Files:** Create `persistence/ledger.py`; Test `tests/integration/test_ledger.py`.

**Interfaces — Consumes:** Tasks 1–5. **Produces:** `class Ledger(engine)` with:
- `record(item: Record) -> Record` — inserts in its own transaction; for `TradeProposal`, an existing row with the same idempotency key is returned instead (no second row); for `FeatureSnapshot`, refuses `as_of` that differs from its observation's candle close (no look-ahead).
- `get(model: type[R], id: UUID) -> R | None`; `latest(model, **filters) -> R | None` (newest `recorded_at`, for versioned rows such as orders and strategy status).
- `lineage(decision_id: UUID) -> Lineage` — dataclass with the decision, proposal, opportunity, evaluation, strategy definition, regime, model version, feature snapshot, observation and config version; raises `LineageBroken(missing=...)` if any link is absent.
- `from_row` / `to_row` mapping in one place, so a round trip returns an equal domain object.

- [ ] Step 1: failing tests — every Record type round-trips unchanged (`record` then `get` == original); proposal recorded twice ⇒ one row and the same id returned; look-ahead feature snapshot refused; full lineage chain returned in order; lineage with a missing model version raises `LineageBroken`; `latest` returns the newest order state after `advance`.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(persistence): ledger API with lineage`.

### Task 7: PostgreSQL CI job and docs

**Files:** Modify `.github/workflows/ci.yml` (new `postgres` job: service `postgres:17` bound to the runner, runs `pytest tests/integration -m postgres` with `TEST_DATABASE_URL`), `tests/integration/conftest.py` (marker `postgres`; skips locally only when `TEST_DATABASE_URL` is unset, and the CI job fails if the output mentions "skipped", as the contract job does), `pyproject.toml` (marker), `tests/security/test_ci.py`; docs: `ARCHITECTURE.md` (status line, ledger rules), `MARKET_DATA_SPECIFICATION.md` (observation record), `STRATEGY_ENGINE_SPECIFICATION.md` (transition rules as implemented), `RISK_MANAGEMENT_SPECIFICATION.md` (decision record shape), `PROJECT_STATUS.md`, `CHANGELOG.md`, `OPEN_TECHNICAL_DECISIONS.md` (D-02 stays open; new entries for any choice made here).

- [ ] Step 1: failing tests — `test_ci.py` requires a `postgres` job that runs the `postgres` marker and fails on skips; schema and append-only tests from Task 5 and the round-trip test from Task 6 also run under the `postgres` marker.
- [ ] Step 2: run them against a local `postgres:17` container → GREEN.
- [ ] Step 3: update docs. Full suite on 3.12/3.13/3.14, ruff, mypy. Commit `ci: postgres ledger tests; docs for Phase 3`.

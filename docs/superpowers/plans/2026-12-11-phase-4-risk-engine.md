# Phase 4 — Deterministic Risk Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The independent, deterministic risk engine from `docs/RISK_MANAGEMENT_SPECIFICATION.md`. It sizes every proposal and returns APPROVED / REJECTED / DEFERRED / REQUIRES_REVIEW with every check listed. It has an emergency stop and a latched drawdown breaker that only the owner can reset, and it writes an audit record before the adapter acts. Wired into `ConductorStrategy`: Freqtrade can only enter what the engine approved, at no more than the approved size. Because no strategy produces proposals until Phase 5, the system still makes **zero trades**.

**Architecture:** `trading_system.risk` is pure (no database, network, Freqtrade or ML imports). It has one function, `evaluate(proposal, portfolio, market, context, config, now) -> RiskDecision`. That is the spec's interface plus a `RiskContext` holding the facts the spec's checks need: strategy, regime, allowlist, emergency stop, breaker latch, open trades, recent results and fundamental flags. `trading_system.risk.service.RiskGate` is the impure shell:
- builds the context from the ledger;
- calls `evaluate` inside a fail-closed guard;
- records the decision, plus any breaker trip, in the ledger before returning.

Emergency stop and breaker reset are owner commands that write `SystemEvent` rows (the ledger is append-only; the newest event wins).

**Tech Stack:** pydantic 2, Hypothesis (property tests for sizing), pytest-cov (100% branch coverage on `risk/`), Freqtrade 2026.11 contract tests.

**Spec:** `docs/RISK_MANAGEMENT_SPECIFICATION.md` (all sections), `docs/ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md` (adapter, fail-closed), `docs/SECURITY_SPECIFICATION.md` (emergency stop), `docs/AI_INTELLIGENCE_SPECIFICATION.md` (fundamental flags: block-only, UNKNOWN on a blocking category rejects), `docs/MARKET_DATA_SPECIFICATION.md` (data status, grace), `docs/IMPLEMENTATION_ROADMAP.md` (Phase 4; backlog 10–11).

## Global Constraints

- Existing limits stay exactly as they are in `config/risk/provisional.yaml`: 0.0025 / 0.01 / 0.025 / 0.05 / 0.25 / 0.50, max positions 1, wallet 100.
- New config keys, with values copied from the spec, all marked provisional:
  - `spread_limit: "0.0015"`;
  - `consecutive_loss_limit: 3`;
  - `consecutive_loss_cooldown_hours: 24`;
  - `round_trip_fee: "0.002"`;
  - `data_grace_seconds: 120`.
- `slippage_limit: "0.001"` (0.1%): **owner decision 2026-12-11**, provisional (the spec required the limit but set no value).
- Sizing: `notional = min(equity × risk_per_trade ÷ (stop_distance + round_trip_fee), max_allocation_per_asset × equity, max_total_exposure × equity − open notional, available_cash)`. Then round the amount **down** to the pair's amount step. If the result is below the pair's minimum notional, the decision is `REJECTED / BELOW_MIN_NOTIONAL`. The engine never rounds up.
- Outcome = the most severe failed check: REQUIRES_REVIEW > REJECTED > DEFERRED. Any exception or missing input gives `REJECTED / RISK_ENGINE_FAULT`.
- Exits and stop-losses are never blocked by the risk engine.
- No strategy, no entry signals and no live execution. No commit or push without owner approval.

## Review Focus

1. Any exception anywhere in sizing, checks, context building or ledger writing must produce "no entry", never an approval. (Tasks 3, 5, 6)
2. Sizing must never exceed any cap, never round up, and never approve below the exchange minimum. Covered by property tests over random equity, stops, prices and steps. (Task 2)
3. Freqtrade may change the stake between `custom_stake_amount` and `confirm_trade_entry`. The final amount × rate must be re-checked, and any increase over the approved notional is refused. (Task 6)
4. A tripped drawdown breaker or emergency stop must persist across restarts (it is read from the ledger) and clear only through the owner's logged command. (Tasks 4, 5)
5. A retried proposal for the same candle must not produce a second approval. (Task 5)

---

### Task 1: Risk config extension and check catalogue

**Files:** Modify `src/trading_system/config/risk.py`, `config/risk/provisional.yaml`, `tests/unit/config/test_risk_config.py`. Create `src/trading_system/risk/__init__.py` and `risk/checks.py`. Test `tests/unit/risk/test_checks.py`.

**Interfaces — Produces:**
- `RiskConfig` gains the new keys from the Global Constraints. They are quoted decimals or plain ints, as before. Ordering: `spread_limit ≤ 0.01`; `round_trip_fee < risk_per_trade × 10`.
- `class Severity(IntEnum)`: `DEFER = 1`, `REJECT = 2`, `REVIEW = 3`.
- `CHECKS: dict[str, Severity]` is the catalogue of check codes:
  - TRADING_MODE, EMERGENCY_STOP (REJECT);
  - DATA_STATUS, DATA_FRESH (DEFER);
  - ALLOWLIST, STRATEGY_ELIGIBLE, FUNDAMENTAL_BLOCK, REGIME_CONFIDENT, DUPLICATE_PROPOSAL, PAIR_ALREADY_OPEN, MAX_POSITIONS, PER_ASSET_CAP, TOTAL_EXPOSURE, DAILY_LOSS, WEEKLY_LOSS, CONSECUTIVE_LOSS_COOLDOWN, SPREAD, SLIPPAGE, PRECISION, MIN_NOTIONAL, AVAILABLE_BALANCE, CORRELATED_EXPOSURE, STATE_CONSISTENT (REJECT);
  - DRAWDOWN_BREAKER (REVIEW);
  - RISK_ENGINE_FAULT (REJECT).

- [ ] Step 1: failing tests:
  - the shipped YAML loads with the new values verbatim;
  - the old values are unchanged;
  - the config hash changes, and the test records the new hash;
  - a float or missing new key is refused;
  - every code in the spec's "Mandatory checks" appears in `CHECKS`.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(risk): config keys and check catalogue`.

### Task 2: Position sizing

**Files:** Create `risk/sizing.py`. Test `tests/unit/risk/test_sizing.py`.

**Interfaces — Produces:** `size_position(equity, available_cash, open_notional, entry_price, stop_price, pair: TradingPair, config) -> SizingResult`, a frozen value with:
- `notional: Decimal`, `amount: Decimal`;
- `binding: Literal["risk_budget", "per_asset_cap", "exposure_headroom", "available_cash"]`;
- `below_min_notional: bool`.

All maths is Decimal; the amount is floored to `pair.amount_step`.

- [ ] Step 1: failing tests:
  - the spec's table at 100 USDT: stops of 1/2/3/4% give 20.8/11.4/7.8/6.0 USDT before rounding, and 5% gives 4.8 → below minimum;
  - each binding constraint is hit in turn;
  - zero or negative headroom gives 0 and below minimum;
  - Hypothesis properties: notional ≤ every cap; amount is a whole multiple of the step; `amount × price ≤` the unrounded notional; the result never rises when equity falls or the stop widens.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(risk): position sizing`.

### Task 3: Pure evaluator

**Files:** Create `risk/engine.py` and `domain/risk_inputs.py`. Test `tests/unit/risk/test_engine.py`.

**Interfaces — Produces:**
- `MarketSnapshot` (value): `pair: TradingPair`, `timeframe`, `quality: DataQualityStatus`, `last_closed_candle_open`, `bid`, `ask`, `est_slippage: Ratio`, `fundamental_flags: dict[str, Literal["CLEAR", "BLOCK", "UNKNOWN"]]`.
- `RiskContext` (value):
  - `trading_mode`, `emergency_stop: bool`, `breaker_latched: bool`;
  - `allowlist: frozenset[str]`, `strategy: StrategyDefinition`, `regime: RegimeClassification`;
  - `open_trades: list[OpenTrade(pair, notional, strategy_key)]`, `existing_proposal_keys: frozenset[str]`;
  - `recent_results: list[ClosedResult(closed_at, pnl)]` (newest first), `correlations: dict[str, Decimal]`.
- `ENGINE_VERSION = "1.0.0"`.
- `evaluate(proposal, portfolio, market, context, config, config_version_id, now) -> RiskDecision`. All checks run. Approved notional = the sizing result. Daily and weekly P&L come from the `PortfolioSnapshot` day and week start equity. Drawdown = (peak − equity) ÷ peak.
  - Correlated exposure: reject if an open trade has correlation > 0.8 with the pair. Provisional. It cannot bind while max positions is 1.
  - Any exception inside → a decision with only `RISK_ENGINE_FAULT`.

- [ ] Step 1: failing tests:
  - a fully valid input gives APPROVED with every check passed and a notional equal to `size_position`;
  - one test per check code with a single failing input, asserting the code, the measured value and the limit, and the outcome severity;
  - several failures at once are all listed and the worst severity wins;
  - STALE data → DEFERRED; drawdown ≥ 5% → REQUIRES_REVIEW; latched breaker → REQUIRES_REVIEW;
  - fundamental UNKNOWN → REJECTED;
  - an exception injected via a monkeypatched check → REJECTED / RISK_ENGINE_FAULT;
  - the same inputs twice give equal decisions (apart from the new id).
- [ ] Step 2: `pytest --cov=trading_system.risk --cov-branch --cov-fail-under=100 tests/unit/risk` (coverage is enforced from this task on).
- [ ] Steps 3–4: implement, GREEN. Commit `feat(risk): deterministic evaluator`.

### Task 4: Emergency stop and breaker controls

**Files:** Create `risk/controls.py`; modify `src/trading_system/__main__.py`. Test `tests/integration/test_risk_controls.py`.

**Interfaces — Produces:**
- `emergency_stop_active(ledger) -> bool` and `breaker_latched(ledger) -> bool`. Both are read from the newest `SystemEvent` of kinds `risk.emergency_stop.set`/`.cleared` and `risk.breaker.tripped`/`.reset`.
- **Fail closed:** an unreadable ledger counts as stop active and breaker latched.
- CLI: `python -m trading_system risk emergency-stop on|off --reason TEXT`, `risk breaker-reset --reason TEXT`, `risk status`. A reason is required, and each command writes one event.

- [ ] Step 1: failing tests:
  - default clear;
  - set, then still set after a new `Ledger` instance (the restart case);
  - clear needs a reason;
  - a reset with no trip is refused;
  - a broken engine URL reports active/latched;
  - the CLI exit codes and JSON output.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(risk): emergency stop and breaker controls`.

### Task 5: RiskGate (context, audit, fail-closed)

**Files:** Create `risk/service.py`. Test `tests/integration/test_risk_gate.py`.

**Interfaces — Consumes:** Tasks 1–4 and the Phase 3 `Ledger`. **Produces:** `RiskGate(ledger, config, allowlist)`:
- `assess(proposal, portfolio, market, now) -> RiskDecision`:
  1. records the risk `ConfigVersion` once;
  2. builds the `RiskContext` from the ledger: emergency and breaker state, strategy via `latest`, regime via lineage, existing keys, open positions, recent results;
  3. evaluates;
  4. records a `risk.breaker.tripped` event when DRAWDOWN_BREAKER fails;
  5. records the decision, then returns it.

  If any step raises, it returns an unrecorded `REJECTED / RISK_ENGINE_FAULT` decision and logs `risk_gate_fault`. It never returns APPROVED unless the decision is stored.
- A second call with an already-decided proposal returns the stored decision, never a new approval.

- [ ] Step 1: failing tests:
  - an approved round trip is stored and its lineage complete;
  - a ledger write failure (monkeypatched) → REJECTED and nothing approved;
  - a missing strategy → FAULT;
  - a retry returns the same decision;
  - a breaker trip writes the event and the next proposal is REQUIRES_REVIEW until reset.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(risk): gate with audit and fail-closed`.

### Task 6: Adapter wiring in ConductorStrategy

**Files:** Modify `user_data/strategies/ConductorStrategy.py` and `integrations/freqtrade/`. Create `integrations/freqtrade/risk_bridge.py`. Test `tests/contract/test_risk_bridge_contract.py`.

**Interfaces — Produces:** `RiskBridge`.
- `stake(pair, candle_time, proposed_stake, min_stake, max_stake) -> float`: the approved notional for a pending APPROVED decision on this pair and candle, else 0.
- `confirm(pair, amount, rate, candle_time) -> bool`: True only if the stored decision is APPROVED and `amount × rate ≤ approved_notional × 1.0001` (rounding tolerance) and `≥ min_notional`.
- Both are wrapped in `fail_closed`.
- Proposals come from a `ProposalSource`, which returns none until Phase 5. Freqtrade's stake bump (`× 1.3` up to `min_stake`) is refused by the re-check.

- [ ] Step 1: failing contract tests on the real backtester:
  - no proposal → 0 trades;
  - an injected APPROVED decision for one candle → exactly that trade, at no more than the approved stake;
  - a stake that Freqtrade bumped above the approved notional → refused;
  - a bridge that raises → 0 trades;
  - the existing contract tests stay green.
- [ ] Steps 2–4: RED, implement, GREEN. Commit `feat(freqtrade): risk bridge`.

### Task 7: Docs and coverage gate

**Files:**
- Docs: `RISK_MANAGEMENT_SPECIFICATION.md` (implemented status; new keys; slippage value marked owner-approved or pending), `OPERATIONS_RUNBOOK.md` (emergency stop and breaker reset commands), `SECURITY_SPECIFICATION.md` (status rows), `PROJECT_STATUS.md`, `CHANGELOG.md`, `OPEN_TECHNICAL_DECISIONS.md` (D-12 note; correlation threshold; slippage).
- CI: `.github/workflows/ci.yml` gains a coverage step `--cov=trading_system.risk --cov-branch --cov-fail-under=100`.
- Test: `tests/security/test_ci.py`.

- [ ] Step 1: failing CI test for the coverage step.
- [ ] Step 2: docs.
- [ ] Step 3: full suite on 3.12/3.13/3.14 with Freqtrade and PostgreSQL; ruff and mypy. Commit `docs: Phase 4 risk engine`.

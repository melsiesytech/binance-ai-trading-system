# Multi-Agent Operations, Telemetry and Pre-Trade Integrity — Version 1.3

**Status:** Proposed integration specification. This document does not claim that the capabilities below are implemented. It extends the accepted single-Freqtrade-bot + Conductor architecture and must be implemented through reviewed, testable increments.

## 1. Purpose

Adopt three useful ideas from the reviewed multi-agent trading-dashboard concept:

1. Specialized agent responsibilities with explicit permission boundaries.
2. Live operational telemetry that explains every market observation, candidate, rejection, risk decision and simulated execution.
3. A pre-trade asset and market-integrity screen that can veto unsafe or uneconomic entries.

These are integrated as extensions to the existing system, not as a second trading engine or a separate wallet.

## 2. Immutable owner constraints

The following remain unchanged:

- Binance Spot only; no futures, margin, borrowing or leverage.
- One Freqtrade bot, one Conductor adapter, one wallet and at most one open trade.
- Minimum capital threshold to enable trading: 100 USDT equivalent. Below this threshold, the system must not start opening trades.
- Trading capital is the full current wallet equity/balance, not a fixed 100 USDT allocation. All percentage-based risk limits and position sizing are calculated from the actual current wallet equity, subject to the existing approved caps and available balance. If wallet equity changes, the risk budget changes proportionally; the 100 USDT threshold is only an eligibility floor, not a sizing cap.
- Dry-run only; no live exchange credentials or live order path.
- Risk per trade: 0.25% of equity.
- Daily loss limit: 0.75% of equity, subject to the existing signed risk configuration and owner-approved recalibration before any change.
- No forced trades; NO_TRADE is a valid and preferred outcome.
- AI/LLM components cannot approve, size or execute trades, alter risk configuration, or write executable strategy code into the trading process.
- Any future live strategy/configuration change requires explicit owner approval for the exact reviewed artifact.

If the currently signed risk configuration differs from an owner target, implementation must stop and raise a governance discrepancy. It must not silently rewrite signed configuration or evidence.

## 3. Integration principles

- Conductor remains the sole orchestrator of scheduled intelligence jobs and the sole route for proposals into the trading pipeline.
- Freqtrade remains the only execution framework.
- The deterministic Risk Engine remains the final authority on every entry.
- New agents are logical, permission-scoped workers. They do not require one always-running service per agent.
- The dashboard remains read-only. It cannot submit orders, change settings, approve experiments or control the bot.
- Research observations and research-universe discoveries never modify the trading allowlist.
- All decisions use closed candles and point-in-time data. Unknown, stale, contradictory or unverifiable blocking evidence fails closed for the affected candidate.
- No dashboard metric or agent narrative is treated as a verified financial fact unless derived from ledger, Freqtrade or validated research records.

## 4. Specialized agent responsibilities

Agents communicate through versioned, schema-validated messages. Each message carries `event_id`, `created_at` (UTC), `agent_id`, `agent_version`, `correlation_id`, `pair` when applicable, `source_record_ids`, `status`, `reason_codes` and `evidence_refs`.

### 4.1 Market Scanner

**Purpose:** Surface unusual activity in the existing research universe.

Inputs:
- Point-in-time market-data archive.
- Universe snapshot and its provenance.
- Public Binance ticker, bookTicker and depth observations where available.
- Existing market-state features.

Outputs:
- Candidate pair and observation window.
- Relative-volume and volatility observations.
- Spread and visible-depth observations.
- Data freshness/quality status.
- Reasons for flagging or rejecting the observation.

Rules:
- Scanner output is an observation, not a trade signal.
- It may not add a pair to the trading allowlist.
- A pair must independently pass existing universe, data-quality, strategy eligibility and risk checks.
- No trade is created solely because activity is unusual.

### 4.2 Asset & Market Integrity Agent

**Purpose:** Perform a pre-trade integrity assessment for a proposed pair.

Checks, where reliable point-in-time sources exist:
- Binance symbol/trading status and applicable exchange filters.
- Delisting, suspension, deposit/withdrawal or monitoring notices relevant to trading availability.
- Spread, order-book depth and estimated market impact for the proposed notional.
- Abnormal spread/depth deterioration and stale or inconsistent market data.
- Known security incidents, chain/project halts or material token events from attributable sources.
- Token supply/unlock or concentration information only when the source, timestamp and methodology are documented.

Output is a structured assessment:
- `PASS`, `BLOCK`, or `UNKNOWN`.
- Check identifier and ruleset version.
- Source and `known_at` timestamp.
- Evidence reference and reason code.
- Validity/expiry time.

Rules:
- This agent is block-only. It cannot create or improve a trade score.
- `BLOCK` prevents the candidate from proceeding.
- `UNKNOWN` on a configured mandatory check prevents the candidate from proceeding.
- Missing optional data is recorded as unavailable; it must not be represented as a pass.
- A security flag must be attributable to a source. LLM summaries are advisory evidence only and cannot independently declare an asset safe.
- Smart-contract rug-pull checks are not assumed to apply to every Binance-listed spot asset. Contract-specific checks are only applicable where the traded asset and reliable contract data support them.
- Integrity checks do not replace Binance exchange filters, spread/liquidity checks, the Risk Engine or owner-approved asset eligibility.

### 4.3 Position Sizer / Portfolio Analyst

**Purpose:** Produce a sizing proposal using the existing deterministic sizing implementation.

- Reads account equity, approved risk configuration, stop distance, fees, spread and slippage estimates.
- Reports proposed notional, quantity, risk at stop and minimum-notional/step-size constraints.
- Cannot relax the 0.25% per-trade risk target or other signed controls.
- Cannot override the Risk Engine.
- If minimum order size conflicts with the risk budget, returns `NO_TRADE`; it must not round the position upward beyond approved risk.

This role is an explanation and proposal layer. The existing deterministic sizing and Risk Engine remain authoritative.

### 4.4 Execution Monitor

**Purpose:** Observe Freqtrade paper execution and reconcile expected versus actual simulated fills.

- Reads Freqtrade dry-run state and append-only ledger records.
- Measures fill delay, spread at decision/fill, slippage estimate and order lifecycle.
- Detects duplicate, missing, late or inconsistent execution records.
- Does not call exchange order endpoints or submit/cancel orders independently.
- Any proposed execution change is a research hypothesis, not a runtime override.

### 4.5 Trade Journal Analyst

**Purpose:** Explain completed and rejected decisions from source records.

- Links candle, features, regime, candidate, integrity assessment, sizing proposal, RiskDecision, order/fill and P&L.
- Separates observed facts from model-generated interpretation.
- Records why a trade was taken, rejected, deferred or not selected.
- Analyses rejected signals as shadow observations without inventing hypothetical fills.

### 4.6 Research & Experiment Agent

**Purpose:** Use the existing research inbox, screener, experiment registry and validation gate to propose and test improvements.

- May propose changes to strategy hypotheses and new strategy families.
- May not edit the champion, active paper configuration, risk config or trading allowlist.
- Every candidate is versioned and tested against a fixed baseline with recorded trial count, data snapshot, fees and slippage.
- Only the existing governance and evidence process can change research/paper eligibility.
- Live promotion remains owner-controlled.

### 4.7 Conductor and Risk Guardian

Conductor schedules workers, validates message schemas, manages state and routes eligible proposals. It does not delegate final approval.

The Risk Engine remains a deterministic library/service boundary invoked for every entry. It checks immutable account/risk snapshots and returns the final decision. If the Risk Engine, integrity assessment, ledger write or required state cannot be verified, no new entry is permitted.

## 5. Pre-trade decision sequence

The proposed decision sequence is:

1. Closed-candle and point-in-time data validation.
2. Research-universe membership and existing trading-allowlist check.
3. Market Scanner observation (informational only).
4. Existing technical/fundamental assessment and regime classification.
5. Existing validated strategy eligibility and signal generation.
6. Asset & Market Integrity assessment (block-only).
7. Existing opportunity ranking and one-position portfolio selection.
8. Deterministic position sizing and transaction-cost checks.
9. Deterministic Risk Engine approval.
10. Freqtrade paper execution through the existing adapter.
11. Append-only ledger recording and dashboard event publication.

A rejection at any mandatory stage ends the entry path. Later agents cannot reverse an earlier rejection.

## 6. Dashboard: read-only live operations telemetry

Extend the existing local dashboard; do not create a second dashboard service or a trading control panel.

Required views:

### 6.1 Session summary
- Paper balance and equity from verified account/ledger records.
- Realized and unrealized P&L, clearly distinguished.
- Completed trades, wins/losses and sample size.
- Fees and estimated slippage.
- Current drawdown and risk-control state.
- Last data update and service health.

### 6.2 Agent activity
For each logical agent:
- Online/running/idle/failed/stale state (derived from heartbeat/job records).
- Last run and duration.
- Current task/correlation ID.
- Inputs read and output record IDs.
- Warnings, abstentions and failures.
- No fabricated progress percentage or simulated activity.

### 6.3 Decision flow
A chronological, traceable event stream:
`SCAN → DATA CHECK → REGIME → STRATEGY → INTEGRITY → RANK → SIZE → RISK → FREQTRADE → LEDGER`.

Every stage displays:
- Timestamp (UTC and user-local presentation).
- Pair and timeframe.
- Decision status.
- Reason codes and short explanation.
- Source record links/IDs.
- Strategy/config/ruleset versions.

### 6.4 Trade detail
- Entry/exit prices and quantities from execution records.
- Fees, spread and slippage estimate.
- Stop/target and realized result.
- Strategy version and signal evidence.
- Integrity assessment and risk decision.
- Full decision lineage.

### 6.5 Research activity
- Hypotheses created, experiments running/completed.
- Validation outcomes and rejected candidates.
- Champion/challenger comparison.
- Clearly labelled historical, paper, shadow and synthetic results.

### 6.6 Safety and system health
- Emergency stop and drawdown breaker state.
- Risk rejection counts and reasons.
- Data freshness and missing-data warnings.
- Freqtrade, database, Conductor and agent job health.
- Last successful backup and latest migration status.

Dashboard security:
- Keep the existing localhost-only, GET-only, read-only behaviour.
- No buttons or endpoints that create orders, cancel orders, change risk, change strategy state or approve promotion.
- Do not expose secrets, account identifiers or sensitive environment values.
- If remote access is ever proposed, require a separate security review and authentication decision first.

## 7. Event and persistence requirements

Reuse the existing append-only ledger and database conventions. Do not create a parallel database.

Add records/migrations only after reviewing current schema and naming conventions. Proposed logical record types:

| Record | Required fields |
|---|---|
| `agent_run` | agent, version, status, started/finished, correlation ID, error code |
| `market_scan_observation` | pair, observed_at, universe snapshot, feature values, data-quality state |
| `integrity_assessment` | pair, check/ruleset version, PASS/BLOCK/UNKNOWN, source refs, known_at, valid_until |
| `execution_observation` | trade/order ID, expected/observed fill, spread, slippage, observed_at |
| `decision_trace` | correlation ID, stage, status, reason codes, source record IDs |
| `dashboard_projection` | optional derived read model, source watermark, generated_at |

Requirements:
- Append-only source records; state changes are new events.
- Foreign keys or explicit source-record references for decision lineage.
- UTC timezone-aware timestamps.
- Decimal values for money, prices, quantities and ratios.
- Idempotency keys for repeated job/event delivery.
- Explicit `known_at` for external information to prevent look-ahead bias.
- Derived dashboard projections must be rebuildable from source records and never feed trading decisions.
- Agent output is untrusted input: validate schemas, lengths, enums and references before persistence.

## 8. Monitoring and operational safety

Initial alert conditions:
- Mandatory integrity check is BLOCK or UNKNOWN.
- Market data stale, missing or inconsistent.
- Spread/depth exceeds configured limits.
- Execution slippage exceeds the configured limit.
- Expected/actual order or ledger records fail reconciliation.
- Agent job exceeds timeout or repeatedly fails.
- Dashboard source watermark becomes stale.
- Risk rejection or breaker activation.

Alerts are send-only, consistent with existing Telegram policy. They cannot be used as a command channel.

No new trading action is taken to recover from an operational fault. The safe response is to abstain from new entries and preserve existing protective exit management.

## 9. Testing and acceptance criteria

### Agent contracts
- Schema validation and unknown-field handling.
- Permission tests proving agents cannot access order endpoints or mutate risk/allowlist/champion.
- Timeouts, retries, duplicate delivery and stale-result tests.
- LLM/prompt-injection content treated as untrusted data.

### Integrity screening
- PASS/BLOCK/UNKNOWN behaviour for each check.
- Missing/stale source tests.
- Delisting/suspension fixtures.
- Spread, depth and market-impact boundary tests.
- Source provenance and `known_at` tests.
- Prove that integrity output can only veto, never create or increase a score.

### Dashboard
- GET-only and localhost-only contract tests.
- Read-only database role/mount tests.
- No order, approval or configuration mutation routes.
- Reconciliation of displayed values to source ledger/Freqtrade records.
- Stale-data indicators and clear synthetic/shadow/paper labels.

### End-to-end
- A candidate blocked by integrity never reaches sizing or execution.
- A candidate passing integrity still must pass the Risk Engine.
- Risk rejection remains final.
- Missing agent, database or integrity service fails closed.
- One wallet and max one open trade remain enforced.
- Dry-run remains true; no exchange credentials or live order path are introduced.
- Existing tests, signed evidence rules and risk configuration remain unchanged unless separately approved.

## 10. Delivery sequence

1. **Audit and design mapping:** map each capability to existing modules; avoid duplicate agents/services.
2. **Agent contracts and event lineage:** implement schemas, permissions and append-only events.
3. **Pre-trade integrity screen:** extend existing fundamentals/data-quality checks with block-only exchange/market integrity assessments.
4. **Telemetry projection:** extend the existing read-only dashboard using ledger/Freqtrade/ops records.
5. **Conductor orchestration:** schedule scanner, integrity, execution-monitor and journal jobs with timeouts and fail-closed behaviour.
6. **Acceptance:** run unit, integration, security, contract and end-to-end dry-run tests; verify on the owner's machine with Binance public data.
7. **Owner review:** report measured outcomes and remaining gaps. This specification does not authorize live trading.

## 11. Explicit non-goals

- No DEX trading, new-token sniping or automatic contract interaction.
- No futures, margin, leverage, borrowing or withdrawals.
- No additional wallet, bot or concurrent position.
- No autonomous live strategy promotion.
- No autonomous risk-limit or allowlist changes.
- No LLM-generated real-time signals or executable code in the trading path.
- No claim that more agents, dashboard animation or more alerts improve profitability.
- No change to the current daily/per-trade risk policy through this document.

## 12. Definition of done

The integration is accepted only when the three ideas are operationally demonstrated:

1. Specialized, permission-bounded workers produce traceable and useful outputs.
2. The read-only dashboard displays real, reconciled system activity and reasons.
3. Pre-trade integrity checks block unsafe, illiquid, stale or unverifiable candidates without bypassing existing strategy and risk gates.

All existing financial constraints, Freqtrade integration decisions, signed evidence governance and owner-controlled live deployment remain intact.

# Risk Management Specification

## Authority

The deterministic risk engine is the final authority over every entry. AI models, strategies, the selection and portfolio modules, and LLMs cannot modify limits, disable checks, approve their own rejected proposals, override an emergency stop or submit orders. Limits are loaded from version-controlled config at startup, validated, hashed into a `ConfigVersion`, and are read-only at runtime.

## Architecture

- **Location:** `trading_system.risk`, a pure-Python module with no Freqtrade, network or ML imports.
- **Interface:** `evaluate(proposal: TradeProposal, snapshot: PortfolioSnapshot, market: MarketSnapshot, config: RiskConfig, now: datetime) -> RiskDecision`. Pure and deterministic: same inputs give the same output.
- **Outcomes:** `APPROVED`, `REJECTED`, `DEFERRED` (retry later, e.g. data refreshing), `REQUIRES_REVIEW` (owner action needed, e.g. breaker tripped). Only `APPROVED` lets `confirm_trade_entry` return `True`.
- **Ordering:** all checks run; the decision lists every failed check with its code, measured value and limit.
- **Fail closed:** any exception, timeout, missing input or config validation failure produces `REJECTED` with reason `RISK_ENGINE_FAULT`. The Freqtrade adapter also catches errors around the call ([ADR-0001](ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md)), because Freqtrade's own wrapper fails open.
- **Two-step use:** `custom_stake_amount` asks for a size; `confirm_trade_entry` re-evaluates the **final** amount × rate, since Freqtrade may round or bump the stake.
- **Audit:** every decision is written to the ledger with inputs, config hash and engine version before the adapter returns. The record (`RiskDecision`, Phase 3) holds the proposal ID, the `ConfigVersion` ID (with the risk-config hash), engine version, outcome, every check with code, pass/fail, measured value and limit, and `approved_notional`. The record itself refuses an `APPROVED` outcome with any failed check or without a notional, and any other outcome without a failed check.

## Implementation status (2026-12-11, Phase 4, uncommitted)

Verified fact (tests): implemented in `trading_system.risk` with 100% branch coverage enforced in CI.
- `risk/sizing.py` — position size as below; `risk/engine.py` — pure `evaluate(proposal, portfolio, market, context, config, config_version_id, now)`, engine version 1.0.0. `RiskContext` carries the facts the spec's checks need (strategy, regime, allowlist, emergency stop, breaker latch, open trades, recent results, fundamental flags).
- `risk/controls.py` — emergency stop and latched drawdown breaker as ledger `SystemEvent`s (`risk.emergency_stop.set|cleared`, `risk.breaker.tripped|reset`); state survives restarts; an unreadable ledger counts as stop set and breaker latched. Owner commands: `python -m trading_system risk status | emergency-stop on|off --reason … | breaker-reset --reason …`.
- `risk/service.py` — `RiskGate` builds the context from the ledger, records the decision (and any breaker trip) before returning; a retried proposal gets its stored decision; any failure returns an unrecorded `REJECTED / RISK_ENGINE_FAULT`.
- `integrations/freqtrade/risk_bridge.py` — `custom_stake_amount` returns the approved notional for the pair's signal candle; `confirm_trade_entry` re-checks the final amount × rate (≤ approved × 1.0001 and ≥ the pair minimum). Contract tests on the real backtester show Freqtrade's stake bump is refused. No component proposes trades until Phase 5, so the system still makes zero trades.

Implementation choices (recommendation, Claude Code; owner may revise): a loss limit stops at the limit (loss ≥ limit); a stale proposal (not on the last closed candle) and an expired regime classification are refused; the correlated-exposure threshold is 0.8 (provisional constant, not yet a config key; cannot bind at one position); the check code for the minimum is `MIN_NOTIONAL`. After the final review: a stored approval is re-checked against the emergency stop and breaker on every retry and revoked (new recorded decision) if either is set; approvals from the last candle without a filled position count as pending positions; `confirm_trade_entry` also refuses a fill rate more than the slippage limit above the sized entry price, so the stop distance cannot widen past the risk budget.

## Configured limits

Values are **simulation-only provisional defaults** unless marked as an owner decision. They must never change silently.

| Parameter | Value | Status | Calculation |
|---|---:|---|---|
| Max concurrent positions | **1** | **Owner decision 2026-12-11** (replaces provisional 2) | count of open + pending-entry trades |
| Risk budget per trade | 0.25% | Provisional | `equity × 0.0025` = max loss if stop is hit, incl. fees |
| Daily loss stop | 1.0% | Provisional | realised + unrealised P&L since 00:00 UTC ÷ equity at 00:00 UTC |
| Weekly loss stop | 2.5% | Provisional | same, from Monday 00:00 UTC |
| Drawdown breaker | 5.0% | Provisional | `(peak equity − current equity) ÷ peak equity`; trips to REQUIRES_REVIEW, manual reset only |
| Max allocation per asset | 25% | Provisional | position notional ÷ equity |
| Max total deployed exposure | 50% | Provisional | sum of open notionals ÷ equity |
| Minimum capital eligibility threshold | 100 USDT equivalent | Owner clarification 2026-12-25 | No new entries while current wallet equity is below this threshold; this is not a fixed wallet size or a cap on trading capital |
| Spread limit | 0.15% | Provisional | `(ask − bid) ÷ mid` |
| Slippage limit | 0.1% | **Owner decision 2026-12-11** (provisional value) | estimated slippage of the entry |
| Round-trip fee assumption | 0.2% | Provisional | added to the stop distance in sizing |
| Consecutive-loss cooldown | 3 losses → 24 h | Provisional | newest closed positions; pause from the last loss |
| Data grace | 120 s | Provisional | last closed candle may be one candle + grace old |

Position size: `notional = min(risk_budget ÷ (stop_distance + round_trip_fee), per_asset_cap × equity, exposure_headroom, available_balance)`, rounded **down** to the exchange step size. If the result is below the exchange minimum notional, the decision is `REJECTED / BELOW_MIN_NOTIONAL`. The engine never rounds up to reach the minimum.

### What these limits mean at 100 USDT

Risk per trade = 0.25 USDT. Round-trip fee assumption 0.2% (Binance base spot fee 0.1% per side; to be verified in Phase 2). Minimum notional assumed ~5 USDT (to be verified per pair in Phase 2).

| Stop distance | Size from risk budget | After 25% cap (25 USDT) | vs ~5 USDT minimum |
|---|---:|---:|---|
| 1% | 20.8 | 20.8 | OK |
| 2% | 11.4 | 11.4 | OK |
| 3% | 7.8 | 7.8 | OK |
| 4% | 6.0 | 6.0 | OK |
| 5% | 4.8 | 4.8 | **Rejected** |

Implications to calibrate in backtests (Phase 5):

1. Strategies whose stop plus fees exceeds about 5% cannot trade this account under the 0.25% risk rule (stop ≲ 4.8%).
2. With one position at a time, the 25% per-asset cap means at least 75% of the wallet is always idle and the 50% total-exposure cap can never bind. Expected returns scale down accordingly.
3. Daily stop 1.00 USDT ≈ 4 full-risk losses; weekly 2.50 USDT ≈ 10; drawdown breaker 5.00 USDT.
4. Fees take about 10% of the risk budget on a 2% stop.

These interactions are recorded as decision D-12 for owner review. No value changes without approval.

## Mandatory checks

Trading mode is `paper`; emergency stop clear; data status `OK` and last closed candle not older than one candle + grace; symbol on allowlist; strategy enabled and `PAPER` (or legacy `VALIDATED`); no active fundamental block flag for the pair or market (delisting, unlock window, security incident, macro event window); regime not abstained; no duplicate key (`pair + strategy_id + candle_time`) and no open trade on the pair; concurrent positions; per-asset and total exposure; daily and weekly loss; drawdown; consecutive-loss cooldown (provisional 3 losses → 24h pause); spread ≤ limit (provisional 0.15%); estimated slippage ≤ limit; quantity precision and min notional; available balance; correlated exposure (inactive while max positions = 1, but implemented).

## Fail-safe behaviour

On risk-engine error, stale data, inconsistent balances or uncertain order state: reject and alert. A tripped breaker blocks new entries until a logged manual reset. Exits and stop-losses are never blocked by the risk engine (`confirm_trade_exit` is not used to veto stops).

## Evaluation

Report maximum drawdown, expectancy, profit factor, Sharpe/Sortino, exposure, turnover, fees, slippage, win/loss distribution, rejected-proposal counts by reason, and out-of-sample performance. Never select on win rate or total return alone.

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact:** `FUNDAMENTAL_BLOCK` now receives real assessments (block-only; UNKNOWN blocks). `CORRELATED_EXPOSURE` now receives correlations via `RiskGate.assess(..., correlations=)`; an open trade without a value counts as 1.0. Engine thresholds unchanged.

## Kill switch (Phase 11)

- **Verified fact (code).** The governance kill switch is the existing emergency stop: `governance kill-switch on|off` writes the same `risk.emergency_stop.*` events as `risk emergency-stop`, which the risk engine already reads. While it is on there are no new entries and no promotion; suspension and retirement keep running.
- **Verified fact.** Phase 11 changes no risk limit and nothing in `trading_system.risk`'s checks or sizing. The only change the engine sees is which statuses are eligible: `PAPER` and legacy `VALIDATED`, when enabled.

# Risk Management Specification

## Authority
The deterministic risk engine is the final authority. AI models and strategies cannot modify limits, disable checks or submit orders directly.

## Initial simulation-only guardrails
These are conservative starting hypotheses for testing, not validated optimal settings or a promise of safety:
- Risk budget per trade: 0.25% of simulated equity.
- Daily loss stop: 1.0%.
- Weekly loss stop: 2.5%.
- Drawdown circuit breaker: 5.0%.
- Maximum concurrent positions: 2.
- Maximum allocation to one asset: 25%.
- Maximum total deployed exposure: 50%.
- No leverage, borrowing, Futures or Margin.

All values must be configurable, validated and versioned. Do not apply them to a live account without explicit review and approval.

## Mandatory checks before a proposed order
- Trading mode permits the action (paper only in current phase).
- Market data is fresh and complete.
- Symbol is on an explicit allowlist.
- Strategy is enabled, validated and compatible with the detected regime.
- Position and portfolio exposure limits remain satisfied.
- Daily/weekly loss and drawdown breakers have not triggered.
- Quantity, notional, precision, minimum order size and fee assumptions are valid.
- Slippage and liquidity constraints are satisfied.
- Duplicate/idempotency checks pass.

## Fail-safe behavior
On risk-engine error, stale data, inconsistent balances or uncertain order state: reject the proposal and alert. A circuit breaker blocks new entries until an explicit reset procedure is completed and logged.

## Evaluation
Report maximum drawdown, expectancy, profit factor, Sharpe/Sortino where appropriate, exposure, turnover, fees, slippage, win/loss distribution and out-of-sample performance. Never select a strategy on win rate alone.

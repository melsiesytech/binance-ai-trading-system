# System Architecture

## Design objective
Build an independently running, modular Spot trading platform. Claude Code assists with development; it is not the always-on runtime.

## Logical components
1. **Market data service** — exchange market data ingestion, normalization, timestamps, gap detection and storage.
2. **Feature pipeline** — indicators, volatility, liquidity, volume and market-structure features.
3. **Market regime classifier** — classifies conditions such as trend, range, high volatility and low liquidity; emits confidence and evidence.
4. **Strategy registry** — versioned, tested strategies with explicit supported regimes and parameter bounds.
5. **Strategy evaluator / selector** — ranks eligible strategies using out-of-sample evidence and regime fit. AI is advisory and cannot override hard constraints.
6. **Signal service** — creates structured, traceable trade proposals.
7. **Deterministic risk engine** — sole authority to approve or reject proposals against configured limits.
8. **Paper execution engine** — simulates fills, fees, slippage, partial fills and rejected orders.
9. **Portfolio ledger** — balances, positions, realized/unrealized P&L, fees and exposure.
10. **Backtesting engine** — point-in-time historical simulation with realistic costs and protection against look-ahead bias.
11. **Monitoring and operator interface** — health, decisions, positions, risk events, logs and emergency stop.
12. **Exchange adapter** — market-data integration initially; any future live adapter remains disabled until all gates are met.

## Mandatory order flow
Market data → features/regime → eligible strategy → signal proposal → deterministic risk check → paper execution → ledger and audit log.

No model or strategy may call an exchange order endpoint directly. Risk rejection must be final.

## Reliability and auditability
- Persist input data references, strategy version, parameters, signal rationale, risk decision and simulated execution.
- Use idempotent event/order identifiers.
- Handle stale data, missing candles, rate limits, network errors and clock drift safely.
- Fail closed: uncertain state means no new order.
- Provide process health checks, structured logs, metrics, restart recovery and an emergency stop.

## Initial implementation preference
Use a well-supported Python backend with typed interfaces, automated tests, configuration validation and a relational database. Choose concrete frameworks only after the repository audit and documented decision.

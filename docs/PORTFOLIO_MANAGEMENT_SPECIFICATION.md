# Portfolio Management Specification

**Status:** Proposed. Owner decisions: one wallet, one open trade at a time, paper wallet 100 USDT.

## Responsibilities

- Maintain a `PortfolioSnapshot` each candle: equity (cash + marked-to-market positions), available cash, open position, realised and unrealised P&L, fees paid, peak equity, daily/weekly P&L.
- Propose position size from the selected strategy's stop distance (formula in the [risk specification](RISK_MANAGEMENT_SPECIFICATION.md)). The risk engine has the final say.
- Compare competing opportunities. With one slot, this means choosing the top-ranked candidate and, optionally, refusing a new entry when the expected edge after costs is too small.
- Track turnover and fees as a share of P&L. Reject strategies whose edge is consumed by costs.
- Correlation: computed (rolling 30-day correlation of 1h returns, BTC-relative) and recorded even while only one position is allowed, so the code is ready if the limit is raised.

## Source of truth

Freqtrade's trade DB is the source of truth for orders and trades. The ledger reconciles against it each loop; a mismatch sets `STATE_INCONSISTENT`, which the risk engine treats as a hard reject until resolved.

## Not in scope now

Rebalancing, multi-position optimisation (mean-variance, risk parity) and cash yield. These stay open until the owner raises the position limit.

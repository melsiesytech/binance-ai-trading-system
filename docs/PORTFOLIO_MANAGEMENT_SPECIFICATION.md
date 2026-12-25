# Portfolio Management Specification

**Status:** Proposed. Owner decisions: one wallet, one open trade at a time, minimum 100 USDT-equivalent wallet equity to enable trading; the full actual wallet equity is trading capital and the basis for percentage-based sizing/risk (not a fixed 100 USDT wallet).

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

## Implementation status (Phase 5, 2026-12-11)

- **Verified fact:** `trading_system.portfolio.snapshot.build_snapshot` computes equity (cash + marked positions), realised and unrealised P&L, fees, and day (00:00 UTC) and week (Monday 00:00 UTC) start equity. Within a period the start value is carried; on crossing a boundary it is the last equity seen before it (snapshots are taken every candle, so the error is at most one candle). The first snapshot backs out the period's realised P&L and the unrealised P&L of positions opened in it.
- **Verified fact:** peak equity is the highest equity since the latest breaker reset; the reset stores the then-current equity as the new peak (owner decision D-27).
- **Verified fact:** fills are mirrored from Freqtrade into the ledger (orders, fills, positions). When the ledger's open positions differ from Freqtrade's open trades the snapshot is marked inconsistent and the risk engine stops new entries.
- **Recommendation (Claude Code call):** `available_cash` = free cash, because Freqtrade reserves a stake only after the gate approves.

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact:** `portfolio.correlation` computes the 30-day correlation of 1h log returns between the proposal pair and every other allowlisted pair at decision time. The risk gate treats an open trade without a value as fully correlated (fail closed). It cannot bind while one position is allowed (D-25, D-35).
- **Verified fact:** `portfolio.capital` / `evaluate capital` reports average deployed and idle share, the most the limits can deploy (one position × 25% = 25%), and sizing rejections. It only recommends; limits are owner decisions (D-12).

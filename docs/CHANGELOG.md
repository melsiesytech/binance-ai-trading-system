# Changelog

## 2026-12-11 — Phase 0 audit and architecture (uncommitted)
- Added ADR-0001 (Freqtrade integration model A, accepted by owner).
- Added Freqtrade integration assessment, technology stack, AI intelligence, strategy engine, market data, portfolio management, backtesting and validation specs, repository audit report, CLAUDE.md.
- Rewrote architecture for the Freqtrade direction. Removed the home-built backtester and paper execution engine, because Freqtrade provides them.
- Risk spec: max concurrent positions 1 (owner); paper wallet 100 USDT (owner); added sizing formula, fail-closed adapter requirements and limit interaction analysis. Other limits unchanged.
- Roadmap replaced with Phases 0–8 and a prioritised backlog; decision register extended to D-17.
- Added fundamental and context analysis (owner decision): new module, block-only first, decision D-18.
- Security spec: Freqtrade-specific boundaries and threat model.

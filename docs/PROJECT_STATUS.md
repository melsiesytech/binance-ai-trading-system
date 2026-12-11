# Project Status

**Status:** Phase 0 deliverables drafted 2026-12-11, awaiting owner review. **Repository:** melsiesytech/binance-ai-trading-system (private, `main`). No code yet. Changes are uncommitted.

## Owner decisions
- Integration model: ADR-0001 option A (single Freqtrade bot + conductor adapter).
- One wallet, one open trade at a time.
- Paper wallet 100 USDT. Goal: slow, steady, capital-preserving growth.
- Technical choices delegated to Claude Code, to be recorded as recommendations.

## Verified (2026-12-11)
- Freqtrade 2026.11 is the latest release; requires Python ≥ 3.12.
- Strategy callbacks used by the design run in backtesting; Freqtrade's callback wrapper fails open (see assessment).
- Binance publishes an Agent OS / MCP server whose documented flow requires user confirmation per trade (from the earlier audit; not re-checked).

## Not verified
- Legal eligibility in Egypt and Binance account eligibility (blocking for live).
- Binance minimum notional and fees for the chosen pairs (Phase 2).
- Any strategy performance.

## Current constraints
Development, backtesting and dry-run only. No API keys, no live orders, Spot only.

## Next milestone
Owner reviews the architecture and Freqtrade assessment, then approves Phase 1.

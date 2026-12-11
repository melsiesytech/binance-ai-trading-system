# Project Status

**Status:** Phase 0 approved 2026-12-11. Phase 1 (engineering foundation) implemented on branch `feat/phase-1-foundation`, awaiting owner review. No trading logic exists. **Repository:** melsiesytech/binance-ai-trading-system (private).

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

## Phase 1 (verified 2026-12-11)
- 115 automated tests pass on Python 3.12 and 3.13; ruff and mypy clean; `pip-audit`: no known vulnerabilities.
- Safety flags enforced at startup; provisional risk config validated and hashed; secret-redacting JSON logs; SQLite/PostgreSQL engine with Alembic baseline; `python -m trading_system health`.
- `docker compose config` validated. **Not verified:** building the Docker image (no Docker daemon in the development sandbox) and the CI run on GitHub.

## Next milestone
Owner reviews Phase 1; then Phase 2 (Freqtrade dry-run foundation).

# Implementation Roadmap and Backlog

**Status:** Proposed (2026-12-11). Each phase ends with a report and owner review. Nothing here authorises live trading.

| Phase | Goal | Exit criteria |
|---|---|---|
| 0 | Audit and architecture | Deliverables reviewed; ADR-0001 accepted ✅ |
| 1 | Engineering foundation | `uv` env, pyproject, ruff/mypy/pytest green in CI, config validation, structured logging, Alembic baseline, Docker image on Freqtrade 2026.11 |
| 2 | Freqtrade foundation | Dry-run config (spot, no keys, max_open_trades 1); configurable paper starting balance mirrors the owner's intended test capital. Trading eligibility requires wallet equity ≥ 100 USDT equivalent; position sizing uses full current equity, not a fixed 100 USDT cap. Static allowlist, data download, a no-op `ConductorStrategy` loads, a backtest runs, dry-run starts on owner's machine |
| 3 | Domain and ledger | Pydantic models + SQLAlchemy tables + migrations for the core models; integrity tests |
| 4 | Risk engine | All checks, sizing, breakers, emergency stop, audit; 100% branch coverage on `risk/`; fail-closed adapter tests |
| 5 | First end-to-end simulation | Data quality → features → rule regime → 3 baseline strategies → selection → ranking → risk → dry-run → ledger; first full validation report |
| 6 | Intelligence foundation (owner roadmap: regime detection, opportunity ranking, strategy selection, portfolio intelligence) | Fundamentals module (block-only flags: delisting, unlocks, macro windows) with point-in-time storage; regime evaluation, registry promotion workflow, ranking calibration; ML only if it beats rules walk-forward |
| 7 | Continuous paper operation | Supervised service, restart recovery, alerts (Telegram), backups, daily report, drift pause, 8-week dry-run (the run starts after the owner promotes a strategy) |
| 8 | Live-readiness assessment | Only after D-09/D-10 resolved and separate owner approval |

## Prioritised backlog (Phases 1–4)

| # | Item | Depends on | Acceptance |
|---|---|---|---|
| 1 | `pyproject.toml`, `uv.lock`, src layout, ruff, mypy, pytest | — | `uv run pytest` and lint pass in CI |
| 2 | Safety config model (`TRADING_MODE`, `LIVE_TRADING_ENABLED`…) with validators that reject any live/margin/futures setting | 1 | Tests prove unsafe values fail startup |
| 3 | structlog JSON logging with secret redaction | 1 | Test: a fake key never appears in output |
| 4 | Dockerfile on `freqtradeorg/freqtrade:2026.11`, compose with Postgres, no public ports | 1 | `docker compose config` valid; ports bound to 127.0.0.1 |
| 5 | GitHub Actions CI | 1 | Green on PR |
| 6 | Freqtrade dry-run + backtest configs; startup guard (no keys, dry_run true, spot, force entry off) | 4 | Guard tests; Freqtrade `show-config` succeeds |
| 7 | No-op `ConductorStrategy` + adapter contract tests (callbacks called in backtest; exceptions → no entry) | 6 | Contract suite passes against 2026.11 |
| 8 | Data download script + data-quality checker | 6 | Gap/duplicate/stale tests; report on real data (owner machine) |
| 9 | Domain models + ledger schema + Alembic | 1 | Round-trip and FK integrity tests |
| 10 | Risk config + engine + sizing + breakers + emergency stop | 9 | Normal/boundary/failure tests; property tests on sizing |
| 11 | Wire risk engine into adapter; re-check final notional | 7, 10 | Injected faults never produce an entry |
| 12 | Baseline strategy specs written (docs before code) | — | Owner reads specs |

## Testing strategy

Unit tests per module; property tests for risk maths; contract tests pinning Freqtrade behaviour; integration test of the full simulated flow on a fixed historical fixture; regression snapshots of key calculations; security tests (no secrets in logs, unsafe config rejected, force-entry disabled, API bound to localhost). A component is complete only when its acceptance tests pass.


## Version 1.3 — Multi-agent operations, telemetry and pre-trade integrity

See [Multi-Agent Operations Specification](MULTI_AGENT_OPERATIONS_SPECIFICATION.md). This work is an extension to existing modules, not a parallel trading system.

| Work item | Scope | Exit criteria |
|---|---|---|
| 1.3.1 | Audit current agent, fundamentals, monitoring, dashboard and ledger capabilities | File/module mapping; no duplicate service or database |
| 1.3.2 | Agent message contracts and permission boundaries | Schema, idempotency, timeout and forbidden-action tests pass |
| 1.3.3 | Block-only pre-trade integrity assessment | PASS/BLOCK/UNKNOWN, provenance, known_at and fail-closed tests pass; cannot increase score |
| 1.3.4 | Read-only operational telemetry | Dashboard values reconcile to ledger/Freqtrade; GET-only, localhost-only and read-only tests pass |
| 1.3.5 | Conductor orchestration | Agent failures/timeouts cannot create entries; existing Risk Engine remains final |
| 1.3.6 | End-to-end acceptance | Existing suite plus new security/contract/integration tests pass; owner-machine public-data dry-run verified |

Version 1.3 does not authorize live trading or change signed risk/evidence configuration.

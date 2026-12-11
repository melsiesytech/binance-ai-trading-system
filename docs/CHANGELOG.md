# Changelog

## 2026-12-11 — Phase 1 review findings (uncommitted, branch feat/phase-1-foundation)
- CI: Docker image build + smoke test on linux/amd64 and linux/arm64; Python matrix 3.12/3.13/3.14 (3.14 = runtime in the Freqtrade image). Added `.python-version`, `scripts/docker_smoke.sh`, `tests/security/test_ci.py`.
- README: safety-flag behaviour described as implemented (missing → safe default, D-20).
- ADR-0001 revised: adapter catches `Exception`, not `BaseException`; shutdown signals propagate. Safeguards marked as not yet implemented.
- Security spec, architecture and project status now separate implemented controls from future requirements.
- No change to owner decisions, risk limits, scope or objectives.

## 2026-12-11 — Phase 1 engineering foundation (branch feat/phase-1-foundation)
- Python package `trading_system` (uv, src layout, ruff, mypy, pytest).
- Paper-only safety settings enforced at startup (strict parsing; ambiguous values refused).
- Provisional risk config in `config/risk/provisional.yaml`, validated (bounds, ordering, no floats, no unknown keys), frozen and hashed. Values unchanged from the risk specification.
- Structured JSON logging with secret redaction (keys, URLs, key=value text, tracebacks).
- SQLAlchemy engine, Alembic baseline (`system_events`), health check CLI.
- Dockerfile on `freqtradeorg/freqtrade:2026.11` (Freqtrade deps frozen as constraints); compose with Postgres bound to 127.0.0.1.
- GitHub Actions CI on Python 3.12 and 3.13.
- `.env.example` moved to the repo root; `.gitignore` keeps `data/.gitkeep` and `logs/.gitkeep`.
- Migrations live in `src/trading_system/persistence/migrations` so they ship with the package.

## 2026-12-11 — Phase 0 audit and architecture (uncommitted)
- Added ADR-0001 (Freqtrade integration model A, accepted by owner).
- Added Freqtrade integration assessment, technology stack, AI intelligence, strategy engine, market data, portfolio management, backtesting and validation specs, repository audit report, CLAUDE.md.
- Rewrote architecture for the Freqtrade direction. Removed the home-built backtester and paper execution engine, because Freqtrade provides them.
- Risk spec: max concurrent positions 1 (owner); paper wallet 100 USDT (owner); added sizing formula, fail-closed adapter requirements and limit interaction analysis. Other limits unchanged.
- Roadmap replaced with Phases 0–8 and a prioritised backlog; decision register extended to D-17.
- Added fundamental and context analysis (owner decision): new module, block-only first, decision D-18.
- Security spec: Freqtrade-specific boundaries and threat model.

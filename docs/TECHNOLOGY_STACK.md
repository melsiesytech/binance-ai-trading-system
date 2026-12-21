# Technology Stack

**Status:** Recommendation (Claude Code, 2026-12-11). Owner delegated technical calls; items marked *open* are in the [decision register](OPEN_TECHNICAL_DECISIONS.md).

| Area | Choice | Why |
|---|---|---|
| Language | Runtime: Python **3.14** (the version inside `freqtradeorg/freqtrade:2026.11`, verified 3.14.10 on amd64 and arm64). Supported and tested in CI: 3.12, 3.13, 3.14. Local dev default: `.python-version` = 3.14. | Freqtrade 2026.11 requires ≥ 3.12; the image decides the runtime. |
| Trading framework | Freqtrade **2026.11**, exact pin | [ADR-0001](ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md). |
| Runtime packaging | Docker, based on `freqtradeorg/freqtrade:2026.11`. Two images (Phase 10, D-67): the trading image (`Dockerfile`, no research code, no DuckDB) and the research image (`Dockerfile.research`, `research` extra and `git` for the hypothesis inbox) | Ships TA-Lib and matching deps; reproducible; the trading image stays small in scope. |
| Dependency management | `uv` with lockfile for our package | Fast, reproducible; works with pyproject. |
| Validation and config | pydantic v2 + pydantic-settings; YAML for risk/strategy config | Already a Freqtrade dependency. |
| Persistence | SQLAlchemy 2 + Alembic | Already a Freqtrade dependency; migrations. |
| Database | PostgreSQL 17 for runtime (Freqtrade DB + ledger DB); SQLite in-memory for unit tests | Durable ledger for 24/7 operation; *open*: could start on SQLite. |
| API (later) | FastAPI, read-only, localhost/VPN only | Already a Freqtrade dependency. |
| Data/maths | pandas 3, numpy 2, TA-Lib via Freqtrade | No new indicator libraries. |
| Research data (Phase 9) | `duckdb` (>=1.4,<2; since Phase 10 only in the optional extra `research`, installed with `uv sync --extra research`) over Parquet files (pyarrow); `websockets` (>=13,<18, sync client) for the public capture stream | Embedded, no server; point-in-time views by `known_at`. Recommendation (plan's call); public market data only, no keys. |
| ML (Phase 6+) | scikit-learn first; LightGBM/XGBoost only if walk-forward results justify | Via the `freqai` extra if used through FreqAI. |
| Tests | pytest, hypothesis (risk maths), pytest-cov | |
| Lint/format/types | ruff, mypy (strict on `risk/`, `core/`, `portfolio/`) | |
| Logging | structlog JSON, secret redaction filter | |
| CI | GitHub Actions: ruff, mypy, pytest on 3.12/3.13/3.14, `pip-audit`; Docker build + smoke test on linux/amd64 and linux/arm64 (QEMU) | |
| Not now | Redis, message queues, microservices, Kubernetes | No demonstrated need. |

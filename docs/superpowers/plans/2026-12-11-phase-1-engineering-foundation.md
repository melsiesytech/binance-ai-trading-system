# Phase 1 — Engineering Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reproducible Python project with enforced safety configuration, validated risk config, secret-safe logging, a migrated database, a health check, a Docker setup bound to localhost, and green CI. No trading logic.

**Architecture:** Our package `trading_system` (src layout) never imports Freqtrade ([ADR-0001](../../ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md)). Freqtrade arrives through the Docker base image in Phase 2. All config is pydantic v2, validated at startup, and fails closed.

**Tech Stack:** Python 3.12, uv, pydantic 2 + pydantic-settings, PyYAML, structlog, SQLAlchemy 2, Alembic, psycopg 3, pytest, hypothesis, ruff, mypy, GitHub Actions, Docker (`freqtradeorg/freqtrade:2026.11`), PostgreSQL 17.

**Spec:** `docs/IMPLEMENTATION_ROADMAP.md` (backlog 1–5), `docs/TECHNOLOGY_STACK.md`, `docs/RISK_MANAGEMENT_SPECIFICATION.md`, `docs/SECURITY_SPECIFICATION.md`, `docs/REPOSITORY_AUDIT_REPORT.md` (findings 3–4).

## Global Constraints

- `requires-python = ">=3.12"`; CI runs 3.12 and 3.13.
- Library floors compatible with Freqtrade 2026.11: `pydantic>=2.2`, `SQLAlchemy>=2.0.6`.
- `trading_system` must not import `freqtrade`, `ccxt` or any network client.
- Safety defaults, verbatim: `TRADING_MODE=paper`, `LIVE_TRADING_ENABLED=false`, `LIVE_EXECUTION_IMPLEMENTED=false`, `ALLOW_WITHDRAWALS=false`, `ALLOW_MARGIN=false`, `ALLOW_FUTURES=false`.
- Risk values, verbatim: per-trade risk 0.0025, daily loss 0.01, weekly loss 0.025, drawdown 0.05, max concurrent positions **1**, per-asset 0.25, total exposure 0.50, paper wallet 100 USDT.
- Every published Docker port binds to `127.0.0.1`.
- No commit or push without the owner's approval. Commit steps below mean local commits on the working branch; pushing waits for approval.

## Review Focus

1. Loose boolean strings in the environment (`"False "`, `"0"`, `"no"`, `"FALSE"`, `"true"`) must parse strictly; anything that isn't exactly false-like for a safety flag is unsafe → startup refused. (Task 2)
2. A `.env` file or real environment variable that sets an unsafe value must win over defaults and be refused, not silently ignored. (Task 2)
3. A risk YAML missing a key, or with an extra unknown key, must be rejected, never filled with a default. (Task 3)
4. Secrets inside nested structures, exception messages and `DATABASE_URL` passwords must not reach log output. (Task 4)
5. Health check against an unreachable or unmigrated database must report unhealthy, not raise or report healthy. (Task 5)

---

### Task 1: Project skeleton and repository hygiene

**Files:**
- Create: `pyproject.toml`, `src/trading_system/__init__.py`, `tests/unit/test_package.py`, `data/.gitkeep`, `logs/.gitkeep`
- Move: `config/.env.example` → `.env.example`
- Modify: `.gitignore` (replace `data/` and `logs/` with `data/*`, `!data/.gitkeep`, `logs/*`, `!logs/.gitkeep`), `README.md` (path of `.env.example`)

**Interfaces:**
- Produces: `trading_system.__version__: str = "0.1.0"`; dev commands `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_package.py`
  - `test_version()` asserts `trading_system.__version__ == "0.1.0"`.
  - `test_no_freqtrade_import()` walks every `.py` under `src/trading_system` with `ast` and asserts no `import`/`from` of `freqtrade` or `ccxt`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/test_package.py -v` → FAIL (package missing).
- [ ] **Step 3: Write `pyproject.toml`**: hatchling build, src layout, dependencies `pydantic>=2.2`, `pydantic-settings>=2.4`, `pyyaml>=6`, `structlog>=24`, `sqlalchemy>=2.0.6`, `alembic>=1.13`, `psycopg[binary]>=3.2`; dev group `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`, `types-PyYAML`, `pip-audit`. Ruff: line length 100, rules `E,F,I,B,UP,S,SIM`, `S101` ignored in `tests/`. Mypy: `strict = true` for `trading_system.config.*`, `trading_system.core.*`. Pytest: `testpaths = ["tests"]`, `--strict-markers`.
- [ ] **Step 4: Create** `src/trading_system/__init__.py`, run `uv lock`, then `uv run pytest -v` → PASS; `uv run ruff check . && uv run mypy src` → clean.
- [ ] **Step 5: Apply the hygiene edits** (move `.env.example`, `.gitignore`, `.gitkeep` files) and confirm `git status` shows `data/.gitkeep` and `logs/.gitkeep` as addable.
- [ ] **Step 6: Commit** `chore: project skeleton, uv lockfile and repo hygiene`.

### Task 2: Safety settings enforced at startup

**Files:**
- Create: `src/trading_system/config/__init__.py`, `src/trading_system/config/safety.py`, `tests/unit/config/test_safety.py`

**Interfaces:**
- Produces:
  - `class UnsafeConfigurationError(RuntimeError)`
  - `class SafetySettings(BaseSettings)` (frozen): `trading_mode: Literal["paper"]`, `live_trading_enabled: Literal[False]`, `live_execution_implemented: Literal[False]`, `allow_withdrawals: Literal[False]`, `allow_margin: Literal[False]`, `allow_futures: Literal[False]`
  - `def load_safety_settings(env: Mapping[str, str] | None = None, env_file: Path | None = None) -> SafetySettings` — reads `os.environ` when `env` is None; raises `UnsafeConfigurationError` listing every offending variable.

- [ ] **Step 1: Write the failing tests**
  - `test_defaults_are_safe()`: `load_safety_settings({})` → `trading_mode == "paper"` and all flags `False`.
  - `test_live_mode_refused()`: `{"TRADING_MODE": "live"}` → raises, message contains `TRADING_MODE`.
  - `@pytest.mark.parametrize("flag", [...all five flags...])` × `@pytest.mark.parametrize("value", ["true", "1", "yes", "True", "on"])` `test_unsafe_flag_refused` → raises, message contains the flag name.
  - `@pytest.mark.parametrize("value", ["false", "False", "FALSE", "0"])` `test_false_spellings_accepted`.
  - `@pytest.mark.parametrize("value", ["False ", "no", "", "maybe"])` `test_ambiguous_values_refused` → raises (Review Focus 1).
  - `test_env_file_unsafe_value_refused(tmp_path)`: `.env` containing `ALLOW_FUTURES=true` → raises (Review Focus 2).
  - `test_multiple_offenders_all_listed()`: two unsafe flags → both names in the message.
- [ ] **Step 2: Run** `uv run pytest tests/unit/config/test_safety.py -v` → FAIL.
- [ ] **Step 3: Implement** in `safety.py`. Use a `field_validator(mode="before")` that accepts only the exact strings `false/False/FALSE/0` or `bool False`; wrap pydantic's `ValidationError` into `UnsafeConfigurationError`.
- [ ] **Step 4: Run** the tests → PASS; mypy clean.
- [ ] **Step 5: Commit** `feat(config): enforce paper-only safety settings at startup`.

### Task 3: Application settings and provisional risk config

**Files:**
- Create: `src/trading_system/config/settings.py`, `src/trading_system/config/risk.py`, `config/risk/provisional.yaml`, `tests/unit/config/test_settings.py`, `tests/unit/config/test_risk_config.py`

**Interfaces:**
- Consumes: `load_safety_settings` (Task 2).
- Produces:
  - `class AppSettings(BaseSettings)`: `app_env: Literal["development","test","production"]`, `log_level: Literal["DEBUG","INFO","WARNING","ERROR"]`, `database_url: SecretStr`, `safety: SafetySettings`
  - `def load_app_settings(env: Mapping[str, str] | None = None) -> AppSettings` (calls `load_safety_settings` first)
  - `class RiskConfig(BaseModel)` (frozen, `extra="forbid"`): `risk_per_trade`, `daily_loss_limit`, `weekly_loss_limit`, `max_drawdown`, `max_allocation_per_asset`, `max_total_exposure` (all `Decimal`), `max_concurrent_positions: int`, `paper_wallet_usdt: Decimal`, `status: Literal["provisional","approved"]`
  - `def load_risk_config(path: Path) -> RiskConfig`; `def config_hash(cfg: RiskConfig) -> str` (sha256 of canonical JSON, sorted keys)

- [ ] **Step 1: Write the failing tests**
  - `test_provisional_values_verbatim()`: loading `config/risk/provisional.yaml` gives exactly `Decimal("0.0025")`, `Decimal("0.01")`, `Decimal("0.025")`, `Decimal("0.05")`, `Decimal("0.25")`, `Decimal("0.50")`, `1`, `Decimal("100")`, status `"provisional"`.
  - `test_missing_key_rejected(tmp_path)` and `test_unknown_key_rejected(tmp_path)` (Review Focus 3).
  - `test_fractions_bounded()`: parametrize each fraction with `0`, `-0.01`, `1.01` → `ValidationError`.
  - `test_limit_ordering()`: `daily_loss_limit > weekly_loss_limit` rejected; `weekly_loss_limit > max_drawdown` rejected; `max_allocation_per_asset > max_total_exposure` rejected.
  - `test_max_positions_at_least_one()`: `0` rejected.
  - `test_hash_stable_and_sensitive()`: same file → same hash; changing one value → different hash.
  - `test_app_settings_refuses_unsafe()`: `{"ALLOW_MARGIN": "true"}` → `UnsafeConfigurationError`.
  - `test_database_url_not_in_repr()`: `repr(load_app_settings({"DATABASE_URL": "postgresql://u:hunter2@h/db"}))` does not contain `hunter2`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**, and write `provisional.yaml` with a header comment: "Simulation-only provisional values. max_concurrent_positions=1 is an owner decision (2026-12-11). Changes require owner approval."
- [ ] **Step 4: Run** → PASS; mypy clean.
- [ ] **Step 5: Commit** `feat(config): app settings and validated provisional risk config`.

### Task 4: Structured logging with secret redaction

**Files:**
- Create: `src/trading_system/core/__init__.py`, `src/trading_system/core/logging.py`, `tests/unit/core/test_logging.py`, `tests/security/test_no_secrets_in_logs.py`

**Interfaces:**
- Produces: `def configure_logging(level: str, stream: TextIO | None = None) -> None` (JSON lines, UTC ISO timestamps); `def redact(_, __, event_dict: dict) -> dict` (structlog processor); `SENSITIVE_KEY_PATTERN = re.compile(r"(key|secret|token|password|passphrase|signature|authorization)", re.I)`.

- [ ] **Step 1: Write the failing tests**
  - `test_output_is_json_with_utc_timestamp()`: one event → parses as JSON; `timestamp` ends with `Z` or `+00:00`.
  - `test_sensitive_keys_redacted()`: `log.info("x", api_key="AKIA123", nested={"secret": "s3"})` → output contains neither value; contains `"***"`.
  - `test_url_credentials_redacted()`: a value `postgresql://u:hunter2@h/db` anywhere → `hunter2` absent (Review Focus 4).
  - `test_exception_text_redacted()`: `log.exception` of `ValueError("token=abc123")` → `abc123` absent (Review Focus 4).
  - `tests/security/test_no_secrets_in_logs.py::test_app_settings_logged_safely`: logging `load_app_settings(...).model_dump()` never prints the password.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `redact` recursively over dicts/lists/strings; for strings, mask URL userinfo passwords and `key=value` pairs whose key matches the pattern. Order: redact runs after `format_exc_info` and before the JSON renderer.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(core): structured JSON logging with secret redaction`.

### Task 5: Database foundation, migrations and health check

**Files:**
- Create: `src/trading_system/persistence/__init__.py`, `src/trading_system/persistence/db.py`, `src/trading_system/persistence/models.py`, `alembic.ini`, `migrations/env.py`, `migrations/versions/0001_baseline.py`, `src/trading_system/monitoring/__init__.py`, `src/trading_system/monitoring/health.py`, `src/trading_system/__main__.py`, `tests/integration/test_migrations.py`, `tests/unit/monitoring/test_health.py`

**Interfaces:**
- Consumes: `AppSettings` (Task 3), `configure_logging` (Task 4).
- Produces:
  - `def make_engine(url: str) -> Engine`
  - `class Base(DeclarativeBase)`; `class SystemEvent(Base)`: table `system_events`, columns `id: UUID pk`, `occurred_at: timestamptz not null`, `kind: str(64) not null`, `payload: JSON not null`
  - `def run_migrations(url: str) -> None` (Alembic `upgrade head` programmatically)
  - `@dataclass(frozen=True) class HealthReport: healthy: bool; checks: dict[str, str]`
  - `def check_health(engine: Engine, safety: SafetySettings) -> HealthReport` — checks: `database` (SELECT 1), `schema` (Alembic revision == head), `safety` (always `"paper"`).
  - CLI: `python -m trading_system health` prints the report as JSON; exit 0 if healthy, 1 otherwise.

- [ ] **Step 1: Write the failing tests**
  - `test_upgrade_creates_system_events(tmp_path)`: SQLite file URL → `run_migrations` → `system_events` exists; running it twice is a no-op.
  - `test_downgrade_base_then_upgrade(tmp_path)`: round-trip succeeds.
  - `test_healthy_after_migration(tmp_path)` → `healthy is True`, all checks `"ok"` except safety `"paper"`.
  - `test_unmigrated_db_unhealthy(tmp_path)` → `healthy is False`, `checks["schema"]` starts with `"behind"` (Review Focus 5).
  - `test_unreachable_db_unhealthy()`: URL `postgresql+psycopg://x:y@127.0.0.1:1/none` → `healthy is False`, no exception (Review Focus 5).
  - `test_cli_exit_codes(tmp_path)`: `subprocess.run([sys.executable, "-m", "trading_system", "health"], env=...)` → 0 when migrated, 1 when not.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; `migrations/env.py` reads the URL from `AppSettings`, never from `alembic.ini`. Connection timeout 3 s for the health check.
- [ ] **Step 4: Run** `uv run pytest tests/integration tests/unit/monitoring -v` → PASS.
- [ ] **Step 5: Commit** `feat(persistence): engine, alembic baseline and health check`.

### Task 6: Docker and compose, localhost-only

**Files:**
- Create: `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `tests/security/test_compose.py`
- Modify: `.env.example` (add `POSTGRES_PASSWORD=change-me`, `DATABASE_URL=postgresql+psycopg://trading:change-me@db:5432/trading`)

**Interfaces:**
- Produces: image based on `freqtradeorg/freqtrade:2026.11` with our package installed (`pip install --no-deps .` plus locked deps); services `db` (`postgres:17`, volume `pgdata`, healthcheck `pg_isready`) and `app` (command `python -m trading_system health`, `depends_on: db: condition: service_healthy`, `env_file: .env`).

- [ ] **Step 1: Write the failing tests** in `tests/security/test_compose.py` (load YAML with PyYAML)
  - `test_all_ports_localhost()`: every `ports` entry of every service starts with `127.0.0.1:`.
  - `test_no_secrets_inline()`: no `environment` value in the compose file contains `PASSWORD=` with a literal; passwords come from `env_file`/`${VAR}`.
  - `test_freqtrade_base_pinned()`: `Dockerfile` first `FROM` equals `freqtradeorg/freqtrade:2026.11`.
  - `test_env_example_is_safe()`: `load_safety_settings(dotenv_values(".env.example"))` succeeds.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Write** the Dockerfile, compose file and `.dockerignore` (exclude `.env`, `.git`, `data/`, `logs/`).
- [ ] **Step 4: Run** the tests → PASS; `docker compose config -q` exits 0 where Docker is available (skip and note it otherwise).
- [ ] **Step 5: Commit** `build: docker image on freqtrade 2026.11 and localhost-only compose`.

### Task 7: CI and documentation update

**Files:**
- Create: `.github/workflows/ci.yml`
- Modify: `docs/PROJECT_STATUS.md`, `docs/CHANGELOG.md`, `README.md` (setup section)

**Interfaces:**
- Consumes: all commands from Task 1.

- [ ] **Step 1: Write** `ci.yml`: on `push` and `pull_request`; matrix Python 3.12 and 3.13; steps `astral-sh/setup-uv`, `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, `uv run pytest --cov=trading_system --cov-report=term-missing`, `uv run pip-audit`. Permissions `contents: read`.
- [ ] **Step 2: Verify locally** that every CI command passes in sequence.
- [ ] **Step 3: Update docs**: README "Setup" (install uv, `uv sync`, copy `.env.example` to `.env`, `uv run pytest`, `docker compose up`); PROJECT_STATUS → Phase 1 complete pending review, with test count and coverage; CHANGELOG entry.
- [ ] **Step 4: Commit** `ci: lint, type check, tests and audit; docs for phase 1`.

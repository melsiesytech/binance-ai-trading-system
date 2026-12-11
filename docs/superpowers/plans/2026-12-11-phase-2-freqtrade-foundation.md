# Phase 2 — Freqtrade Dry-Run Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Freqtrade 2026.11 is configured for Binance Spot dry-run only, loads a no-op `ConductorStrategy` that cannot enter trades, refuses to start with any unsafe setting (including `FREQTRADE__*` overrides), and runs a backtest. All of this is proven by offline contract tests in CI; real data and dry-run are then run on the owner's machine with a runbook.

**Architecture:** ADR-0001 option A. Our package gains `trading_system.integrations.freqtrade` (the only package allowed to import Freqtrade) with a config guard and fail-closed callback wrappers. `user_data/strategies/ConductorStrategy.py` is a thin adapter. Until the risk engine exists (Phase 4), the adapter's answer to every entry is "no": `confirm_trade_entry` returns `False`, `custom_stake_amount` returns `0`.

**Tech Stack:** Freqtrade 2026.11 (dependency group `freqtrade`, runtime Python 3.14), pandas 3, pytest, Docker.

**Spec:** `docs/ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md`, `docs/FREQTRADE_INTEGRATION_ASSESSMENT.md`, `docs/SECURITY_SPECIFICATION.md` (Freqtrade-specific boundaries), `docs/MARKET_DATA_SPECIFICATION.md`, `docs/IMPLEMENTATION_ROADMAP.md` (backlog 6–8), `docs/OPEN_TECHNICAL_DECISIONS.md` (D-15, D-19).

## Global Constraints

- `dry_run: true`; exchange `key`, `secret`, `password`, `uid` empty; `trading_mode: "spot"`; no `margin_mode`; `force_entry_enable: false`; `position_adjustment_enable: false`; `max_open_trades` equals `max_concurrent_positions` from `config/risk/provisional.yaml` (= 1).
- Stake currency `USDT`; `dry_run_wallet: 100`; base timeframe `1h`.
- Pair allowlist (proposal, D-15, owner may change): `BTC/USDT, ETH/USDT, BNB/USDT, SOL/USDT, XRP/USDT, ADA/USDT, LINK/USDT, AVAX/USDT` via `StaticPairList`.
- API server listens on `127.0.0.1` only; username, password and JWT secret come from environment variables, never the repo.
- Only `trading_system.integrations.freqtrade`, `user_data/strategies/` and `tests/contract/` may import `freqtrade`. The existing `test_no_freqtrade_import` is narrowed to exclude `integrations/freqtrade` and nothing else.
- Fail-closed wrappers catch `Exception`, never `BaseException` (ADR-0001 revision).
- No strategy logic, no entry signals, no risk engine, no live execution. No commit or push without owner approval.

## Review Focus

1. Unsafe values arriving through `FREQTRADE__*` environment variables or CLI flags must be refused, because the guard runs on Freqtrade's **merged** config inside the strategy constructor. (Task 2)
2. A strategy subclass that signals entries must still produce **zero trades** in backtesting, both when the inner decision returns "no" and when it raises. (Task 3)
3. Freqtrade's fail-open behaviour must be pinned by a test, so an upgrade that changes it is noticed. (Task 3)
4. Data with gaps, duplicates, a stale last candle or zero volume must not be reported `OK`. (Task 4)
5. The image must contain the strategy and config, and `freqtrade list-strategies` must show `ConductorStrategy` on both architectures. (Task 5)

---

### Task 1: Freqtrade dependency group and dry-run config

**Files:**
- Modify: `pyproject.toml` (add group `freqtrade = ["freqtrade==2026.11"]`; add `pandas>=3,<4` to runtime deps; pytest marker `contract`), `uv.lock`, `tests/unit/test_package.py` (exclude `integrations/freqtrade`)
- Create: `config/freqtrade/config.json`, `config/freqtrade/pairs.json`, `tests/unit/integrations/test_freqtrade_config_file.py`

**Interfaces:**
- Produces: `config/freqtrade/config.json` with the Global Constraints values, `"pairlists": [{"method": "StaticPairList"}]`, `"exchange": {"name": "binance", "key": "", "secret": "", "pair_whitelist": [...]}`, `"entry_pricing"`/`"exit_pricing"` defaults for spot, `"api_server": {"enabled": true, "listen_ip_address": "127.0.0.1", "listen_port": 8080}` (credentials via `FREQTRADE__API_SERVER__USERNAME`, `__PASSWORD`, `__JWT_SECRET_KEY`), `"telegram": {"enabled": false}`, `"strategy": "ConductorStrategy"`.

- [ ] **Step 1: Write failing tests** — `test_config_values_verbatim` (every Global Constraint above read from the JSON), `test_pairs_are_usdt_spot` (all end `/USDT`, no `:` settle suffix), `test_max_open_trades_matches_risk_config` (equals `load_risk_config(...).max_concurrent_positions`), `test_no_credentials_in_file`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/integrations -v` → FAIL (file missing).
- [ ] **Step 3: Write the config files and dependency changes**; `uv lock`; `uv sync --group freqtrade` installs on 3.14.
- [ ] **Step 4: Run** the tests → PASS; `uv run --group freqtrade freqtrade show-config --config config/freqtrade/config.json` prints the config with `dry_run: true` (needs no network).
- [ ] **Step 5: Commit** `feat(freqtrade): dry-run spot config and freqtrade dependency group`.

### Task 2: Config guard on Freqtrade's merged config

**Files:**
- Create: `src/trading_system/integrations/__init__.py`, `src/trading_system/integrations/freqtrade/__init__.py`, `src/trading_system/integrations/freqtrade/guard.py`, `tests/unit/integrations/test_guard.py`, `tests/contract/test_guard_contract.py`

**Interfaces:**
- Consumes: `UnsafeConfigurationError` (Phase 1), `load_risk_config`.
- Produces: `def validate_freqtrade_config(cfg: Mapping[str, Any], risk: RiskConfig, allowlist: Sequence[str]) -> None` — pure Python on a dict (no Freqtrade import); raises `UnsafeConfigurationError` listing **every** violation. Checks: all Global Constraints; `runmode` in `{"dry_run", "backtest", "hyperopt", "plot", "other", "util_exchange", "util_no_exchange"}` when present (never `"live"`); every whitelisted pair in `allowlist`; API server listen address in `{"127.0.0.1", "::1", "localhost"}` when enabled.

- [ ] **Step 1: Write failing unit tests** — `test_shipped_config_passes`; parametrized `test_violation_refused` over: `dry_run=False`, `exchange.key="x"`, `exchange.secret="x"`, `trading_mode="futures"`, `margin_mode="isolated"`, `force_entry_enable=True`, `position_adjustment_enable=True`, `max_open_trades=2`, `stake_currency="BTC"`, `exchange.name="kraken"`, pair `DOGE/USDT` not in allowlist, pair `BTC/USDT:USDT`, `api_server.listen_ip_address="0.0.0.0"`, `runmode="live"` — each asserts the offending key appears in the message; `test_all_violations_listed` (three at once → three names); `test_missing_dry_run_refused` (absent key is unsafe, unlike our own flags, because Freqtrade's default is live).
- [ ] **Step 2: Write failing contract tests** (`@pytest.mark.contract`, skip if `freqtrade` not importable): build the merged config with `freqtrade.configuration.Configuration.from_files([config.json])` under `monkeypatch.setenv`:
  - `test_env_override_dry_run_refused`: `FREQTRADE__DRY_RUN=false` → guard raises.
  - `test_env_override_key_refused`: `FREQTRADE__EXCHANGE__KEY=abc` → raises.
  - `test_env_override_trading_mode_refused`: `FREQTRADE__TRADING_MODE=futures` → raises.
- [ ] **Step 3: Run** → FAIL.
- [ ] **Step 4: Implement** `guard.py`.
- [ ] **Step 5: Run** unit + `uv run --group freqtrade pytest -m contract tests/contract/test_guard_contract.py` → PASS.
- [ ] **Step 6: Commit** `feat(freqtrade): config guard on merged freqtrade config`.

### Task 3: Fail-closed wrappers and the no-op ConductorStrategy

**Files:**
- Create: `src/trading_system/integrations/freqtrade/fail_closed.py`, `user_data/strategies/ConductorStrategy.py`, `tests/unit/integrations/test_fail_closed.py`, `tests/contract/conftest.py`, `tests/contract/test_conductor_contract.py`

**Interfaces:**
- Consumes: `validate_freqtrade_config` (Task 2).
- Produces:
  - `def fail_closed(default: T) -> Callable[[Callable[P, T]], Callable[P, T]]` — on `Exception`: log `fail_closed_triggered` with the function name and exception type, return `default`. `BaseException` subclasses propagate.
  - `class ConductorStrategy(IStrategy)`: `INTERFACE_VERSION = 3`, `timeframe = "1h"`, `can_short = False`, `minimal_roi = {}`, `stoploss = -0.99` (placeholder; never reached because no entries), `process_only_new_candles = True`, `startup_candle_count = 200`. `__init__(config)` calls `super().__init__(config)` then `validate_freqtrade_config(config, load_risk_config(...), allowlist)` — so the bot refuses to construct the strategy with an unsafe merged config. `populate_indicators` returns the dataframe unchanged; `populate_entry_trend` sets `enter_long = 0`; `populate_exit_trend` sets `exit_long = 0`. `confirm_trade_entry` → `@fail_closed(False)` around `self._decide_entry(...)`, which returns `False` (no risk engine yet). `custom_stake_amount` → `@fail_closed(0.0)` around `self._decide_stake(...)`, returning `0.0`.
  - `tests/contract/conftest.py`: fixture `offline_backtest_config(tmp_path)` writing synthetic 1h OHLCV feather files (600 candles, random walk, seed 42) for two allowlisted pairs, and fixture `offline_markets(monkeypatch)` that patches `freqtrade.exchange.Exchange.reload_markets` to a no-op and sets static spot markets (precision, `limits.cost.min = 5`) for those pairs. Comment states this patches Freqtrade 2026.11 internals and must be revisited on upgrade.

- [ ] **Step 1: Write failing unit tests** — `test_returns_default_on_exception`, `test_returns_value_when_ok`, `test_keyboard_interrupt_propagates`, `test_system_exit_propagates`, `test_logs_without_secret_values` (exception message containing `token=abc` does not appear unredacted).
- [ ] **Step 2: Write failing contract tests**:
  - `test_strategy_loads`: `StrategyResolver.load_strategy(config)` returns a `ConductorStrategy`.
  - `test_strategy_refuses_unsafe_config`: config with `dry_run=False` → loading raises (`UnsafeConfigurationError` or Freqtrade's wrapper of it).
  - `test_backtest_runs_with_zero_trades`: `Backtesting(config).start()` on the offline fixtures completes; result has 0 trades.
  - `test_always_signalling_subclass_still_no_trades`: a test subclass whose `populate_entry_trend` sets `enter_long = 1` every candle → 0 trades, and `confirm_trade_entry` or `custom_stake_amount` was called at least once (spy).
  - `test_inner_error_means_no_trade`: same subclass with `_decide_entry` raising `RuntimeError` → 0 trades.
  - `test_freqtrade_fail_open_is_pinned`: a raw `IStrategy` subclass (no wrapper) that signals and whose `confirm_trade_entry` raises `RuntimeError` → **trades > 0**. Docstring: "If this fails after an upgrade, Freqtrade changed its fail-open semantics; re-read ADR-0001."
- [ ] **Step 3: Run** → FAIL.
- [ ] **Step 4: Implement** `fail_closed.py` and `ConductorStrategy.py`.
- [ ] **Step 5: Run** `uv run pytest tests/unit` and `uv run --group freqtrade pytest -m contract` → PASS.
- [ ] **Step 6: Commit** `feat(freqtrade): fail-closed wrappers and no-op conductor strategy`.

### Task 4: Market data quality checker

**Files:**
- Create: `src/trading_system/data/__init__.py`, `src/trading_system/data/quality.py`, `tests/unit/data/test_quality.py`
- Modify: `src/trading_system/__main__.py` (subcommand `data-quality --datadir PATH --timeframe 1h [--now ISO]`)

**Interfaces:**
- Produces: `class DataStatus(StrEnum): OK, STALE, MISSING, INACTIVE, UNAVAILABLE`; `@dataclass(frozen=True) class DataQualityReport: pair: str; timeframe: str; status: DataStatus; last_candle: datetime | None; gaps: int; duplicates: int; detail: str`; `def assess(df: DataFrame | None, pair: str, timeframe: str, now: datetime, lookback: int = 200, grace: timedelta = timedelta(minutes=2)) -> DataQualityReport`. Columns as Freqtrade stores them: `date` (UTC), `open, high, low, close, volume`. Precedence when several apply: `UNAVAILABLE > MISSING > STALE > INACTIVE > OK`.

- [ ] **Step 1: Write failing tests** — `test_clean_series_ok`; `test_none_or_empty_unavailable`; `test_gap_missing` (one hour removed → `gaps == 1`); `test_duplicate_missing`; `test_stale` (last open time older than `now − 2×1h − grace`, i.e. the last *closed* candle is missing); `test_zero_volume_tail_inactive` (last 3 candles volume 0); `test_naive_timestamps_rejected` (non-UTC → `MISSING`, detail mentions timezone); `test_precedence` (gap + stale → `MISSING`); `test_cli_reports_json(tmp_path)` writes a feather file and checks exit 0 for OK, 1 otherwise.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with pandas only (no Freqtrade import); expected candle index from `pd.date_range`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(data): OHLCV data quality checker`.

### Task 5: Image, compose service and CI

**Files:**
- Modify: `Dockerfile` (copy `user_data/strategies/` to `/freqtrade/user_data/strategies/`, `config/` to `/freqtrade/config/`), `docker-compose.yml` (service `freqtrade`: our image, `entrypoint: ["freqtrade"]`, `command: ["trade", "--config", "/freqtrade/config/freqtrade/config.json", "--strategy", "ConductorStrategy"]`, volume `ftdata:/freqtrade/user_data/data`, port `127.0.0.1:8080:8080`, `env_file: .env`), `.env.example` (API username/password/JWT placeholders), `scripts/docker_smoke.sh`, `.github/workflows/ci.yml`, `tests/security/test_compose.py`, `tests/security/test_ci.py`

- [ ] **Step 1: Write failing tests** — compose: `freqtrade` service ports all `127.0.0.1:`; no inline secrets; its command contains `--strategy ConductorStrategy` and no `--dry-run-wallet`/`--live` style overrides; CI: a `contract` job on Python 3.14 runs `uv sync --group freqtrade` and `pytest -m contract`; smoke script contains `list-strategies`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; smoke script adds `freqtrade list-strategies --config /freqtrade/config/freqtrade/config.json` expecting `ConductorStrategy` and `OK`, and `freqtrade show-config` expecting `"dry_run": true`.
- [ ] **Step 4: Run** unit/security tests → PASS; build the image for amd64 and arm64 and run `scripts/docker_smoke.sh` on both → `smoke OK`.
- [ ] **Step 5: Commit** `build: freqtrade service, contract tests in CI, strategy in image`.

### Task 6: Owner runbook and docs

**Files:**
- Create: `docs/OPERATIONS_RUNBOOK.md`, `scripts/download_data.sh`
- Modify: `docs/PROJECT_STATUS.md`, `docs/SECURITY_SPECIFICATION.md` (status table rows move to "Implemented" only where Tasks 2–5 tests pass), `docs/OPEN_TECHNICAL_DECISIONS.md` (D-19 → implemented), `docs/CHANGELOG.md`, `README.md`

- [ ] **Step 1: Write** `scripts/download_data.sh`: runs `freqtrade download-data` in the container for the allowlist, timeframes `1h 4h 1d 5m`, default 730 days, then `python -m trading_system data-quality` on the result.
- [ ] **Step 2: Write the runbook** for a non-technical owner: install Docker Desktop; clone; `cp .env.example .env` and set passwords; `docker compose build`; `scripts/download_data.sh`; run a backtest (`docker compose run --rm freqtrade backtesting --config ... --timerange ...`) expecting 0 trades; start dry-run (`docker compose up -d freqtrade`); open FreqUI at `http://127.0.0.1:8080`; stop (`docker compose down`). Each step lists what success looks like and what to send back.
- [ ] **Step 3: Update** status docs, honestly separating "tested offline in CI" from "verified on the owner's machine" (the latter stays unverified until the owner runs the runbook).
- [ ] **Step 4: Run** the full suite, ruff, mypy → all pass.
- [ ] **Step 5: Commit** `docs: phase 2 runbook and status`.

### Task 7 (owner's machine): real data, backtest and dry-run

Runs only after the owner chooses where (decision pending). Follow `docs/OPERATIONS_RUNBOOK.md` on that machine; record outputs (data-quality report, backtest summary with 0 trades, dry-run log showing `Dry run is enabled` and the strategy loaded) in `docs/PROJECT_STATUS.md`. If the owner connects their computer, this is done through a Remote Control session; otherwise the owner runs it and pastes the outputs.

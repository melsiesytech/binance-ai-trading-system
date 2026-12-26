# Security Specification

## Current phase
No production credentials are required or permitted for foundation work. Use public market data and local simulation.

## Secret handling
- Never commit API keys, secrets, access tokens, seed phrases, passwords or account identifiers.
- Use environment variables or a dedicated secret manager for local development and deployment.
- Keep `.env` files ignored by Git; commit only a sanitized `.env.example`.
- Redact secrets from logs, exceptions, screenshots and issue reports.
- Rotate any credential accidentally exposed and remove it from repository history where necessary.

## Permission boundaries
- No withdrawal permission, ever.
- No Futures, Margin, borrowing or transfer permission.
- Start with public/read-only data.
- Any future API credential must be restricted by IP where supported, least-privilege scoped, separately managed and approved by the owner.
- Do not share credentials with Claude Code, prompts, source files or third-party services.

## Application controls
- Authentication for operator interfaces.
- Role-based access and auditable administrative changes.
- Strong configuration validation and safe defaults.
- Rate limiting, dependency pinning, vulnerability scanning and secure update process.
- Encrypt sensitive data at rest and in transit.
- Back up the ledger and configuration securely.

## Operational controls
- Emergency stop blocks all new orders.
- Fail closed on stale data, uncertain balances, service faults or risk-engine failure.
- Every decision and state transition is timestamped and auditable.
- Separate development, test and production environments.

## Implementation status (2026-12-11)

| Control | Status | Evidence |
|---|---|---|
| Paper-only safety flags refuse unsafe/ambiguous values at startup | **Implemented** | `config/safety.py`, `tests/unit/config/test_safety.py` |
| Risk limits loaded from version-controlled YAML, validated, frozen, hashed | **Implemented** | `config/risk.py`, `tests/unit/config/test_risk_config.py` |
| Secret redaction in structured logs | **Implemented** (structlog only; stdlib/library logs not yet routed) | `core/logging.py`, `tests/unit/core/test_logging.py`, `tests/security/test_no_secrets_in_logs.py` |
| Compose ports bound to 127.0.0.1; `.env` excluded from image | **Implemented** | `tests/security/test_compose.py` |
| Docker image builds and passes smoke tests on amd64 and arm64 | **Implemented** (CI job added; verified locally) | `scripts/docker_smoke.sh`, `.github/workflows/ci.yml` |
| Freqtrade guard on the merged config: dry-run only, no exchange credentials (`key`, `secret`, `password`, `uid`, `api_key`, `private_key`, `wallet_address`, `account_id`, and credentials inside `ccxt_config` / `ccxt_async_config` / `ccxt_sync_config`), spot only, no margin, no force-entry, no position adjustment, max open trades = risk limit, paper wallet = owner's 100 USDT, USDT, Binance, `StaticPairList` only with the reviewed allowlist, API on loopback (0.0.0.0 only inside our container), FreqUI login set and not a `change-me` placeholder (password ≥ 16 characters), no live runmode — including `FREQTRADE__*` overrides | **Implemented** (Phase 2) | `integrations/freqtrade/guard.py`; `tests/unit/integrations/test_guard.py`; `tests/contract/test_guard_contract.py` |
| Guard runs **before** `freqtrade trade` starts (verified fact: `FreqtradeBot` removes exchange credentials and builds the exchange before it loads the strategy, so a strategy-only guard is too late for credentials). The compose service starts through `trading_system.integrations.freqtrade.launch`, which validates the merged config and only then execs `freqtrade`; any error refuses the start without echoing config values | **Implemented** (Phase 2) | `integrations/freqtrade/launch.py`; `tests/contract/test_launch_contract.py`; `tests/security/test_compose.py`; smoke test runs the launcher with overrides |
| `ConductorStrategy` constructor runs the guard; entries always refused (`confirm_trade_entry` False, stake 0) | **Implemented** (Phase 2) | `user_data/strategies/ConductorStrategy.py`; `tests/contract/test_conductor_contract.py` (0 trades even when signalling or crashing) |
| Fail-closed wrapper (`except Exception`, shutdown signals propagate) | **Implemented** (Phase 2) | `integrations/freqtrade/fail_closed.py`; `tests/unit/integrations/test_fail_closed.py` |
| Freqtrade's fail-open behaviour pinned by a test | **Implemented** (Phase 2) | `test_freqtrade_fail_open_is_pinned` |
| **Limits of the guard** (verified fact): it protects the supported start paths only — `docker compose` (launcher + strategy) and any command that loads `ConductorStrategy`. Running `freqtrade` directly with another strategy, or `docker run` with `--entrypoint freqtrade`, bypasses it. The 127.0.0.1-only exposure of FreqUI comes from the compose port mapping, not from the guard: inside the image the guard accepts 0.0.0.0, so `docker run -p 8080:8080` would expose the API on every interface. Use the compose commands in `docs/OPERATIONS_RUNBOOK.md` only | Documented limitation | `docker-compose.yml`; `tests/security/test_compose.py` |
| Risk engine behind `confirm_trade_entry` / `custom_stake_amount`; re-check of final notional (≤ approved × 1.0001), Freqtrade's stake bump refused | **Implemented** (Phase 4; nothing proposes trades until Phase 5) | `integrations/freqtrade/risk_bridge.py`; `tests/unit/integrations/test_risk_bridge.py`; `tests/contract/test_risk_bridge_contract.py` |
| Emergency stop and latched drawdown breaker, stored as ledger events (survive restarts; unreadable ledger = stop set), changed only by owner commands with a reason; a stored approval is revoked on retry while either is set | **Implemented** (Phase 4), **preparatory**: the running bot does not read the ledger until Phase 5, so use FreqUI "Stop buying" (`/stopentry`) today | `risk/controls.py`; `tests/integration/test_risk_controls.py` |
| Risk decision audited in the ledger before the adapter acts; any fault = `REJECTED` | **Implemented** (Phase 4) | `risk/service.py`; `tests/integration/test_risk_gate.py` |
| Ledger app role (D-24): the bot, ops and backup connect as `trading_app` (SELECT and INSERT only: no UPDATE, DELETE, TRUNCATE, DDL or trigger changes); migrations and grants run as the owner in the one-shot `migrate` service; the owner password is blanked in the bot and ops containers | **Implemented** (Phase 7) | `persistence/roles.py`; `tests/integration/test_app_role.py`; `tests/security/test_compose.py` |
| One source for the app role's credentials (D-24): `POSTGRES_APP_PASSWORD` sets the `trading_app` password (`migrate`), builds the `DATABASE_URL` of `freqtrade`, `ops` and `app` (compose, overriding `.env`) and is `backup`'s login. `migrate` refuses an app password under 20 characters, with anything but letters and digits, or equal to the owner password. `scripts/init_env.ps1` / `init_env.sh` generate missing secrets (cryptographic random, letters and digits), never change an existing value and never print one | **Implemented** (Phase 7 setup fix) | `tests/security/test_compose.py`; `tests/security/test_init_env.py`; `tests/integration/test_db_setup_cli.py` |
| Inbox token (owner decision D-66, 2026-12-23): a fine-grained GitHub token whose only scope is the repository `melsiesytech/trading-research-inbox` with Contents read and write. Stored only in `.env` as `INBOX_GITHUB_TOKEN` (never generated by the init scripts, never in config or the URL); given only to the `research` container (blanked in every other service that reads `.env`); removed from the research process's own environment once read (so no child process inherits it); passed to git only through environment config for `https://github.com/` (never argv or the URL), with system config, credential helpers, askpass programs and http redirects off; redacted from git errors, so never in logs, alerts, results or the ledger. Empty or missing: no pull and no push (fail closed). The runner pushes only `results/*.md|json`, never forced, never `hypotheses/`. It is not an exchange credential and cannot reach Binance | **Implemented** (D-66) | `research/inbox.py`, `research/inbox_results.py`; `tests/unit/research/test_inbox_results.py`; `tests/security/test_compose.py`; `tests/security/test_init_env.py` |
| Telegram alerts are send-only (no command channel); token and chat id only in `.env`, never logged (type name only on errors); Freqtrade's own Telegram stays disabled | **Implemented** (Phase 7) | `ops/alerts.py`; `tests/unit/ops/test_alerts.py` |
| `ops` and `backup` publish no ports; `ops` mounts Freqtrade's database read-only; nothing in `ops` can create, size or approve a trade (its only trading effect is the governance job's strategy status changes, which decide whether a strategy is eligible; every entry still passes the risk engine; `config/intelligence` is mounted read-only; Phase 11) | **Implemented** (Phase 7) | `docker-compose.yml`; `tests/integration/test_ops_service.py` |
| Verified on the owner's machine with real Binance data | **Not yet** (Phase 2 task 7) | `docs/OPERATIONS_RUNBOOK.md` |

## Freqtrade-specific boundaries (see ADR-0001)
Status of each item is in the table above. Everything is implemented and tested as of Phase 4; the ledger-based emergency stop takes effect on the running bot from Phase 5 (offline: unit, contract and Docker smoke tests). Behaviour against the live Binance public API has not yet been verified on the owner's machine.
- `dry_run: true`, empty `exchange.key` / `exchange.secret` (and every other credential field); the launcher refuses to start `freqtrade trade` if keys are present or `dry_run` is false, including values injected via `FREQTRADE__*` environment variables (D-19). The strategy constructor repeats the check for other commands.
- `trading_mode: spot`, `margin_mode` unset; a config test fails if `futures` or `margin` appears.
- `force_entry_enable: false`, so no REST/Telegram path bypasses `confirm_trade_entry`.
- Dashboard (`127.0.0.1:8090`, verified by tests): no login, because it holds only simulated trades and offers no action. It answers GET only, refuses any host name but `127.0.0.1` and `localhost`, has read-only mounts, no `.env`, and opens read-only ledger transactions. Add a login before publishing it anywhere else.
- Freqtrade REST API and FreqUI bound to `127.0.0.1`; remote access only through SSH tunnel or VPN, with a strong JWT secret and password from the environment.
- `ConductorStrategy` must wrap every call into our package in `except Exception` and fail closed, because Freqtrade's callback wrapper fails open; shutdown signals (`BaseException` subclasses) must propagate.
- Emergency stop: a ledger event checked by the risk engine on every proposal (`python -m trading_system risk emergency-stop on --reason …`), plus Freqtrade `/stopentry` for the running bot. Exits and stop-losses keep working.

## Threat model (summary)
| Threat | Control |
|---|---|
| Leaked exchange key | None held in this phase; future keys trade-only, no withdrawal, IP-restricted, stored outside the repo. |
| Bug or model output bypasses risk | Planned (Phase 2/4): single entry path through `confirm_trade_entry`; fail-closed wrappers; tests that inject exceptions and malformed proposals. |
| Exposed control API | Localhost binding; auth; no public ports in docker-compose. |
| Malicious dependency | Pinned lockfile, `pip-audit` in CI, official Freqtrade image by exact tag. |
| Untrusted strategy code from the internet | Not imported; strategies are written and reviewed in this repo. |
| LLM prompt injection via market commentary | LLM output is never on a trading path and never edits config. |

## Legal gate
Unchanged: live activity is blocked on decisions D-09 and D-10.

# Phase 7 — Continuous Paper Operation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (owner-chosen inline execution, as in Phases 5–6). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The dry-run bot runs on its own, around the clock, with no Claude Code session open. It starts at login, survives crashes, reboots and sleep without ever failing open, refreshes its inputs on a schedule, backs up its data, tells the owner when something is wrong, writes a daily paper-trading report, and pauses a strategy whose paper results drift below its backtest. This is the machinery the 8-week dry-run (BACKTESTING_AND_VALIDATION.md) runs on; the 8 weeks start only after the owner promotes a strategy.

**Architecture:** One new compose service, `ops`, runs `python -m trading_system ops run`: a single-process scheduler whose jobs are plain functions in a new package `src/trading_system/ops/` (`config`, `scheduler`, `alerts`, `monitor`, `backup`, `report`, `drift`). Job runs are recorded as ledger system events, so a restart or a sleeping PC catches up instead of double-running or skipping. A `backup` sidecar on the `postgres:17` image runs `pg_dump` (a matching client version); `ops` backs up Freqtrade's SQLite with Python's backup API. A one-shot `migrate` service applies migrations with the owner role; `freqtrade` and `ops` connect with an app role that can only INSERT and SELECT ledger tables (D-24). No module in `ops/` imports Freqtrade; the bot is checked through its local REST ping.

**Tech Stack:** As in Phase 6. No new Python dependencies: Telegram is called with `urllib` (HTTPS to `api.telegram.org`), backups use `sqlite3` and `pg_dump` in the sidecar.

**Spec:**
- Owner roadmap: Phase 7 = continuous paper operation: supervised service, restart recovery, alerts (Telegram), backups, daily report, 8-week dry-run (IMPLEMENTATION_ROADMAP.md).
- Owner decision 2026-12-11 (D-03): run on the owner's Windows PC with Docker Desktop now; keep it portable so a Linux server later is a config change.
- Owner decision 2026-12-11 (drift card): "pause entries and alert me": a drifting strategy stops opening trades and the owner is alerted; its status is unchanged and only the owner clears the pause.
- `docs/SECURITY_SPECIFICATION.md` (no public ports, secrets in `.env`), `docs/RISK_MANAGEMENT_SPECIFICATION.md` (fail closed, emergency stop), D-08 (Telegram), D-24 (DB roles).

## Global Constraints

- No live trading, no exchange API keys, Spot only. `dry_run` stays true. No risk limit, threshold, strategy status or owner decision changes.
- Nothing in `ops` can create, size or approve a trade. Its only effects on trading are ones that **reduce** risk: a drift pause (Task 7). It never sets or clears the emergency stop or a breaker.
- **Fail closed after any interruption:** if the ledger is unreachable when the bot starts, the bot keeps retrying and makes no proposals until it connects; stale or missing candles after sleep already block entries (existing data-freshness check) and are now also alerted.
- **Telegram is send-only and optional.** `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` live in `.env` only; without them alerts go to the log and `ops status` says "alerts: off". No message contains a secret, URL with credentials, or raw exception text over 300 characters. Freqtrade's own Telegram stays disabled (no second control channel).
- Every published port stays on 127.0.0.1; `ops` and `backup` publish none.
- **Provisional values (Claude Code calls, in `config/ops/ops.yaml`, owner may change):** health check every 5 min; alert again for a still-failing check after 6 h; fundamentals refresh daily 00:30 UTC and on start if older than 24 h; backups daily 01:00 UTC, keep 14; daily report 06:00 Africa/Cairo for the previous Cairo day; bot considered down after 3 failed pings; snapshot older than 2 candles (2 h) = bot not deciding.
- **Drift rule (provisional):** per VALIDATED strategy version, dry-run trades closed since its promotion; with n ≥ 10, pause when the upper bound of the live mean R (mean + 1.645·sd/√n, one-sided 95%) is below the holdout expectancy stored with the promotion. Also pause when live cumulative R falls below −(holdout max drawdown in R) × 1.5. Only the owner clears a pause.

## Review Focus

1. Bot starts before the database after a Windows reboot → no proposals until connected, then normal; never an entry without the ledger.
2. PC sleeps for hours → on wake, overdue jobs run once each (not once per missed slot), stale data blocks entries, and one "resumed after gap" alert is sent.
3. Telegram unreachable or token wrong → alerts are logged, the scheduler keeps running, and no secret appears in the log.
4. Disk full or backup folder missing → backup job reports failure and alerts; an old backup is never deleted unless a new one was written and verified.
5. A drift pause for strategy A must not pause B, must survive restarts, and must be cleared only by the owner command with a reason.

---

### Task 1: Restart recovery

**Files:** Modify `user_data/strategies/ConductorStrategy.py`, `docker-compose.yml`; Test `tests/contract/test_restart_recovery.py`.

**Interfaces:** Produces `ConductorStrategy._ensure_pipeline(now) -> None` (retries `_start_pipeline` at most once per minute while `self.source` is `NoProposals` in dry-run) and system events `ops.bot_started` / `ops.pipeline_connected`.

- [ ] Test: with the ledger URL pointing at an unreachable database, `bot_start` leaves `NoProposals`; `confirm_trade_entry` refuses; after the URL becomes reachable, the next `bot_loop_start` connects and records `ops.pipeline_connected`. Retries are rate-limited (two calls within a minute try once).
- [ ] Test: research mode never retries (a failed start stays failed, as today).
- [ ] Implement; compose `freqtrade` gets `depends_on: db: condition: service_healthy` and `migrate: condition: service_completed_successfully` (Task 2).

### Task 2: Ledger database roles (D-24)

**Files:** Create `deployment/postgres/init/10-roles.sh`, migration `0004_app_role_grants.py`; modify `docker-compose.yml` (new `migrate` one-shot service), `.env.example` (`POSTGRES_APP_PASSWORD`, `DATABASE_URL` for the app role, `MIGRATION_DATABASE_URL`), `src/trading_system/config/settings.py`; Test `tests/integration/test_app_role.py` (PostgreSQL only).

**Interfaces:** Role `trading_app`: CONNECT, USAGE on schema, SELECT and INSERT on all ledger tables, USAGE on sequences; no UPDATE/DELETE/TRUNCATE/DDL. Migration 0004 grants on existing tables and sets default privileges; it is a no-op on SQLite.

- [ ] Test: as `trading_app`, INSERT and SELECT work; UPDATE, DELETE, TRUNCATE, `ALTER TABLE ... DISABLE TRIGGER` and `DROP` all fail.
- [ ] Test: `health` reports `schema: ok` when connected as the app role.
- [ ] Implement; runbook gets the one-time steps for an existing database volume (the init script only runs on a fresh volume).

### Task 3: Ops config and scheduler

**Files:** Create `config/ops/ops.yaml`, `src/trading_system/ops/{__init__,config,scheduler}.py`; modify `__main__.py` (`ops run`, `ops status`, `ops run-job NAME`); Test `tests/unit/ops/test_scheduler.py`.

**Interfaces:** `OpsConfig` (pydantic, strict, values above); `Job(name, due: Callable[[datetime, datetime | None], bool], run: Callable[[datetime], JobResult])`; `JobResult(ok: bool, summary: str, alert: Alert | None)`; `Scheduler(jobs, ledger, clock, sleep).tick(now) -> list[JobResult]`; `run_forever()`. Last run = latest `ops.job` system event per job name (`payload: {job, ok, summary}`).

- [ ] Test: a daily job due at 01:00 runs once at 01:00, not again at 01:05; after a simulated 30 h gap it runs exactly once.
- [ ] Test: a job that raises records `ok: false`, alerts, and the next job still runs; the loop never exits on a job error.
- [ ] Test: a restart (new Scheduler, same ledger) does not re-run a job already recorded today.
- [ ] Test: a gap longer than 3× the tick interval records one `ops.resumed` event with the gap length.

### Task 4: Alerts and health monitor

**Files:** Create `src/trading_system/ops/{alerts,monitor}.py`; Test `tests/unit/ops/test_alerts.py`, `tests/unit/ops/test_monitor.py`.

**Interfaces:** `Alert(level: Literal["info","warning","critical"], key: str, text: str)`; `AlertSink` protocol with `send(alert) -> bool`; `TelegramSink(token, chat_id, post=urllib)`, `LogSink`; `Alerter(sink, ledger, repeat_after)` — de-duplicates by key, sends on state change (fail → recover sends a "resolved" info), repeats a still-failing key after `repeat_after`. `health_checks(now) -> dict[str, CheckState]` covering: database, schema, Freqtrade ping (`http://freqtrade:8080/api/v1/ping`), last portfolio snapshot age, per-pair data freshness, announcements cache age, token-unlocks file age, macro calendar coverage end within 30 days, emergency stop, drawdown breaker, last backup age.

- [ ] Test: Telegram request body has chat id and text only; a failing POST returns False and the alert is logged; the token never appears in logs or the ledger (assert on captured output).
- [ ] Test: same failing key twice → one message; recovery → one "resolved" message; still failing after `repeat_after` → one repeat.
- [ ] Test: each health check maps its input to ok / warning / critical (table-driven), and an exception inside a check is reported as critical, never raised.
- [ ] Test: an emergency stop being set is reported as warning (owner-set state), not as a failure to fix.

### Task 5: Backups

**Files:** Create `deployment/backup/backup.sh`, `src/trading_system/ops/backup.py`; modify `docker-compose.yml` (`backup` service on `postgres:17`, bind mount `./backups`), `.gitignore`; Test `tests/unit/ops/test_backup.py`, `tests/integration/test_backup_restore.py` (PostgreSQL).

**Interfaces:** `backup_sqlite(src: Path, dest_dir: Path, now) -> Path` (sqlite3 backup API, then `PRAGMA integrity_check` on the copy); `prune(dest_dir, pattern, keep: int) -> list[Path]` (only after the newest file verified); `latest_backup_age(dest_dir, now) -> timedelta | None`. `backup.sh`: `pg_dump -Fc` to a temp name, `pg_restore --list` to verify, rename, prune to 14.

- [ ] Test: SQLite backup of a database being written to is consistent (integrity ok, row count matches at copy time).
- [ ] Test: prune keeps 14 newest and deletes nothing when the newest backup failed verification.
- [ ] Test (PostgreSQL): dump the test ledger with `pg_dump -Fc`, restore into a fresh database, `Ledger` reads identical rows; append-only triggers exist after restore.
- [ ] Runbook: restore steps for both databases.

### Task 6: Daily paper-trading report

**Files:** Create `src/trading_system/ops/report.py`; modify `__main__.py` (`ops report --date`); Test `tests/unit/ops/test_report.py`, `tests/integration/test_daily_report.py`.

**Interfaces:** `daily_report(ledger, day: date, tz: ZoneInfo, health: dict) -> DailyReport` with: equity start/end, day and week P&L, drawdown from peak, open position, trades closed (with R), decisions by outcome, top 5 rejection codes, fundamentals blocks, strategy statuses and pauses, health incidents, days of dry-run since each promotion (the 8-week clock). `render_markdown(report) -> str`, `telegram_summary(report) -> str` (≤ 1,000 chars). Written to `reports/daily/YYYY-MM-DD.md` and `.json`.

- [ ] Test: a seeded ledger day produces exact numbers (equity, P&L, R, counts) at the Cairo day boundary (22:00 UTC in winter).
- [ ] Test: an empty day says "no decisions" and still reports equity and health; every report carries "paper trading only, not evidence of future profit".
- [ ] Test: the 8-week counter reads "no VALIDATED strategy — dry-run clock not started" when none is promoted.

### Task 7: Drift monitor and pause

**Files:** Create `src/trading_system/ops/drift.py`; modify `strategies/promotion.py` (`clear_pause`), `integrations/freqtrade/pipeline.py` (`current_evidence` skips paused strategies), `__main__.py` (`strategy clear-pause KEY --reason`); Test `tests/unit/ops/test_drift.py`, `tests/integration/test_drift_pause.py`.

**Interfaces:** `drift_check(outcomes: list[float], holdout_expectancy_r: Decimal, holdout_max_dd_r: Decimal, cfg) -> DriftVerdict(paused: bool, reason: str, n: int, mean_r, upper_r, cum_r)`; events `strategy.paused` / `strategy.pause_cleared` (payload: strategy, version, reason, numbers). A paused strategy is excluded from dry-run evidence, so it scores ≤ 0 and cannot be selected; its status row is not changed.

- [ ] Test: n < 10 never pauses; clear underperformance pauses; performance inside the band does not; the cumulative-R floor pauses on its own.
- [ ] Test: a pause for A leaves B selectable; the pause survives a new pipeline instance; a new strategy version starts unpaused (its own promotion is needed anyway).
- [ ] Test: `strategy clear-pause` without a reason is refused; with one, it records `strategy.pause_cleared` and A is selectable again; the job does not re-pause on the same trades (it only re-evaluates after a new closed trade).

### Task 8: Compose, Windows operation, docs and full verification

**Files:** Modify `docker-compose.yml` (`ops` service: `restart: unless-stopped`, mounts `./reports`, `./backups`, `ftdb:ro`, `ftfund`, `./config` read-only; no ports), `Dockerfile` (nothing new expected), `.env.example`, `docs/OPERATIONS_RUNBOOK.md` (§8 continuous operation: Docker Desktop "start when you sign in", Windows power plan "never sleep" while plugged in, Telegram bot setup with BotFather, daily checks, restore, moving to a server), `docs/ARCHITECTURE.md`, `docs/SECURITY_SPECIFICATION.md`, `docs/PROJECT_STATUS.md`, `docs/OPEN_TECHNICAL_DECISIONS.md` (D-03 decided for Phase 7; D-08 decided; D-24 done; new entries for the provisional ops values and the drift rule), `docs/CHANGELOG.md`, `.github/workflows` (compose config check includes new services); Test `tests/unit/test_compose.py` additions.

- [ ] Test: compose — `ops` and `backup` publish no ports, all services have a restart policy, `freqtrade` depends on `db` healthy and `migrate` completed, no service mounts `.env` as a file, `ops` mounts `ftdb` read-only.
- [ ] Full suites (3.12, 3.13, 3.14 + Freqtrade; SQLite and PostgreSQL), ruff, mypy, `docker compose config` with a dummy env.
- [ ] Final whole-branch review on the most capable model, one fix pass, report with rulings and deferred minors.

## Not in this phase
- Moving to a server (portable by design; a later config change and the owner's location check for Binance access).
- A read-only API or new dashboard for the ledger (FreqUI stays the UI; the daily report covers the rest).
- Any live-trading readiness work (Phase 8, blocked on D-09/D-10).

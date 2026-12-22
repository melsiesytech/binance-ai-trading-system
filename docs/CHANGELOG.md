# Changelog

## 2026-12-22 — Phase 11: autonomous governance (branch `feat/phase-11-governance`, not merged)
- Verified fact (code and tests). Status state machine `DRAFT` → `SCREENED` → `CONFIRMED` → `PAPER`, `SUSPENDED`, `RETIRED`, with a `strategy_transitions` evidence row per change and a `governance_evidence` table of raw trades (migration 0008). `VALIDATED` and `BACKTESTED` are read as legacy.
- New package `trading_system.governance`: rule set `config/intelligence/governance.yaml` (ships unsigned), decision rules, two-year replay, generated `GOVERNANCE_RULEBOOK.md`, owner signing, strategy library.
- Hourly governance job in `ops` replaces the D-39 drift pause; suspension and retirement run signed or unsigned, promotion only with both signatures and the kill switch off. Daily evidence job in `research` (one-slot reference, forward test, quarterly parity).
- New commands: `governance status|replay|rulebook|sign|library|run-once|kill-switch|demote|release`, `research governance reference|forward`. Removed: `strategy mark-backtested`, `strategy clear-pause`. `strategy promote` is now `CONFIRMED` → `PAPER` and needs a one-slot reference.
- `ops` mounts `config/intelligence` read-only, so `evidence calibrate` and `evidence sign` now run as one-off containers with it mounted read-write (D-84); the runbook writes calibration reports to `reports/evidence`.
- Documents: this entry, architecture, strategy engine, validation, risk and security specs, project status, runbook (new §11; §3, §4, §6, §7, §8 and §10 updated), decisions D-72 to D-86; D-39 replaced, D-44, D-45 and D-69 updated.
- Verified fact (measured): the replay misses its targets (seed 0: 61 detections against at least 80, 58 false suspensions against at most 10), and gate calibration still fails (D-42). **Open questions (owner):** D-82 and D-42; until both are decided neither rule set can be signed and nothing is promoted. D-85 also open.
- Not verified: Docker images and the new mounts (no CI run; no Docker here), anything on real data or the owner's PC. No change to `config/risk/*`, `config/freqtrade/*`, risk limits, strategy YAML statuses or `dry_run`. No live trading, no API keys.

## 2026-12-21 — Phase 10: research engine and market-state model (branch `feat/phase-10-research-engine`, not merged)
- Verified fact (code and tests). State feature library (`features/state`, `st_` columns on 1h, 4h, 1d, generated `MARKET_STATE_FEATURES.md`), including BTC reference, universe cross-section and calendar context.
- Shared rule blocks; the three strategies rewired onto them with identical signals; JSON rule-block grammar 1.0 with generated `schema.json` and three library specs; `ConductorStrategy` and the pipeline run a grammar spec in research mode only.
- Screener (standalone and one-slot views) with the research cost model and stop-first rule; variant runner and throughput benchmark; screener trials, families and effective trials.
- Parity job (screener vs Freqtrade) with `parity_checks` table (migration 0006); gate item 6 switched on; `gate.yaml` gains only its `parity` section and stays unsigned; `GATE_CODE_VERSION` 10.0; family matching by strategy key or family key.
- Data-only hypothesis inbox and runner with an append-only hypothesis log (migration 0007), a daily pull job, `config/research/inbox.yaml` (`url: null`), the inbox template and the weekly session instructions.
- Separate research image (`Dockerfile.research`, git, `research` extra); the trading image contains no research code and no DuckDB (`duckdb` moved to the extra). `resample_4h` and `ResearchSettings` moved to neutral modules.
- New commands: `research screen bench|run`, `research parity`, `research inbox check|pull`.
- Documents: this entry, runbook section 10, decisions D-56 to D-68; D-54 recorded as decided by the owner (keep the 10% cost rule, accept fewer than 30 pairs); README setup uses `uv sync --extra research`.
- Owner awareness (D-59): strategy code identity changed, so the three strategies become new DRAFT rows on the next start and earlier `validate` reports no longer match.
- Final review fixes: the hidden test-only `--now` of `research screen run|bench`, `research parity` and `research inbox pull` is refused when later than the real clock or without a timezone (it could have moved the in-sample end into the holdout); inbox errors are classified: only `NotScreenable` (a missing feature, a calendar feature, a parameter outside a block bound) or `MissingFeatureError` records a rejection, the research settings and regime config are loaded once per pass in the preflight (`InboxScreener`), and any other error ends the pass with nothing more recorded (retried next pull; a mid-pass error is reported by its type only, since its message may quote inbox text); calendar features cannot be screened without an events feed (D-57; inbox rejection and `screen run` error with the same reason); the trading Dockerfile is multi-stage so no layer holds research code (D-67); the research image smoke test checks for LLM SDKs with the trading check's own list; the family key is the spec's verbatim definition again (trigger + set of filter blocks, no `state:` entries; D-58); the gate recomputes the parity match share from the recorded counts and refuses impossible counts (D-63); a Freqtrade `OperationalException` in `research parity` becomes a JSON error; the grammar library fails closed when its folder is missing or empty (`evidence trials --family` then exits 1); tests for parity without a holdout anchor and for `analyse` against full baselines; docstrings (`build_state`, `atr_trail`); runbook §10 step 7 offers only an `https://` inbox URL until D-66; D-54 separates the verified 0.30% fees+slippage from the assumed ~0.32% round trip; open questions D-69 to D-71 recorded (three spec hashes, inbox duplicate detection hashes prose, no clone size pre-check).
- Owner awareness (D-59): the `atr_trail` docstring edit is in a block file, so the block code hash, and with it every strategy's code identity, changes once more (no status is set by it).
- Not verified: Docker images (CI blocked by GitHub Actions billing), anything on real data or the owner's PC.
- No change to `config/risk/*`, `config/freqtrade/*`, the risk engine, strategy statuses or `dry_run`. No live trading, no API keys.

## 2026-12-21 — Fix: research backtests stopped trading after a few months
- Verified fact (owner's validation run on fbd9c06, 2026-12-12): in every base run trading stopped within the first 3 of 30 months. trend-pullback and range-reversion then refused 339 and 447 entries for "trade already open" and "ledger and Freqtrade disagree"; vol-breakout stopped with almost no recorded decisions. Those reports are not valid evidence.
- Verified fact (reproduced in tests): (1) a trade that closed at the same timestamp it opened left two position rows with equal times, and the ledger's newest row was then decided by random id, so the trade could stay OPEN for good. `record_exit` now records the CLOSED row at least 1 µs after the row it replaces. (2) Wallet floats and their products (amount × mark price) can carry more than the ledger's 18 decimal places; the snapshot insert was refused, and since fees are a running total, every later snapshot and entry with it. `build_snapshot` rounds its money values half-even to 18 places (`domain.types.fit_scale`, shared with `pipeline._d`).
- Research backtests now fail loudly: if any fail-closed wrapper caught an error, or the ledger and Freqtrade disagreed on any decision, `run_backtest` raises `ResearchRunBroken` instead of reporting partial numbers. Dry-run behaviour is unchanged (still fails closed).
- Both faults would also have stopped entries in dry-run (failing safe, but silent). No change to risk limits, pairs, gates, strategy statuses or owner decisions. No live trading.

## 2026-12-14 — Phase 9: data platform (research data, capture, universe)
- New package `trading_system.research` (archive client, Parquet + DuckDB store with `known_at` on every row and `as_of` reads, point-in-time weekly universe, research service) and the capture sidecar `ops/capture.py`. Two new compose services, `research` and `capture`, share a `marketdata` volume; `ops` mounts it read-only for the `capture` and `disk` health checks. Dependencies added: `duckdb`, `websockets`. Only `research/` and `__main__.py` may import `trading_system.research` (AST test).
- New commands: `research run`, `research data sync|verify|report`, `research universe select|backfill [--verify]`, `ops capture`, `ops capture-health`, `ops capture-report [--days N]` (the `--days` option was added in this task so the runbook command is real; default is the configured 30-day window).
- Archive: checksum-verified 1h klines for every USDT spot symbol (delisted included) and 1m for pairs ever selected; a missing or mismatching checksum is never stored. Disk budget 50 GB enforced (warning at 80%, writers refuse over budget, depth kept 365 days). Macro calendar now from 2023, each release with `known_at`; the 94 dates for 2023 to 2025 (158 in the calendar) verified against bls.gov schedules and the federalreserve.gov FOMC calendar during the build (verified fact; sources in the build report); the owner spot-check (acceptance item 6) stays in runbook section 9.
- Decisions D-46 to D-55 recorded (provisional recommendations; D-54, whether the 10% cost rule leaves too few pairs, is an open owner question). Runbook section 9 gives the owner commands with "Success looks like". Market-data spec, architecture and technology stack updated.
- Readiness follow-up (D-52): archive readiness now means each candidate has a 1h candle known on the last complete UTC day and that day's archive file (daily, or the monthly covering it) is `ingested` in the manifest, so an exchange-wide missing Sunday hour no longer blocks the week; the all-candidates / 95%-after-24h rule and stragglers report are unchanged.
- Final review fixes (controller rulings): a day counts for the volume median with at least 20 of its 24 1h candles and the median needs 28 of 30 days, so one archive gap no longer removes pairs for 30 days (D-48); the weekly job waits until Sunday is stored for every candidate pair, or 95% of them once the week is over 24 h old, with stragglers in the report and JSON output (D-52); an exclusive store lock (`.lock`) around archive sync, universe selection and backfill (commands exit 1 "busy"; service jobs log "busy" and run again next tick via the new `JobResult.retry_next_tick`) (D-46); views are built only for the datasets a read needs and `klines()` reads only the named symbols' files; an archive sync walks the store once and keeps a running disk total (D-51); one eligibility implementation (`PairHistory` and `eligibility`) for selection and `pair_metrics`, with the spec boundary tests run through `select_universe`; the universe sha256 hashes decisions and metrics rounded to 10 significant digits (`UNIVERSE_CODE_VERSION` 9.1); `universe select --as-of` must be a Monday 00:00 UTC. Docs: macro count corrected (94, not 177), runbook section 9 steps 1 and 5 describe the real behaviour and output, a macro spot-check step added, new stated limitations (announcements page of 50, "Remove the Monitoring Tag" also matches, refused files alert every pass), PROJECT_STATUS shows Phase 8 merged.
- No change to `config/risk/*`, `config/freqtrade/*` (including `pairs.json`), `gate.yaml` (still unsigned, D-42), the risk engine, `ConductorStrategy`, strategy statuses or `dry_run`. The universe never edits the trading allowlist. No live trading, no API keys.

## 2026-12-12 — Phase 8: evidence gate (gate v2)
- Owner approved the Phase 8 design (spec `docs/superpowers/specs/2026-12-12-autonomous-research-design.md`). New package `trading_system.evidence`: block-bootstrap confidence bounds in R (whole UTC weeks), effective trials, deflated Sharpe, PBO (CSCV), the gate, a trial registry and holdout access log in the ledger, and a calibration harness (null and power tests).
- Validation reports are schema 2: raw per-trade R, a daily-R CSV with its sha256, single and pairwise ±20% perturbations, the one-slot run (`max_open_trades` 1, 100 USDT) and the `gate_v2` verdict. `strategy promote` recomputes the gate from these and refuses schema-1 reports. `promotion.yaml` and `strategy thresholds-hash` are removed; values are in `config/intelligence/gate.yaml` (D-40).
- New commands: `evidence calibrate`, `evidence sign`, `evidence trials`, `evidence import-legacy`. The holdout guard (D-32) refuses a second look at the same spec and the 11th in a window, and records the refusal.
- CLAUDE.md rule changed with owner approval: a strategy's status changes only under the owner-signed rule set or by explicit owner command.
- Verified fact: calibration with the D-40 values fails the power target (23/100), so the gate cannot be signed and promotion stays closed (D-42, owner decision needed). D-43 to D-45 recorded.
- Decision status: D-31 (point-estimate promotion thresholds) is marked replaced by gate v2 (D-40); D-32 (holdout use) is marked resolved by the holdout guard. Runbook sections 3 and 7 now give the owner workflow end to end; `validate` runs in a one-off `freqtrade` container with the db started (not `--no-deps`).
- Final review fixes: perturbation backtests run at the stress fee with stressed slippage (spec 6.4 item 5; before, base fee), and the markdown sensitivity table is labelled as stressed costs. `validate --holdout` now runs the in-sample backtests first and requests (and records) the holdout look only after they all succeed, then runs the two holdout backtests; a spec the guard would refuse is still refused before anything runs. While a strategy is VALIDATED, `validate` without `--holdout` runs and reports INSUFFICIENT with a Phase 11 reason; `--holdout` and `promote` still refuse. D-44 relabelled as a recommendation and deviation from spec section 8, awaiting owner confirmation. Reports gain `in_sample_checks` (also in the CLI line and the markdown). `GATE_CODE_VERSION` (8.0) is now inside the thresholds hash and the calibration key, so a gate-code change voids calibration and signature. `evidence calibrate`/`sign`/`import-legacy` print a JSON error on an unusable gate or risk file. Runbook §3 gives backtest counts per validation (36, 54, 76 with `--holdout`) and runtime advice. Migration 0005 docstring revision numbers corrected.
- No change to risk limits, `config/risk/*`, Freqtrade config, the risk engine, entry/exit logic or `dry_run`. No live trading.

## 2026-12-12 — Faster validation: ledger indexes, parallel backtests
- Owner request: validation was too slow, and missing indexes should be fixed.
- Migration 0004 adds the lookup indexes the ledger queries use and had no index for: orders by Freqtrade order id and by proposal, positions by Freqtrade trade id and by entry order, risk decisions by proposal, portfolio snapshots by `as_of`, fundamental assessments by pair and `as_of`, system events by kind and time, and newest-row indexes for positions, snapshots and decisions. Indexes only; no data or columns change.
- The per-candle portfolio check asks the ledger only for the trade ids whose newest position row is OPEN (`Ledger.open_trade_ids`), instead of loading every position; `current_positions()` now selects the newest row per trade in the database.
- Research backtests write their throwaway SQLite ledger without a disk sync on every write (`make_engine(durable=False)`). Dry-run and the Postgres ledger are unchanged and stay durable.
- `validate --jobs N` runs a strategy's backtests side by side in N worker processes (spawned, not forked). Default 1. Results do not depend on N; a contract test compares `--jobs 1` and `--jobs 3` reports.
- Verified fact (sandbox benchmark, synthetic 8-pair 1h data, 240 days, trend-pullback): one backtest 51.4 s → 31.2 s with identical trades (53) and rejections (10); a whole validation (10 backtests, 4 cores) 404.5 s → 77.7 s with `--jobs 4`, report identical to the old code.
- Runbook §3 adds `--jobs 4`. No change to risk limits, pairs, strategy statuses, gates or owner decisions. No live trading.

## 2026-12-11 — Runbook: extending existing market data
- Runbook §2: `download-data` now runs with `--prepend` (older history) and then without it (newest candles). Verified fact: on Freqtrade 2026.11 the previous single command could not extend existing files backwards. Added `list-data --show-timerange` and `--no-deps` to the data commands. Runbook §3: `--end` is the day after the last full day (example `20261211`), rebuild the image after a pull, `--no-deps`. Documentation only.

## 2026-12-11 — Fix: ledger refused fills with float noise beyond 18 decimal places
- Verified fact (owner's Windows validation run): `fee_close × price × amount` gave `0.0070465200000000006`; the ledger (NUMERIC 38,18) refused the exit fill, the strategy failed closed, and the research position stayed OPEN, which can block later entries in that backtest. Validation results produced before this fix may under-count trades.
- `pipeline._d` now rounds Freqtrade floats with more than 18 decimal places half-even to 18 places; values that fit are unchanged. A test reproduces the owner's value through `record_entry`/`record_exit`.
- No change to risk limits, pairs, strategy statuses or owner decisions.

## 2026-12-11 — Phase 7 setup fix: app role password
- Root cause: Phase 7 added the required variable `POSTGRES_APP_PASSWORD` (D-24), but an existing `.env` (created from the Phase 2 `.env.example`) has no way to gain it except a manual runbook step, and the bot's `DATABASE_URL` had to repeat the same password by hand. Without it `docker compose config` fails; with a stale `DATABASE_URL` the containers could have used a SQLite file instead of the ledger.
- `scripts/init_env.ps1` (Windows) and `scripts/init_env.sh`: create `.env` from `.env.example` or add the variables an older `.env` lacks; empty secrets get random letters and digits; existing values are never changed or printed; warnings name values that are unusable.
- Compose builds `DATABASE_URL` for `freqtrade`, `ops` and `app` from `POSTGRES_APP_PASSWORD` (overrides `.env`); `migrate` gets `POSTGRES_APP_PASSWORD` explicitly. `db setup` refuses an app password under 20 characters, not letters and digits only, or equal to the owner password, before connecting.
- `.env.example`: secrets empty (filled by the script), FreqUI username `owner`, Telegram lines added commented out. Runbook §1 and §8, README, security specification and `PROJECT_STATUS.md` (stale Phase 1 header and "uncommitted" labels) updated.
- No change to risk limits, pairs, strategy statuses or owner decisions. No live trading.

## 2026-12-11 — Phase 7 continuous paper operation (uncommitted, branch feat/phase-7-continuous-paper)
- New compose services: `migrate` (one-shot: migrations as the owner, then the `trading_app` role with SELECT/INSERT only, D-24), `ops` (scheduler) and `backup` (daily verified `pg_dump` in the postgres:17 image). The bot and ops connect as `trading_app`; the owner password is blanked in their containers. `freqtrade` starts only after `db` is healthy and `migrate` succeeded.
- Restart recovery: if the ledger is unreachable when the bot starts, it makes no proposals and retries once a minute until it connects (`ops.pipeline_connected` event).
- `trading_system.ops`: scheduler (daily jobs recorded as `ops.job.*` events, so restarts never double-run and a sleeping PC catches up once; `ops.resumed` alert), send-only Telegram alerts with de-duplication and recovery notes, health checks (database, schema, bot ping, decisions, ledger/Freqtrade consistency, fundamentals sources, emergency stop, breaker, backups), Freqtrade SQLite backups, the daily paper-trading report (`reports/daily/`, Telegram summary, 8-week dry-run clock) and the drift pause (owner decision: pause entries and alert; status unchanged; `strategy clear-pause`). Values in `config/ops/ops.yaml` (D-38, D-39).
- CLI: `python -m trading_system db setup`, `ops run | status | report --date`, `strategy clear-pause`.
- Promotions now store the holdout metrics (used for the drift drawdown reference).
- No change to risk limits, pairs, strategy statuses or owner decisions. No live trading.

## 2026-12-11 — Phase 6 intelligence foundation (uncommitted, branch feat/phase-6-intelligence)
- Fundamentals (owner decision: free sources plus curated files): `intelligence.fundamentals` with block-only rules for macro release windows, large token unlocks and exchange delisting/monitoring notices; every observation carries `known_at` (point-in-time). Policy and sources in `config/fundamentals/`; macro calendar 2026–2027 generated from official BLS and Federal Reserve schedules (`scripts/build_macro_calendar.py`). Ledger table `fundamental_assessments` (migration 0003).
- `python -m trading_system fundamentals refresh`: keyless cache of Binance delisting announcements (`user_data/fundamentals/announcements.json`).
- The pipeline fills `FUNDAMENTAL_BLOCK` from real assessments: dry-run treats a missing, stale or unreadable source as UNKNOWN (blocks); research backtests use only what was known at each candle and report coverage.
- Correlation: `portfolio.correlation` (30-day 1h returns); `RiskGate.assess(..., correlations=)`; an open trade without a value counts as fully correlated. Limit 0.8 unchanged (D-25).
- Promotion workflow: `python -m trading_system strategy status | mark-backtested | promote | suspend | retire` (owner only, reason required). `promote` re-checks the in-sample gate and the first-use holdout against `config/intelligence/promotion.yaml`, which ships unapproved (`approved_sha256: null`, D-31); the approval is the hash of the exact thresholds, so changing one withdraws it. Holdout first use is per strategy version. Validation reports add `code_hash`, a stressed holdout run and holdout evidence. Dry-run ranking uses only evidence stored with a promotion.
- Evaluation reports (change nothing): `python -m trading_system evaluate regime | trades | capital`; walk-forward harness for future regime models (`intelligence.evaluation`).
- `Ledger.recorded_since` works for system events.
- No change to risk limits, pairs or owner decisions. Strategy statuses unchanged (all DRAFT).

## 2026-12-11 — Phase 5 research and simulation workflow (uncommitted, branch feat/phase-5-simulation)
- Risk engine 1.1.0: research mode (DRAFT/BACKTESTED strategies eligible only in a dry-run backtest); `RiskGate.research`.
- `trading_system.features` (indicators, feature set 1.0.0), `intelligence.regime` (rule set 1.0.0, provisional thresholds in `config/intelligence/regime.yaml`), `intelligence.selection` (selection, ranking, evidence), `strategies` (three DRAFT baselines and the registry, `config/strategies/*.yaml`), `portfolio.snapshot`.
- Breaker reset stores `peak_baseline` (owner decision D-27, "reset sets a new peak"); CLI prints it.
- `ConductorStrategy` runs the pipeline: entries only through `RiskGate.assess`, custom stop and exits independent of the ledger, fills mirrored into the ledger; stoploss backstop −5% (was an unreachable placeholder).
- `ProposalSource.decision_for` now receives the decision time.
- `python -m trading_system validate` (report + evidence file + holdout log); `config/intelligence/research.yaml` (backtest spread and slippage assumptions).
- CI: 95% branch coverage gate on the research modules; risk stays at 100%.
- Runbook: download 1h only; validation commands.
- Final review fixes: dry-run selection reads each strategy's current status from the ledger (a VALIDATED strategy can now be selected); research ranking sees every pair at a candle (no pair-order bias in backtests); a portfolio snapshot every candle (daily/weekly loss and peak); Sharpe/Sortino when data starts mid-day; `validate` refuses to report without a research ledger.
- No change to risk limits, pairs or owner decisions. Strategy statuses unchanged (all DRAFT).

## 2026-12-11 — Phase 4 risk engine (uncommitted, branch feat/phase-4-risk-engine)
- `trading_system.risk`: check catalogue, position sizing, pure deterministic evaluator (engine 1.0.0), emergency stop and drawdown breaker controls, `RiskGate` with ledger audit and fail-closed behaviour.
- Risk config: new provisional keys `spread_limit`, `slippage_limit` (owner decision 0.1%), `round_trip_fee`, `consecutive_loss_limit`, `consecutive_loss_cooldown_hours`, `data_grace_seconds`; existing limits unchanged; config hash pinned in a test.
- Ledger: `latest_event`, `earliest`, `current_positions` queries.
- CLI: `python -m trading_system risk status | emergency-stop | breaker-reset`.
- `ConductorStrategy` asks the risk bridge for stake and entry; still zero trades (no proposals until Phase 5).
- CI: 100% branch coverage gate on `trading_system.risk`.
- No change to existing risk limits, pairs, strategies or owner decisions.

## 2026-12-11 — Phase 3 core domain and ledger (uncommitted, branch feat/phase-3-domain-ledger)
- `trading_system.domain`: frozen, validated records for the core models; strategy and order lifecycle rules.
- Append-only ledger schema (migration 0002) with database triggers; `Ledger` API with idempotent proposals, no-look-ahead check and decision lineage.
- CI: PostgreSQL 17 job; `pipefail` for piped pytest steps (the contract job could previously hide a failing test).
- No change to risk limits, pairs, strategies or owner decisions.

## 2026-12-11 — Phase 2 Freqtrade dry-run foundation (uncommitted, branch feat/phase-2-freqtrade)
- Freqtrade dry-run config and reviewed pair allowlist (D-15 proposal); `freqtrade` dependency group pinned to 2026.11.
- Guard on Freqtrade's merged config (D-19 implemented); `ConductorStrategy` (no entries, fail-closed); contract tests on the real backtester with offline fixtures.
- OHLCV data quality checker + CLI; pandas/pyarrow added as runtime dependencies.
- Docker: strategy and config in the image, `freqtrade` compose service (127.0.0.1:8080), extended smoke test; CI contract job.
- Owner runbook for Windows (`docs/OPERATIONS_RUNBOOK.md`).
- Final review fixes: launcher validates the merged config before `freqtrade trade` starts (Freqtrade strips credentials and builds the exchange before loading the strategy); guard also refuses non-static pairlists, other credential fields incl. `ccxt_*config`, a paper wallet other than the owner's 100 USDT, and placeholder/short FreqUI logins; data checker now flags any zero volume, invalid OHLC values, unclosed/future and misaligned candles, missing columns, and (with `--allowlist`) pairs without data; contract test proves the entry gate alone blocks trades; docs state the guard's limits.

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

# Project Status

**Status (verified fact, GitHub `main` at f9f2d4a, 2026-12-11):** Phases 0 to 7 are merged into `main` (PRs #1 to #7, CI green). Development, backtesting and dry-run only; every strategy is DRAFT, so the dry-run bot makes zero trades until the owner promotes one. A Phase 7 setup fix (app role password, `scripts/init_env.ps1`) is prepared and awaiting owner approval. **Repository:** melsiesytech/binance-ai-trading-system (private).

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

## Phase 1 implementation status (verified 2026-12-11, merged into main in PR #1)

**Implemented and tested**
- 119 automated tests pass on Python 3.12, 3.13 and 3.14; ruff and mypy clean; `pip-audit`: no known vulnerabilities.
- Paper-only safety flags (missing → safe default; present → must be exactly false-like; conflicts refused), validated provisional risk config, secret-redacting JSON logs, SQLite/PostgreSQL engine with Alembic baseline, `python -m trading_system health`.
- Docker image built from the repository Dockerfile and smoke-tested (`scripts/docker_smoke.sh`) on **linux/amd64** and **linux/arm64** (QEMU emulation): Python 3.14.10, Freqtrade 2026.11 intact, `pip check` clean, Freqtrade's dependency versions unchanged (only our 6 packages added), health check healthy after migration, unsafe flag refused.

**Not implemented (required later)**
- Freqtrade configuration, dry-run and credential checks, `FREQTRADE__*` override checks (Phase 2, D-19).
- `ConductorStrategy` and its fail-closed wrappers; risk engine (Phase 2 and 4).

**Verification limits**
- Local Docker builds ran in the development sandbox with a temporary build file that only adds the sandbox's TLS proxy certificate; the repository Dockerfile itself is built unmodified by the CI docker job, which passes on `main`.
- arm64 was tested under QEMU emulation, not on real ARM hardware.

## Phase 2 implementation status (2026-12-11, merged into main from feat/phase-2-freqtrade)

**Implemented and tested offline**
- Freqtrade 2026.11 dry-run config (`config/freqtrade/config.json`): Binance Spot, 100 USDT paper wallet, one open trade, 1h, proposed 8-pair allowlist, API on 127.0.0.1.
- Guard on Freqtrade's merged config, run by a launcher before `freqtrade trade` starts and again inside the `ConductorStrategy` constructor; refuses unsafe files and `FREQTRADE__*` overrides. Limits (other strategies, `docker run` outside compose) are listed in `SECURITY_SPECIFICATION.md`.
- `ConductorStrategy`: no signals; every entry refused; fail-closed wrappers. Contract tests on the real Freqtrade backtester: 0 trades even when signalling every candle or when the decision code crashes; Freqtrade's own fail-open behaviour pinned.
- OHLCV data quality checker and `python -m trading_system data-quality` (with `--allowlist`, pairs without data fail the check).
- Docker image with strategy and config; compose `freqtrade` service on 127.0.0.1:8080; smoke tests on amd64 and arm64; CI contract job on Python 3.14.

**Not yet verified**
- Real Binance data download, data quality, backtest and dry-run start on the owner's Windows computer (runbook: `docs/OPERATIONS_RUNBOOK.md`).
- Verified afterwards: PR 2 merged with CI green. Owner-reported on 2026-12-11 (Windows, Docker Desktop 4.101.0): data download for 8 pairs without errors, `data-quality` on 1h all OK (no gaps, no duplicates), backtest 2025-01-01 to 2025-12-01 with 0 trades. Not yet reported: the dry-run start (runbook §4/§8) and the date range of each data file (`list-data --show-timerange`).

## Phase 3 implementation status (2026-12-11, merged into main from feat/phase-3-domain-ledger)

**Implemented and tested**
- Domain records for all core models (`trading_system.domain`), with lifecycle rules for strategy status and order status.
- Append-only ledger (migration 0002): 15 new tables plus `system_events`, foreign keys, enum checks, unique proposal keys, update/delete triggers.
- `Ledger` API: record, get, latest, lineage; idempotent proposals; no-look-ahead check on feature snapshots.
- Tests on SQLite and on PostgreSQL 17 (local container); new CI `postgres` job. CI jobs that pipe pytest output now use `pipefail`, so a failing test can no longer be hidden.

**Not yet**
- Nothing writes to the ledger at runtime yet: the risk engine (Phase 4) and the pipeline (Phase 5) will.

## Phase 4 implementation status (2026-12-11, merged into main from feat/phase-4-risk-engine)

**Implemented and tested**
- Deterministic risk engine (`trading_system.risk`): position sizing, all 24 mandatory checks plus `RISK_ENGINE_FAULT`, outcomes APPROVED / REJECTED / DEFERRED / REQUIRES_REVIEW (worst failed check wins). 100% branch coverage, enforced in CI.
- Emergency stop and latched drawdown breaker as ledger events, owner CLI commands with a required reason.
- `RiskGate`: context from the ledger, decision recorded before returning, retries get the stored decision, any fault rejects.
- Freqtrade wiring: stake = approved notional; final amount × rate re-checked; Freqtrade's own stake bump refused (contract tests on the real backtester).
- New provisional risk keys: spread 0.15%, slippage 0.1% (owner decision), fee 0.2%, 3-loss / 24 h cooldown, 120 s data grace. Existing limits unchanged.

**Not yet**
- Nothing proposes trades (Phase 5), so the bot still makes zero trades; correlation data (Phase 6).

## Phase 5 implementation status (2026-12-11, merged into main from feat/phase-5-simulation)

**Implemented and tested** (verified fact: unit, integration on SQLite and PostgreSQL, and contract tests on the real Freqtrade 2026.11 backtester)
- End-to-end research workflow: closed 1h candles → features (4h context resampled from 1h) → rule-based regime with confidence and abstention → three DRAFT baseline strategies → selection and ranking → portfolio snapshot → `RiskGate` → simulated fill → ledger, with full lineage for every decision.
- Research mode: DRAFT strategies may trade only in a dry-run backtest; dry-run stays strict (owner decision). Each research run writes its own ledger under `user_data/research/`.
- Exits and stops use only the trade and the analysed candles, never the ledger or the gate; a −5% Freqtrade stop is the backstop.
- Breaker reset sets a new peak (D-27, owner decision).
- `python -m trading_system validate` writes the validation report and the evidence file.

**Not yet**
- No real-data results: the sandbox cannot reach Binance. The owner runs `validate` (runbook §3) and sends the reports back.
- No strategy is validated, so dry-run still makes zero trades. Promotion needs the owner's logged decision (the D-31 thresholds were replaced by gate v2 in Phase 8).
- Correlation data and ML models (Phase 6).

## Phase 6 implementation status (2026-12-11, merged into main from feat/phase-6-intelligence)

Owner roadmap, Phase 6 = regime detection, opportunity ranking, strategy selection, portfolio intelligence.

**Implemented and tested** (verified fact: unit, integration on SQLite and PostgreSQL, and contract tests on the real Freqtrade 2026.11 backtester)
- Block-only fundamentals (owner decision 2026-12-11: free sources plus curated files) wired into `FUNDAMENTAL_BLOCK`; point-in-time in backtests, fail closed in dry-run.
- Pair correlation reaches the risk gate.
- Owner-only promotion workflow; dry-run evidence only from promotions.
- Evaluation reports for regimes, ranking calibration, strategy results by regime and capital use; walk-forward harness.

**Not yet**
- The announcements endpoint is an assumption (the sandbox cannot reach binance.com); the owner checks `fundamentals refresh` on their computer.
- Macro calendar covers 2026–2027 only; earlier backtests report macro as "not covered".
- Token unlocks file is empty and must be curated weekly (D-33).
- Superseded in Phase 8: the old promotion thresholds (D-31) are replaced by evidence gate v2, which is unsigned (D-42); no strategy can be promoted until the owner signs it.
- No ML model: only the harness and the rule baseline (by design).

## Phase 7 implementation status (2026-12-11, merged into main from feat/phase-7-continuous-paper)
- **Verified fact (tests):** restart recovery (bot without ledger makes no proposals and reconnects), app role cannot update/delete/truncate/alter/drop (PostgreSQL), scheduler catch-up and restart behaviour, Telegram send-only and token never logged, health checks, SQLite backup consistency, ledger dump/restore with the real sidecar script, daily report numbers at the Cairo day boundary. (The drift pause/clear and its tests were removed in Phase 11: the governance job replaced it, D-39.)
- **Not verified here:** Docker Desktop autostart, Windows sleep behaviour and real Telegram delivery (owner's PC); the 8-week dry-run itself (starts after a promotion).
- **Owner decisions:** PC now, server later (D-03); drift → pause entries and alert (D-39). Provisional ops values in D-38.

## Phase 8 implementation status (2026-12-12, merged into main from feat/phase-8-evidence-gate, PR 12)
- **Verified fact (tests):** bounds, effective trials, DSR, PBO, the gate, trial registry, holdout guard, report schema 2, promotion recomputation and refusal of old reports, calibration and signature rules.
- **Verified fact:** calibration with the provisional values fails (power 23/100), so the gate is **unsigned** and promotion is closed until the owner decides D-42.
- **Open questions:** D-42 (drawdown measure, pair share), D-43 (parallel validations), D-44 (system comparison, Phase 11), D-45 (gate hashes vs the image).

## Phase 9 implementation status (2026-12-14, branch feat/phase-9-data-platform, awaiting owner approval to merge)
- **Verified fact (tests):** archive parsing (ms and us timestamps), checksum refusal, store `known_at` views, universe rules (relisting, not padded, waits for archive), capture (no forward fill, silent pairs, uptime), disk budget, macro calendar from 2023, the import boundary and the runbook command lines.
- **Not verified here:** real downloads from data.binance.vision and the live websocket (the sandbox has no access); capture throughput at 30 pairs and uptime on the owner's PC; Docker behaviour of the new services.
- **Gate:** still unsigned (D-42 pending owner); promotion stays closed. Phase 9 does not change any strategy status, risk limit or `dry_run`.
- **Open questions:** D-55 (capture throughput). D-54 was decided by the owner on 2026-12-14: keep the 10% cost rule, accept fewer than 30 pairs. Replaced on 2026-12-24 by D-99: no cost cap.

## Phase 10 implementation status (2026-12-21, branch feat/phase-10-research-engine, not merged)
- **Verified fact (tests in the build environment):** state features are causal; blocks reproduce the old strategy signals; grammar and screener rules; trials; parity on fixed synthetic data for the three baselines; gate item 6; inbox handling; the import boundaries and a simulated trading image.
- **Verified fact (as of 2026-12-21):** CI is blocked by GitHub Actions billing (no job started), so CI has not run on this work and **both Docker images are unverified**.
- **Acceptance pending on the owner's PC** (runbook §10): image split, strategy statuses, screener throughput (target ≥ 1,000 variants per hour, not yet measured), parity on real data, trials, the parity row, the inbox.
- **Gate:** unsigned (D-42); no strategy can be promoted. Nothing here shows that any strategy is profitable.
- **Owner decision (2026-12-23, D-66, closed):** private inbox reached with a token limited to `melsiesytech/trading-research-inbox`; the runner pushes its results back to `results/` (verified fact: code and tests; not yet run on the owner's PC: needs the token in `.env`, runbook §10 step 7).
- **Open questions:** D-57 (research-only features), D-68 (risk refusals in parity), D-69 to D-71 (spec hash alignment before Phase 11, inbox duplicate detection, inbox clone size); D-42 to D-45 and D-55 from earlier phases.

## Phase 11 implementation status (2026-12-22, branch feat/phase-11-governance, not merged)
- **Verified fact (tests in the build environment):** the status state machine and transition records, rule signature and freeze reasons, suspension, reinstatement and retirement rules, the hourly ops job, owner commands, rulebook and signing refusals, the research evidence job, the library in the daily report.
- **Verified fact (measured):** the replay of the suspension rule misses its targets (seed 0: 61 detections, target at least 80; 58 false suspensions, target at most 10; seeds 1 to 4 also fail). Gate calibration still fails (D-42).
- **Consequence:** neither the gate nor the governance rules can be signed; nothing is promoted and every strategy stays DRAFT.
- **Open questions (owner):** D-82 (replay), D-42 (gate calibration); D-85 is closed (**owner decision 2026-12-22:** risk-reducing steps may run unsigned); to confirm: D-44 (system comparison deferred). D-75 changed in the final review: the owner's `strategy promote` now needs the governance signature too (verified fact).
- **Not verified:** Docker images and config mounts (CI has not run; no Docker here), real data, the owner's PC (runbook §11). Nothing here shows that any strategy is profitable.

## Phase 12 implementation status (2026-12-22, branch feat/phase-12-regime-selection, not merged)
- **Verified fact (tests in the build environment):** the volatility axis, regime cells and their use in ranking, the model ladder, artefact loading, the model lifecycle, the dry-run veto and the library and report additions.
- **Verified fact (measured, synthetic):** the model adoption calibration misses its null target (20 of 100 runs, at most 5 wanted); power 100 of 100.
- **Dormant:** nothing is signed, so no model leaves `RESEARCH`, no strategy trades and the filter and cells do nothing. Nothing here shows that any strategy or model is profitable.
- **Open questions (owner):** D-92 (adoption calibration), D-89 (scope of the regime filter), D-90 (cost penalty on top of the stressed bound), with D-42 (D-82 closed 2026-12-22).
- **Not verified:** Docker images and the `models` volume, real data, the owner's PC (runbook §12).
- **Owner decision (2026-12-22, D-82):** redesign the suspension rule and re-test, targets unchanged. **Verified fact (code and tests):** the CUSUM shortfall rule replaces the percentile rule (`GOVERNANCE_CODE_VERSION` 12.1). **Verified fact (measured, synthetic):** replay seed 0: 82 detections (at least 80), 10 false suspensions (at most 10), passes; over seeds 0 to 99 both targets hold in 43 of 100 (mean 81.46 and 9.42). **Owner decision (2026-12-22, D-82, closed):** the replay is judged on the mean over 100 replays; **verified fact (measured):** mean 81.46 detections and 9.42 false suspensions over seeds 0 to 99, 43 of 100 seeds passing on their own; the `governance_replay` evidence passes. Fix wave (verified fact, code and tests): live suspension judges the highest tally since trade 20 (first crossing, as the replay), `threshold_sd` in (0, 100] and `bar_r` in [−1, 1], the research reference and promotion need the rules' 30 reference trades, the library shows the ACTIVE filter, a failed ACTIVE-model retirement is a de-duplicated condition. The rules still cannot be signed (D-92, D-42).

## Pre-signing rules status (2026-12-22, not merged)
- **Owner decisions (2026-12-22):** D-42 (gate), D-89 (accepted as built), D-90 (no second cost deduction), D-92 (pooled gain for models).
- **Verified fact (measured, synthetic):** gate, three calibrations of 1,000 runs per scenario (null single / best-of-50 / clustered, at most 50 each; power, at least 800): seed 0: 10 / 0 / 14 and 850; seed 1000: 6 / 0 / 15 and 816; seed 2000: 9 / 0 / 12 and 864. Model adoption: 1, 1 and 4 false adoptions and 93, 95 and 87 true ones of 100. Nothing here shows that any strategy or model is profitable.
- **Not signed.** `approved_sha256` and `calibration_sha256` are null: the owner calibrates and signs (runbook §11). Until then nothing is promoted.
- **Consequence:** the three baseline strategies cannot use the new 12-month holdout for about six months, and existing validation reports must be made again.
- **Not verified:** Docker images, real data, the owner's PC.

## Signed rules (2026-12-23)
- **Owner action (2026-12-23):** the owner calibrated on their PC (seed 0, 1,000 runs: 10 / 0 / 14 false passes, 850 real edges passed) and signed the governance rules and the gate. `governance status` there showed `signed` and `gate_signed` true and `frozen` empty.
- **Verified fact (code):** the hash lines match the shipped rules, thresholds and risk values, and the rulebook is current with the calibration result in `docs/evidence/`.
- **Consequence:** the hourly job may move strategies forward by the rules, up to `PAPER`. `dry_run` and the risk limits are unchanged; there is no live trading. Nothing here shows that any strategy is profitable.

## Next milestone
Phase 12 follows after its final whole-branch review and the owner's approval (acceptance: runbook §12). Merge of Phase 10 after the final branch review and CI, then the owner's acceptance (runbook §10); Phase 11 follows after its final whole-branch review and the owner's approval. Still open: the first full 1h download on the owner's PC (runbook §9), capture throughput (D-55), validation reports made again under the signed gate (runbook §3). The live-readiness assessment (Phase 13) stays separate, blocked on D-09/D-10 and needs explicit owner authorisation. **Owner decision:** D-54 is decided (keep the 10% cost rule, accept fewer than 30 pairs).

# Phase 8 Evidence Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the point-estimate promotion thresholds (D-31) with a statistically sound, self-calibrated evidence gate: trial registry, confidence bounds in R, multiple-testing deflation, a guarded holdout, a one-slot system check, and null/power tests that prove the gate works before anyone can sign it.

**Architecture:** A new pure package `trading_system.evidence` (no Freqtrade import, no ledger writes except through `Ledger`) holds the statistics, gate, trial registry, holdout guard and calibration harness. `integrations/freqtrade/validation.py` feeds it (its existing Freqtrade backtest is already the one-slot system run: `max_open_trades = 1`, 100 USDT, real `ConductorStrategy` and risk engine). `strategies/promotion.py` switches from `promotion.yaml` to the new gate. Nothing in the trading loop, risk engine, risk limits or Freqtrade config changes.

**Tech Stack:** Python 3.12–3.14, numpy, pandas, scipy (`scipy.stats`, `scipy.cluster.hierarchy`), pydantic, SQLAlchemy + Alembic, pytest. scipy is new: add it to `pyproject.toml` and `uv.lock`.

**Spec:** `docs/superpowers/specs/2026-12-12-autonomous-research-design.md` (sections 4, 4a, 6.3 trial registry/effective trials/families, 6.4, 8). Companion: assessment doc https://claude.ai/artifact/MbQg3tED8MjbDUSwPHe6bK.

## Global Constraints

- No change to `config/risk/*`, `config/freqtrade/*`, the risk engine, `ConductorStrategy` entry/exit logic, or `dry_run`. The gate *reads* `config/risk/provisional.yaml` `max_drawdown` ("0.05"); it never writes it.
- All gate numbers live in `config/intelligence/gate.yaml`, labelled provisional, `approved_sha256: null`, `calibration_sha256: null`.
- Gate values (spec 6.4): in-sample trades ≥ 300; holdout trades ≥ 30; in-sample expectancy one-sided 95% lower bound > 0 R at 2× fees, 3× slippage; DSR probability ≥ 0.95 (≥ 0.975 when family < 16 variants); PBO ≤ 0.2 with 16 CSCV splits; holdout expectancy > 0 and one-sided 80% lower bound > 0 at stressed costs; ≤ 10 holdout accesses per window; one access per spec hash; ≥ 60% of 3-month windows positive; ±20% single and pairwise perturbations keep the lower bound ≥ 0; no trade > 10% of net R; no pair > 30% of net R; one-slot max drawdown ≤ 0.8 × risk `max_drawdown`; one-slot expectancy one-sided 80% lower bound > 0; candidate must not lower system expectancy nor raise its max drawdown vs the current VALIDATED set (vs cash when empty).
- Calibration targets: zero-edge strategies pass ≤ 5 of 100 runs (single trial and best-of-50); planted 0.2 R edge over 400 in-sample trades passes ≥ 80 of 100.
- The gate cannot be signed unless `calibration_sha256` equals the hash of the current thresholds and that calibration passed.
- Bootstrap resamples whole UTC calendar weeks (Monday start), all pairs together. Seeded and deterministic.
- Effective trials: hierarchical clustering of variants' daily R series, average linkage, distance sqrt((1 − ρ)/2), cut at 0.5.
- Family = (entry-trigger type, sorted set of filter types). For the three current hand-written strategies, family = strategy key.
- Runs made before Phase 8 count as one trial each (owner decision). The holdout is untouched (D-32 unspent).
- Ledger stays append-only; new tables get the app role's SELECT/INSERT via the existing `db setup` grants.
- CLAUDE.md: no commits or pushes without owner approval; one approval at the end, as in Phases 5–7.

## Review Focus

- A report from before Phase 8 (no per-trade R list) given to `strategy promote` must be refused with a clear reason, not crash. → Task 7 test.
- Fewer than 2 calendar weeks of trades: the bootstrap must return "insufficient" (verdict INSUFFICIENT), not a misleading bound. → Task 1 test.
- Trades with missing `risk_usdt` (no R): excluded and counted in the report; if more than 5% are missing, the verdict is INSUFFICIENT. → Task 4 test.
- A second `validate --holdout` of the same spec hash, or the 11th access in a window: refused before any backtest runs, and the refusal is recorded. → Task 5 test.
- Editing any threshold in `gate.yaml` after signing voids both the signature and the calibration. → Task 6 test.

---

### Task 1: R statistics with weekly block bootstrap

**Files:**
- Create: `src/trading_system/evidence/__init__.py`, `src/trading_system/evidence/stats.py`
- Modify: `pyproject.toml`, `uv.lock` (add `scipy`)
- Test: `tests/unit/evidence/test_stats.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class TradeR: pair: str; closed: datetime; r: float`; `class Insufficient(Exception)`; `expectancy_lower_bound(trades: Sequence[TradeR], confidence: float, *, n_boot: int = 10_000, seed: int = 0) -> float` (raises `Insufficient` when < 2 distinct weeks); `daily_r(trades: Sequence[TradeR], start: datetime, end: datetime) -> pd.Series` (R summed per UTC day, zero-filled).

- [ ] **Step 1: Write failing tests** — `test_constant_r_bound_equals_value` (all r = 0.5 over 10 weeks → bound == 0.5 ± 1e-12); `test_zero_mean_bound_is_negative` (r alternating +1/−1, 40 weeks → bound < 0); `test_seeded_is_deterministic`; `test_weeks_resampled_whole` (week A: 50 trades of +1, week B: 50 trades of −1 → the bootstrap distribution of the mean takes only values in {−1, 0, +1}); `test_single_week_is_insufficient` (raises `Insufficient`); `test_daily_r_zero_fills`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/evidence/test_stats.py -v` — expect FAIL (module missing).
- [ ] **Step 3: Implement** in `stats.py`: group trades by `pd.Timestamp(closed).to_period("W-SUN")`; resample week indices with replacement (`np.random.default_rng(seed)`), mean R over the resampled trades, take the `(1 − confidence)` percentile.
- [ ] **Step 4: Run** the same command — expect PASS.
- [ ] **Step 5: Commit** (held until owner approval per CLAUDE.md; stage only).

### Task 2: Overfitting statistics: DSR, effective trials, PBO

**Files:**
- Create: `src/trading_system/evidence/overfit.py`
- Test: `tests/unit/evidence/test_overfit.py`

**Interfaces:**
- Produces: `probabilistic_sharpe(sr: float, n_obs: int, skew: float, kurtosis: float, sr_benchmark: float = 0.0) -> float`; `deflated_sharpe_probability(sr: float, n_obs: int, skew: float, kurtosis: float, n_trials: int, sr_variance: float) -> float`; `effective_trials(daily: pd.DataFrame) -> int` (columns = variants); `pbo_cscv(daily: pd.DataFrame, splits: int = 16) -> float`.

- [ ] **Step 1: Write failing tests** — `test_psr_known_value` (sr=0.1, n=250, skew=0, kurt=3 → `scipy.stats.norm.cdf(0.1*sqrt(249))` within 1e-9); `test_dsr_equals_psr_for_one_trial` (n_trials=1, sr_variance=0); `test_dsr_falls_with_more_trials` (n_trials 1 → 100, same sr: strictly decreasing); `test_effective_trials_identical_columns_is_one` (10 copies); `test_effective_trials_independent_noise_is_n` (10 seeded noise columns, 2,000 days → 10); `test_pbo_noise_near_half` (20 noise columns, 1,000 days → 0.3 ≤ PBO ≤ 0.7); `test_pbo_true_edge_low` (one column with drift 3σ/√days above the rest → PBO ≤ 0.1); `test_pbo_needs_even_splits` (odd `splits` → `ValueError`).
- [ ] **Step 2: Run** `uv run pytest tests/unit/evidence/test_overfit.py -v` — FAIL.
- [ ] **Step 3: Implement.** DSR per Bailey & López de Prado (2014): benchmark SR₀ = √V·((1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))), γ = 0.5772156649, then PSR(SR₀). For N = 1 use SR₀ = 0. Effective trials: `scipy.cluster.hierarchy.linkage(squareform(dist), "average")`, `fcluster(..., t=0.5, criterion="distance")`, count clusters. PBO: CSCV over `itertools.combinations(range(splits), splits//2)`, logit of the in-sample-best variant's out-of-sample relative rank, PBO = share of logits ≤ 0.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** (staged).

### Task 3: Trial registry and holdout access in the ledger

**Files:**
- Create: `src/trading_system/domain/research.py`, `src/trading_system/persistence/migrations/versions/0004_research_trials.py`, `src/trading_system/evidence/trials.py`
- Modify: `src/trading_system/persistence/models.py` (`LEDGER_RECORDS` += `"research_trials"`, `"holdout_accesses"`)
- Test: `tests/integration/test_research_trials.py`

**Interfaces:**
- Produces: `class ResearchTrial(Record)`: `spec_hash: Sha256Hex; strategy_key: Slug; version: SemVer; config_hash: Sha256Hex; family: str; data_from: UtcDatetime; data_to: UtcDatetime; engine: Literal["freqtrade", "screener", "imported"]; selecting: bool; metrics: dict[str, Any]; daily_r_path: str | None; daily_r_sha256: Sha256Hex | None`. `class HoldoutAccess(Record)`: `spec_hash: Sha256Hex; window_start: UtcDatetime; window_end: UtcDatetime; granted: bool; reason: str`. `spec_hash(strategy_key: str, version: str, config_hash: str, code_hash: str) -> str`; `register_trial(ledger: Ledger, trial: ResearchTrial) -> ResearchTrial`; `selecting_trials(ledger: Ledger, family: str | None = None) -> list[ResearchTrial]`; `import_legacy_reports(ledger: Ledger, report_dir: Path, now: datetime) -> int` (one `engine="imported"`, `selecting=True` trial per existing report JSON; idempotent by `spec_hash` + report file name).

- [ ] **Step 1: Write failing tests** (run on SQLite and PostgreSQL via `ledger_url`): `test_register_and_list_trials`; `test_non_selecting_trials_excluded`; `test_import_counts_each_legacy_report_once` (two report JSONs, imported twice → 2 trials); `test_app_role_cannot_update_trials` (Postgres only, following `test_app_role.py`); `test_migration_0004_up_down`.
- [ ] **Step 2: Run** `uv run pytest tests/integration/test_research_trials.py -v` — FAIL.
- [ ] **Step 3: Implement** records, migration (tables, FK-free, indexes on `spec_hash`, `family`, `window_start`), and functions. `spec_hash` = sha256 of the four values joined by `\n`.
- [ ] **Step 4: Run** — PASS on both databases.
- [ ] **Step 5: Commit** (staged).

### Task 4: Gate configuration and evaluation

**Files:**
- Create: `config/intelligence/gate.yaml`, `src/trading_system/evidence/gate.py`
- Test: `tests/unit/evidence/test_gate.py`

**Interfaces:**
- Consumes: Task 1 `TradeR`, `expectancy_lower_bound`, `Insufficient`; Task 2 functions.
- Produces: `class GateConfig(BaseModel)` (strict, Decimal values, every number in Global Constraints, plus `approved_sha256: str | None`, `calibration_sha256: str | None`), `thresholds_sha256(self) -> str` (hash excludes the two sha fields), `load_gate(path: Path) -> GateConfig`; `@dataclass class GateInputs`: `in_sample: list[TradeR]; in_sample_stressed: list[TradeR]; holdout_stressed: list[TradeR] | None; windows_r: list[float | None]; perturbation_bounds: list[float]; family_daily: pd.DataFrame; all_selecting_daily: pd.DataFrame; family_size: int; one_slot: OneSlotResult; baseline: OneSlotResult | None; missing_r_share: float`; `@dataclass class OneSlotResult: trades: list[TradeR]; max_drawdown: float`; `class Verdict(StrEnum): PASS, FAIL, INSUFFICIENT`; `@dataclass class GateVerdict: verdict: Verdict; checks: list[dict[str, Any]]` (each `{check, threshold, measured, passed}`); `evaluate_gate(inputs: GateInputs, cfg: GateConfig, risk_max_drawdown: Decimal) -> GateVerdict`.

- [ ] **Step 1: Write failing tests** — one test per check with a minimal passing `GateInputs` fixture and one field flipped: `test_too_few_trades_is_insufficient` (299 trades); `test_lower_bound_must_be_positive`; `test_dsr_uses_effective_not_raw_trials` (50 identical selecting columns → passes where 50 independent noise columns fail); `test_small_family_needs_stricter_dsr` (family_size 15, DSR 0.96 → FAIL); `test_pbo_above_limit_fails`; `test_holdout_needs_point_and_80pct_bound`; `test_missing_holdout_fails`; `test_windows_60pct_positive`; `test_perturbation_bound_negative_fails`; `test_single_trade_share_over_10pct_fails`; `test_single_pair_share_over_30pct_fails`; `test_one_slot_drawdown_limit_is_80pct_of_risk_limit` (risk 0.05: 0.041 FAIL, 0.039 PASS); `test_candidate_must_not_worsen_baseline`; `test_empty_baseline_compares_with_cash`; `test_missing_r_over_5pct_is_insufficient`; `test_thresholds_hash_ignores_signatures`; `test_gate_yaml_loads_and_is_unsigned`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/evidence/test_gate.py -v` — FAIL.
- [ ] **Step 3: Implement** `evaluate_gate`: sample checks first (any short → INSUFFICIENT), then every other check; verdict PASS only if all pass. Parity (spec item 6) is recorded as `"not applicable: Freqtrade-only evidence"` until Phase 10.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** (staged).

### Task 5: Holdout guard replaces the holdout log file

**Files:**
- Create: `src/trading_system/evidence/holdout.py`
- Modify: `src/trading_system/integrations/freqtrade/validation.py` (remove `HoldoutLog`; use the guard)
- Test: `tests/integration/test_holdout_guard.py`, update `tests/unit/integrations/test_validation.py`

**Interfaces:**
- Consumes: Task 3 `HoldoutAccess`, `spec_hash`.
- Produces: `@dataclass(frozen=True) class HoldoutWindow: start: datetime; end: datetime`; `current_window(anchor_end: datetime, now: datetime, span: timedelta = timedelta(days=182)) -> HoldoutWindow` (window end rolls forward in whole quarters of 91 days from `anchor_end`); `anchor_end(ledger: Ledger, now: datetime) -> datetime` (first call records a `holdout.anchored` system event with `now` truncated to the day; later calls return it); `class HoldoutRefused(ValueError)`; `request_access(ledger: Ledger, spec: str, window: HoldoutWindow, now: datetime, max_per_window: int) -> HoldoutAccess` (records granted or refused; raises `HoldoutRefused` when refused); `import_holdout_log(ledger: Ledger, path: Path) -> int` (existing `holdout-log.jsonl` lines become granted accesses in the window they fall in).

- [ ] **Step 1: Write failing tests** — `test_first_access_granted_second_refused`; `test_eleventh_access_in_window_refused`; `test_window_rolls_quarterly` (anchor + 92 days → new window, counter resets); `test_refusal_recorded_before_backtest` (validate with a refused holdout runs no backtest: patch `run_backtest` and assert not called); `test_anchor_is_fixed_on_first_use`; `test_legacy_log_imported`.
- [ ] **Step 2: Run** `uv run pytest tests/integration/test_holdout_guard.py tests/unit/integrations/test_validation.py -v` — FAIL.
- [ ] **Step 3: Implement**; `run_validation` computes `split` from `current_window(...)` instead of `end − HOLDOUT`, and calls `request_access` before the holdout backtests.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** (staged).

### Task 6: Calibration harness and signing

**Files:**
- Create: `src/trading_system/evidence/calibration.py`
- Modify: `src/trading_system/__main__.py` (new `evidence` command group)
- Test: `tests/unit/evidence/test_calibration.py`, `tests/integration/test_evidence_cli.py`

**Interfaces:**
- Consumes: Task 4 `GateConfig`, `GateInputs`, `evaluate_gate`.
- Produces: `synthetic_inputs(edge_r: float, n_trades: int, rng: np.random.Generator, *, pairs: int = 8, years: float = 3.0) -> GateInputs` (fixed-R outcomes +2 / −1 with win probability `(1 + edge_r) / 3`, timestamps uniform over the period, holdout of ≥ 30 trades from the same process, one-slot result derived from the same trades, empty baseline); `@dataclass class CalibrationResult: null_single_pass: int; null_best_of_50_pass: int; power_pass: int; runs: int; thresholds_sha256: str; passed: bool`; `calibrate(cfg: GateConfig, risk_max_drawdown: Decimal, runs: int = 100, seed: int = 0) -> CalibrationResult`; `sign_gate(path: Path, result_path: Path) -> str` (writes `approved_sha256` only if the stored result `passed` and its `thresholds_sha256` equals the current one).
  CLI: `python -m trading_system evidence calibrate [--runs 100] --out reports/calibration` (writes JSON + Markdown, sets `calibration_sha256` in `gate.yaml` only on pass); `evidence sign` (owner; refuses as above); `evidence trials [--family F]`; `evidence import-legacy --reports reports/validation` (Task 3 and Task 5 imports).

- [ ] **Step 1: Write failing tests** — `test_loose_gate_fails_null_calibration` (a gate with lower-bound confidence 0.5 and no DSR passes > 5 null runs → `passed False`); `test_null_best_of_50_selects_max_sharpe_variant` ; `test_power_counts_planted_edge_passes`; `test_calibration_is_deterministic`; `test_sign_refused_without_calibration`; `test_sign_refused_after_threshold_edit` (edit one value after calibration → refused); `test_cli_calibrate_writes_report`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/evidence/test_calibration.py tests/integration/test_evidence_cli.py -v` — FAIL.
- [ ] **Step 3: Implement.** Best-of-50 null: 50 zero-edge variants with independent noise, the one with the highest in-sample Sharpe is gated with `all_selecting_daily` = all 50.
- [ ] **Step 4: Run** — PASS. Then run `uv run python -m trading_system evidence calibrate --runs 100 --out /tmp/cal` with the spec thresholds and record the result in the Phase 8 report. **If it does not pass, do not change the test**: report which target failed for the owner's decision on thresholds or data requirements.
- [ ] **Step 5: Commit** (staged).

### Task 7: Validate produces gate inputs; promotion uses the new gate

**Files:**
- Modify: `src/trading_system/integrations/freqtrade/validation.py`, `src/trading_system/strategies/promotion.py`, `src/trading_system/__main__.py`
- Delete: `config/intelligence/promotion.yaml` (D-31 replaced, owner decision)
- Test: `tests/unit/integrations/test_validation.py`, `tests/unit/strategies/test_promotion.py`, `tests/integration/test_promotion_flow.py`, `tests/contract/test_validation_contract.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: report JSON gains `"schema": 2`, `"trades_r"` (list of `{pair, closed, r}` for base, stressed, holdout-stressed), `"daily_r_path"`, `"perturbations"` (single and pairwise ±20%, each with its lower bound), `"one_slot"` (`max_drawdown`, trades), `"gate_v2"` (the `GateVerdict`); every backtest registers a `ResearchTrial` (base run `selecting=True`; stressed, perturbation and holdout runs `selecting=False`). `check_promotion(report: dict[str, Any], current: StrategyDefinition, config_hash: str, cfg: GateConfig, ledger: Ledger, risk_max_drawdown: Decimal) -> list[str]` re-evaluates the gate from the report's raw trades (never trusts `gate_v2`) and refuses unless `cfg.approved_sha256 == cfg.thresholds_sha256()`.

- [ ] **Step 1: Write failing tests** — `test_report_schema_2_contains_raw_trades`; `test_every_backtest_registers_a_trial` (count = 1 base + 1 stressed + perturbations + holdout runs; exactly 1 selecting); `test_pairwise_perturbations_present` (4 params → 4×2 single + 6×4 pairwise); `test_legacy_report_refused_with_reason` ("report predates the Phase 8 gate (schema 1)"); `test_promotion_recomputes_gate_from_trades` (report with `gate_v2.verdict = PASS` but failing trades → refused); `test_unsigned_gate_refuses`; contract test: a short Freqtrade backtest produces a schema-2 report with non-empty `trades_r`.
- [ ] **Step 2: Run** the four test files with `-v` — FAIL.
- [ ] **Step 3: Implement.** One-slot system check: when the ledger has VALIDATED strategies, run two extra in-sample backtests with the research restriction set to `validated + [candidate]` and to `validated` alone (the existing `trading_system_research` section, extended from one key to a list); `baseline` is the second, `one_slot` the first. With none, `one_slot` is the candidate's own base run and `baseline` is `None` (cash). Run independent backtests through a `concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count() - 1)` unless the parallel-validation change from the Windows-setup thread has merged, in which case reuse it.
- [ ] **Step 4: Run** — PASS; then the full suite once: `uv run pytest -q` and `uv run ruff check . && uv run mypy src`.
- [ ] **Step 5: Commit** (staged).

### Task 8: Documents, rules and the owner runbook

**Files:**
- Modify: `CLAUDE.md` (status rule → "Change a risk limit or an owner decision without explicit owner approval, or a strategy's status other than under the owner-signed rule set or by explicit owner command."), `docs/BACKTESTING_AND_VALIDATION.md` (gate v2, calibration, holdout guard), `docs/OPEN_TECHNICAL_DECISIONS.md` (D-31 → replaced by gate v2; D-32 → holdout guard; new D-40 provisional gate values, D-41 calibration targets), `docs/OPERATIONS_RUNBOOK.md` (calibrate, import-legacy, validate, sign), `docs/CHANGELOG.md`, `docs/PROJECT_STATUS.md`; copy the spec and this plan to `docs/superpowers/specs/` and `docs/superpowers/plans/`.
- Test: `tests/security/test_runbook_commands.py` (new commands are listed and run inside the ops container)

- [ ] **Step 1: Write failing test** — runbook lists `evidence calibrate`, `evidence import-legacy`, `evidence sign` under `docker compose exec ops`.
- [ ] **Step 2: Run** `uv run pytest tests/security/test_runbook_commands.py -v` — FAIL.
- [ ] **Step 3: Update** the documents above.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** (staged), then ask the owner for one approval to commit and push the branch `feat/phase-8-evidence-gate`.

## Phase 8 acceptance (owner runs on the PC after merge)

1. `evidence import-legacy` registers every earlier validation run as one trial.
2. `evidence calibrate` passes (null ≤ 5/100 single and best-of-50, power ≥ 80/100) for the thresholds in `gate.yaml`, or the report names which target failed.
3. `validate --holdout` for each of the three strategies produces a schema-2 report with a verdict and confidence interval. INSUFFICIENT is an acceptable verdict.
4. One validation finishes in under 1 hour on the PC (with the index fix and parallel runs).

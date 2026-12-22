# Phase 12 Regime and Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce LOW_VOLATILITY / HIGH_VOLATILITY as a causal axis beside the trend label; keep a strategy's per-regime distinction only where its in-sample expectancy differs between regime cells at 95% confidence (Holm-corrected), otherwise merge the cells; rank with `expected_edge` = the gate's lower-bound expectancy for the candidate's regime cell; and build the ML research track (model ladder, purged and embargoed walk-forward adoption test, versioned hashed artefacts with a `ModelVersion` lifecycle under the signed rulebook, read-only loading in the trading process as a trade filter with rule fallback).

**Architecture:** The volatility label is computed in the regime classifier (trading side) from the existing causal `atr_pct` column and recorded on `RegimeClassification` (migration 0009). Regime cells and the differentiation test are a pure function in `trading_system.evidence`; promotion computes them from the validate report's in-sample stressed trades and stores them in the promotion event, which dry-run ranking reads. Training lives only in `trading_system.research.ml` (research image, `research` extra with LightGBM); it writes canonical JSON artefacts to a `models` volume and raw per-fold adoption evidence to the ledger. A new trading-side package `trading_system.models` validates, verifies and evaluates artefacts with numpy only; `governance` recomputes the adoption test from the raw evidence and moves models through their states under the same signed rule set; the Conductor pipeline applies an ACTIVE model only as a veto, falling back to the rules on any problem.

**Tech Stack:** Python 3.12–3.14, pydantic, numpy, scipy (already a dependency), SQLAlchemy ledger (migration 0009), LightGBM (research extra only, pinned through `uv.lock`), Freqtrade 2026.11 (contract tests on 3.14 only), pytest + hypothesis.

**Spec:** `docs/superpowers/specs/2026-12-12-autonomous-research-design.md` (sections 2, 3, 4a items 2, 4 and 6, 6.2a, 6.3, 6.4 items 2 and 4, 6.5, 6.6, 6.7, 8 row "12 Regime + ML"). Project rules: `CLAUDE.md`. Style and numbering: `docs/superpowers/plans/2026-12-22-phase-11-governance-plan.md`.

## Global Constraints

- CLAUDE.md, verbatim: never "Enable or implement live trading, use or request exchange API keys, or set `dry_run` false"; never "Let any model, strategy or LLM output reach an order without passing the risk engine"; never "Change a risk limit or an owner decision without explicit owner approval, or a strategy's status other than under the owner-signed rule set or by explicit owner command"; never "Claim a strategy is profitable without validation evidence"; never "Modify or fork Freqtrade; only `trading_system.integrations.freqtrade` and `user_data/strategies/` may import it"; always "Fail closed: errors, stale data or uncertain state → no new entry".
- No change to `config/risk/*`, `config/freqtrade/*`, `src/trading_system/risk/*` or `config/intelligence/gate.yaml`, and no change to `evidence/gate.py` (`GATE_CODE_VERSION` stays "10.0"). `approved_sha256` stays `null` in `gate.yaml` and `governance.yaml`. No task signs anything.
- Spec 6.6, verbatim: "Add the volatility labels that exist but are never produced (LOW_VOLATILITY, HIGH_VOLATILITY) as a separate axis from trend." "A strategy's regime filter is kept only if its expectancy differs between regimes at 95% confidence on in-sample data, Holm-corrected across that strategy's regime cells; otherwise the regimes are merged for that strategy." "Selection and ranking stay as built, with `expected_edge` = the gate's lower-bound expectancy for that regime cell, not the point estimate." Ladder: "rules → regularised linear/logistic models → gradient-boosted trees → sequence models (only if data volume supports them)". "Adoption test: raises the out-of-sample expectancy lower bound in ≥ 3 of 4 folds (provisional, same calibration rule as the gate)." "Models are trained only in the research image, on purged and embargoed walk-forward splits, and exported as versioned, hashed artefacts with a `ModelVersion` record (`RESEARCH → CANDIDATE → VALIDATED → ACTIVE → RETIRED`). The trading process only loads an approved artefact read-only and uses its output as a feature or filter; a missing or failing model means the rule fallback, never a trade. Model promotion follows the same signed rulebook." "LLMs never authorise trades, size positions or enforce risk."
- A model output can only remove a candidate; it never adds one, never changes a stop, size or score, and every entry still passes `RiskEngine` and `confirm_trade_entry`. No LLM SDK in any image (existing check). Models never apply in research mode (backtests, `validate`, parity).
- Training data is in-sample only: every training or adoption range ends at or before `in_sample_end(ledger, now)`; the holdout is never read for models.
- Import boundaries: `governance`, `ops`, `evidence`, `models`, `strategies`, `intelligence`, `integrations` and `user_data/strategies` never import `trading_system.research`; `research` never imports `freqtrade` or `trading_system.integrations.freqtrade`; only `__main__.py` wires them. No module outside `trading_system.research.ml` imports `lightgbm` (or `sklearn`). The trading image holds no research code and no training library (`scripts/check_trading_image.py`).
- Model artefacts are canonical JSON, never pickle or any executable format; the trading side reads them from a read-only mount and checks their sha256 on every load.
- Risk-reducing changes (a model → RETIRED) always run, signed or not. Forward model steps (RESEARCH → CANDIDATE → VALIDATED → ACTIVE) run only when `freeze_reasons(...)` is empty. Today it is not (D-42, D-82), so nothing reaches CANDIDATE; tests pin this.
- Every model status change is one ledger transaction: a `ModelTransition` row and a `SystemEvent`, under a per-strategy newest-row check.
- Python 3.12–3.14 for unit/integration tests; Freqtrade contract tests on 3.14 only. Commands: `uv run pytest …`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`. Research-extra tests need `uv sync --extra research`; tests that need LightGBM use `pytest.importorskip("lightgbm")`.
- Branch `feat/phase-12-regime-selection` (from `feat/phase-11-governance` at `fbae313`; rebase onto `main` once Phase 11 is merged). Commit steps run only under the owner's approval for executing this plan (CLAUDE.md); without it, stop at the first commit step and ask. No merge without the final whole-branch review and the owner's approval.
- Docs: every statement labelled owner decision, verified fact, recommendation, assumption or open question. New decisions D-87 to D-96 go into `docs/OPEN_TECHNICAL_DECISIONS.md` (Task 12), each doc change also into `docs/CHANGELOG.md`.

## Review Focus

- The pipeline's frame is too short for the 720-candle volatility rank (a restart with few candles, a new pair) or `atr_pct` is NaN. The label is UNCERTAIN; ranking uses the lowest edge among that trend label's cells; nothing raises into Freqtrade. → Task 1 `test_volatility_uncertain_before_warmup`, Task 5 `test_uncertain_volatility_uses_lowest_cell`.
- A validate report written before this phase (stressed rows without `regime`/`volatility`) is used for promotion. Promotion is refused with `NO_CELLS`; it never promotes with empty evidence. → Task 5 `test_report_without_cells_refused`.
- An ACTIVE model's artefact on disk is replaced or deleted. The pipeline falls back to the rules for that candle and records it; the next governance run retires the model with a critical alert. → Task 10 `test_tampered_artefact_falls_back_to_rules`, Task 9 `test_active_model_with_bad_artefact_retired`. **Superseded by D-95 (owner decision): a failing ACTIVE model never falls back to the rules; the candidate is dropped (no entry) and the fallback reason is recorded. The test names were changed to match.**
- A model input is NaN (BTC reference missing → `ref_ret_z` NaN) or the ledger write of the filter event fails. NaN → rule fallback; a failed event write → no entry for that candidate. → Task 10 `test_nan_input_falls_back`, `test_event_write_failure_blocks_entry`. **Superseded by D-95 (owner decision): a failing ACTIVE model never falls back to the rules; the candidate is dropped (no entry) and the fallback reason is recorded. The test names were changed to match.**
- The research job (or a person) trains a second ladder in the same in-sample window to mine a better fold result. Only the first ladder of a window can produce a CANDIDATE. → Task 7 `test_second_ladder_in_window_refused`, Task 9 `test_second_ladder_in_window_ignored`.

---

### Task 1: Volatility axis in the regime classifier

**Files:**
- Modify: `src/trading_system/intelligence/regime/rules.py`, `config/intelligence/regime.yaml`, `src/trading_system/domain/enums.py`, `src/trading_system/strategies/grammar/model.py`, `src/trading_system/strategies/registry.py`, `src/trading_system/research/screener/engine.py`, `src/trading_system/research/screener/summary.py`, `src/trading_system/intelligence/evaluation/regime.py`
- Test: `tests/unit/intelligence/test_regime.py`, `tests/unit/intelligence/test_evaluation.py`, `tests/unit/strategies/` (grammar and registry tests), `tests/unit/research/test_screener_engine.py`

**Interfaces:**
- Produces (`domain/enums.py`): `VOLATILITY_LABELS = frozenset({RegimeLabel.LOW_VOLATILITY, RegimeLabel.HIGH_VOLATILITY})`.
- Produces (`regime.yaml`, ruleset 1.1.0): `vol_rank_window: 720` (30 days of 1h candles; must fit the Conductor's 1000-candle startup) and `vol_high_above: "0.5"`. `RegimeConfig` gains `vol_rank_window: int = Field(ge=24, le=900)` and `vol_high_above: float = Field(gt=0, lt=1)`. `RULESET.version = "1.1.0"` (the file's code hash changes, and `model_versions` is unique on name and version).
- Produces (`classify`): adds the columns `vol_rank = indicators.rolling_percentile(atr_pct, cfg.vol_rank_window)` and `vol_label` = `HIGH_VOLATILITY` if `vol_rank > vol_high_above`, `LOW_VOLATILITY` if ≤, and `UNCERTAIN` when NaN. `regime_label` and `regime_confidence` are unchanged. `EVIDENCE` gains `"vol_rank"`; `evidence_for` adds `"volatility"`.
- The grammar validator (`MarketState`) and `registry.py` refuse any of `VOLATILITY_LABELS` in `regimes` / `supported_regimes` with `"volatility labels are a separate axis (D-87); use a volatility feature condition"`. They are not an entry filter in Phase 12.
- `SimTrade` gains `volatility: str` after `regime`, read from `vol_label` at the signal row. `SCREENER_VERSION` stays "10.1": trades do not change.
- `summarise` gains `"by_cell"`: `{"<trend>/<volatility>": {"trades", "expectancy_r"}}`.
- `regime_report` gains `"volatility": {"by_label": …, "separation": …}`, computed on `vol_label` like the trend labels.

- [ ] **Step 1: Write failing tests**:
  - `test_volatility_axis_median_split` (a frame with rising then falling ATR%: labels HIGH after the rank passes 0.5).
  - `test_volatility_label_is_causal` (truncate the frame at t; `vol_label` and `vol_rank` at rows ≤ t unchanged).
  - `test_volatility_uncertain_before_warmup` (rows before `vol_rank_window + 13` are `UNCERTAIN`).
  - `test_trend_labels_unchanged_by_volatility_axis` (two configs differing only in `vol_high_above` give identical `regime_label` and `regime_confidence`).
  - `test_ruleset_version_is_1_1_0` and `test_regime_config_refuses_window_out_of_bounds` (23 and 901).
  - `test_market_state_refuses_volatility_labels` and `test_supported_regimes_refuse_volatility_labels`.
  - `test_sim_trade_carries_volatility_label` and `test_summary_by_cell`.
  - `test_regime_report_volatility_axis`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/intelligence tests/unit/strategies tests/unit/research/test_screener_engine.py -q` and expect FAIL.
- [ ] **Step 3: Implement** the changes above. The regime.yaml header comment states ruleset 1.1.0, provisional, owner review on merge.
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/unit/research -q` and expect PASS. Every existing screener test still passes, which shows that trades are unchanged.
- [ ] **Step 5: Commit** `git add config/intelligence/regime.yaml src tests && git commit -m "feat(regime): volatility axis LOW/HIGH_VOLATILITY beside the trend label"`

### Task 2: Ledger records for volatility and models, migration 0009

**Files:**
- Modify: `src/trading_system/domain/enums.py`, `src/trading_system/domain/intelligence.py`, `src/trading_system/persistence/models.py`, `src/trading_system/persistence/ledger.py`
- Create: `src/trading_system/domain/models.py`, `src/trading_system/persistence/migrations/versions/0009_regime_models.py`
- Test: `tests/unit/domain/test_model_records.py`, `tests/integration/test_migrations.py`, `tests/integration/test_ledger_schema.py`, `tests/integration/test_ledger.py`, `tests/integration/test_app_role.py`

**Interfaces:**
- Produces (`enums.py`): `class ModelStatus(StrEnum)` with `RESEARCH`, `CANDIDATE`, `VALIDATED`, `ACTIVE` and `RETIRED`.
- Produces (`domain/intelligence.py`): `RegimeClassification.volatility: RegimeLabel | None = None`. A validator allows only `VOLATILITY_LABELS | {UNCERTAIN}`.
- Produces (`domain/models.py`):
  - `ModelUse = Literal["trade_filter"]`, `Rung = Literal["linear", "gbt"]`, `RUNGS: tuple[str, ...] = ("rules", "linear", "gbt")`.
  - `class ModelArtefact(Record)`: `model_version_id: uuid.UUID; name: Slug; version: SemVer; use: ModelUse; rung: Rung; strategy_key: Slug; spec_hash: Sha256Hex` (the strategy's governance identity), `features: list[str]` (1–64, unique), `artefact_name: str` (pattern `^[a-z0-9][a-z0-9_.-]{0,120}\.json$`), `artefact_sha256: Sha256Hex; data_from: UtcDatetime; data_to: UtcDatetime; embargo_hours: int` (≥ 0), `hyperparameters: dict[str, Any]; engine_version: str; sample: list[dict[str, Any]]`. Sample: 1–50 rows `{"inputs": [finite floats, len(features)], "prediction": finite float}`.
  - `class ModelAdoption(Record)`: `ladder_id: uuid.UUID; strategy_key: Slug; spec_hash: Sha256Hex; use: ModelUse; data_from; data_to; embargo_hours: int; folds: list[dict[str, Any]]; trades_sha256: Sha256Hex; model_version_ids: dict[str, str]` (rung → uuid). Each fold is `{"fold": int, "train_to", "test_from", "test_to"` (ISO 8601 UTC), `"trades": [{"pair", "closed", "r", "kept": {rung: bool}}]}`. Validators: folds numbered 1..n in time order, each test window inside `[data_from, data_to)`, `train_to <= test_from - embargo_hours`, every trade's `closed >= test_from`, `kept` keys equal the `model_version_ids` keys, and `trades_sha256 == folds_digest(folds)`. Helper `folds_digest(folds) -> str` (sha256 of `json.dumps(folds, sort_keys=True, separators=(",", ":"))`).
  - `class ModelTransition(Record)`: `model_version_id: uuid.UUID; strategy_key: Slug; spec_hash: Sha256Hex; name: Slug; version: SemVer; from_status: ModelStatus; to_status: ModelStatus; trigger: Literal["rules", "owner"]; rule` (pattern as `StrategyTransition`), `reason` (1–500), `rules_sha256: Sha256Hex | None; rules_signed: bool; evidence: dict[str, Any]`. `from_status != to_status`.
  - `MODEL_TRANSITIONS: frozenset[tuple[ModelStatus, ModelStatus]]`: RESEARCH→CANDIDATE, CANDIDATE→VALIDATED, VALIDATED→ACTIVE, and each non-RETIRED status → RETIRED.
- Produces (`ledger.py`): the third element of `record_all`'s `newest_check` becomes `uuid.UUID | None`. None means no row may match the filters; the `strategy_key` filter and the advisory lock stay as they are.
- Migration 0009 (`down_revision = "0008"`):
  - adds `regime_classifications.volatility` (`String(32)`, nullable, check `ck_regime_classifications_volatility` IN the `RegimeLabel` values). On SQLite this is `ALTER TABLE … ADD COLUMN` with an inline CHECK; the append-only triggers stay.
  - creates `model_artefacts` (FK `model_versions`; index `(spec_hash, use)`), `model_adoptions` (index `(spec_hash, use, data_to)`) and `model_transitions` (FK `model_versions`; indexes `(strategy_key, recorded_at)` and `(model_version_id, recorded_at)`). All three are append-only, as 0008's `_append_only` does it.
  - The downgrade refuses with a clear message when any of the three tables holds a row or any `volatility` is non-null.

- [ ] **Step 1: Write failing tests**:
  - `test_model_status_values`; `test_model_transitions_allowed` (parametrised) and `test_retired_model_never_leaves`.
  - `test_artefact_sample_length_mismatch_refused`; `test_artefact_name_with_separator_refused` (`"../x.json"`, `"a/b.json"`).
  - `test_adoption_digest_mismatch_refused`, `test_adoption_embargo_violation_refused`, `test_adoption_kept_keys_must_match_models`.
  - `test_regime_volatility_must_be_volatility_label` (TREND_UP refused).
  - Integration, over `ledger_url`:
    - `test_migration_0009_upgrade_downgrade` (downgrade refused with a model row);
    - `test_model_tables_append_only`;
    - `test_regime_classification_volatility_round_trip` (old rows read back as None);
    - `test_newest_check_none_refuses_when_row_exists` and `test_newest_check_none_allows_first_row`;
    - `test_app_role_can_insert_model_rows`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/domain tests/integration/test_migrations.py tests/integration/test_ledger_schema.py tests/integration/test_ledger.py tests/integration/test_app_role.py -q` and expect FAIL.
- [ ] **Step 3: Implement**, registering the three tables in `LEDGER_RECORDS` and `INDEXES`.
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/domain src/trading_system/persistence tests && git commit -m "feat(ledger): volatility on regime records; model artefact, adoption and transition records (0009)"`

### Task 3: Regime cells and the differentiation test

**Files:**
- Create: `src/trading_system/evidence/regime_cells.py`
- Test: `tests/unit/evidence/test_regime_cells.py`

**Interfaces:**
- Consumes: `evidence.stats.TradeR`, `expectancy_lower_bound`, `Insufficient`.
- Produces:
  - `POOLED = "pooled"`.
  - `@dataclass(frozen=True) class CellParams: confidence: Decimal; min_cell_trades: int`.
  - `@dataclass(frozen=True) class CellTrade: pair: str; closed: datetime; r: float; trend: RegimeLabel; volatility: RegimeLabel`.
  - `cell_trades(rows: Sequence[Mapping[str, Any]]) -> list[CellTrade]`. The rows are validate's `{pair, closed, r, regime, volatility}`. A missing key, an unknown label or a naive time raises `ValueError`.
  - `difference_p_value(cell: Sequence[TradeR], rest: Sequence[TradeR], *, n_boot: int, seed: int) -> float | None`. Weeks are keyed as in `expectancy_lower_bound` (W-SUN, all pairs together). Each resample draws whole weeks with replacement and computes `mean(cell) − mean(rest)`. Resamples with an empty side are skipped. The result is None with fewer than 2 weeks on either side or more than 5% skipped resamples. Otherwise it is `min(1, 2·min(P(d ≤ 0), P(d ≥ 0)))`.
  - `holm(p: Mapping[str, float]) -> dict[str, float]`: Holm step-down adjusted p-values, monotone, capped at 1.
  - `@dataclass(frozen=True) class Cell: trend: RegimeLabel; volatility: RegimeLabel; trades: int; mean_r: float; p_raw: float | None; p_holm: float | None; significant: bool; group: str; lower_bound_r: float | None`.
  - `@dataclass(frozen=True) class CellMap: cells: tuple[Cell, ...]; alpha: float; tested: int` with `to_json() -> list[dict[str, Any]]`.
  - `regime_cells(trades: Sequence[CellTrade], params: CellParams, *, bound_confidence: Decimal, n_boot: int, seed: int) -> CellMap`:
    - Cells are the (trend, volatility) pairs present, sorted by value.
    - A cell with at least `min_cell_trades` trades whose complement also has that many is tested against its complement with `difference_p_value`, using seed `[seed, i]`, i = the cell's sorted position. A None p counts as untested.
    - `alpha = 1 − confidence`. A tested cell with `holm(...) ≤ alpha` is significant and forms its own group `"<trend>/<volatility>"`. Every other cell is in `POOLED`.
    - Each cell's `lower_bound_r` is `expectancy_lower_bound` of its group's trades (`bound_confidence`, `n_boot`, `seed`), or None on `Insufficient`.

- [ ] **Step 1: Write failing tests**:
  - `test_no_difference_merges_everything` (4 cells, same edge 0.1 R, 400 trades over 52 weeks → all `POOLED`, one bound equal to the pooled trades' bound).
  - `test_planted_difference_kept` (cell +0.6 R vs rest −0.2 R, 150 trades per cell → that cell is its own group).
  - `test_holm_stricter_than_raw` (`holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})` == `{"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}`; a cell with raw p 0.03 among 4 is not significant).
  - `test_small_cell_untested_and_pooled`; `test_single_cell_is_pooled`.
  - `test_deterministic_for_seed`; `test_cell_trades_rejects_missing_label`.
  - Hypothesis property `test_holm_adjusted_never_below_raw`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/evidence/test_regime_cells.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/evidence/regime_cells.py tests/unit/evidence && git commit -m "feat(evidence): regime cells with a Holm-corrected differentiation test"`

### Task 4: Rule set 12.0: regime cells, model adoption and its calibration evidence

**Files:**
- Modify: `config/intelligence/governance.yaml`, `src/trading_system/governance/rules.py`, `src/trading_system/governance/rulebook.py`, `src/trading_system/governance/signing.py`, `src/trading_system/__main__.py` (`governance adoption-calibration`), `docs/GOVERNANCE_RULEBOOK.md` (regenerated)
- Create: `src/trading_system/governance/adoption.py`
- Test: `tests/unit/governance/test_rules.py`, `tests/unit/governance/test_adoption.py`, `tests/unit/governance/test_rulebook.py`, `tests/unit/governance/test_signing.py`, `tests/integration/test_governance_cli.py`

**Interfaces:**
- `governance.yaml` gains these sections (all provisional; the header comment names Phase 12):
  ```yaml
  regime_cells:                    # spec 6.6
    confidence: "0.95"             # differs at 95%, Holm-corrected across the strategy's cells
    min_cell_trades: 30
  models:                          # spec 6.6 ML track
    folds: 4
    min_folds_improved: 3
    embargo_hours: 168
    min_fold_trades: 30
    lower_bound_confidence: "0.80" # out-of-sample bound, as the gate's holdout bound
    bootstrap_samples: 2000
    seed: 0
    max_ladders_per_window: 1
    calibration: {runs: 100, seed: 0, trades_per_fold: 150, weeks_per_fold: 13, win_r: "2",
                  loss_r: "-1", planted_edge_r: "0.3", planted_accuracy: "0.8",
                  keep_share: "0.5", max_null_adoptions: 5, min_power_adoptions: 80}
  ```
- Produces (`rules.py`):
  - `GOVERNANCE_CODE_VERSION = "12.0"`.
  - Strict models `RegimeCellRule(confidence ∈ [0.5, 1), min_cell_trades ≥ 2)` with `params() -> CellParams`, `AdoptionCalibrationTargets` (with `loss_r < 0 < win_r`, `0 < keep_share < 1`, `0.5 < planted_accuracy ≤ 1`) and `ModelRule` (with `1 ≤ min_folds_improved ≤ folds`).
  - `GovernanceRules` gains `regime_cells: RegimeCellRule | None = None` and `models: ModelRule | None = None`. They are optional so that a rule set signed under 11.0 still validates for suspension and retirement.
  - `freeze_reasons` appends `"governance rules lack the regime_cells or models section"` when the current file lacks either.
- Produces (`adoption.py`):
  - `@dataclass(frozen=True) class FoldResult: fold: int; kept: int; baseline_kept: int; bound: float | None; baseline_bound: float | None; raised: bool`.
  - `fold_raised(fold: int, model: Sequence[TradeR], baseline: Sequence[TradeR], rule: ModelRule) -> FoldResult`. It is raised only when `len(model) ≥ min_fold_trades`, both bounds exist (`expectancy_lower_bound(lower_bound_confidence, n_boot=bootstrap_samples, seed=[seed, fold])`), and `bound > baseline_bound`.
  - `@dataclass(frozen=True) class AdoptionResult: folds: dict[str, list[FoldResult]]; adopted: str; reasons: list[str]` (`adopted` ∈ `RUNGS`).
  - `ladder_decision(folds: Sequence[Mapping[str, Any]], rule: ModelRule) -> AdoptionResult`. "linear" is compared with the rules (all trades kept). "gbt" is compared with the highest rung below it that was adopted (linear if adopted, else the rules). A rung is adopted with at least `min_folds_improved` raised folds out of exactly `folds`; any other fold count means `adopted = "rules"` with a reason.
  - `@dataclass(frozen=True) class AdoptionCalibration: rules_sha256: str; runs: int; seed: int; null_adoptions: int; power_adoptions: int; passed: bool; failed: list[str]` with `to_json()`.
  - `calibrate_adoption(rules: GovernanceRules) -> AdoptionCalibration`. Synthetic: per run, `folds` folds of `trades_per_fold` trades, with close times spread evenly over `weeks_per_fold` weeks and outcomes `win_r`/`loss_r` with `p(e) = (e − loss_r)/(win_r − loss_r)`. Null: every e = 0, and the model keeps each trade with probability `keep_share`. Power: half the trades have e = +`planted_edge_r` and half −`planted_edge_r`; the model keeps a good trade with probability `planted_accuracy` and a bad one with `1 − planted_accuracy`. The baseline keeps all. `rng = default_rng([seed, run, 0 | 1])`. Passed when `null_adoptions ≤ max_null_adoptions` and `power_adoptions ≥ min_power_adoptions`.
- Rulebook:
  - A `RuleText` for every new leaf, with rationale citing 6.6.
  - New sections "Regime cells (6.6)" and "Models (6.6)".
  - `EvidenceItem.name` gains `"model_adoption_calibration"`, built by `adoption_evidence(result: AdoptionCalibration, rules: GovernanceRules) -> EvidenceItem`. It fails unless the result passed, was made for this rules hash and ran `rules.models.calibration.runs` runs.
  - `_complete` requires all three items. `build` runs `calibrate_adoption` in process.
  - "What signing authorises" adds: "model status changes under these rules; a model can only veto a candidate".
- `sign_rules` adds `"adoption_calibration_sha256"` to the signed event.
- CLI `governance adoption-calibration --out reports/governance` writes `adoption-<rules8>.json` and `.md`, prints the summary, and exits 0 on pass and 1 on fail.

- [ ] **Step 1: Write failing tests**:
  - `test_shipped_rules_have_cells_and_models` and `test_new_values_in_hash` (the existing leaf-parametrised test covers them).
  - `test_snapshot_without_new_sections_still_validates`; `test_missing_section_freezes`; `test_code_version_12`.
  - `test_fold_raised_needs_min_trades`, `test_fold_raised_insufficient_is_not_raised`.
  - `test_ladder_gbt_compared_with_adopted_linear`, `test_ladder_gbt_compared_with_rules_when_linear_not_adopted`, `test_ladder_wrong_fold_count_stays_rules`.
  - `test_calibration_deterministic`; `test_calibration_reports_numbers` (`runs=100`: record the null and power counts in the test output; **assumption:** none were measured when the plan was written. If a target is missed, report the numbers; do not change targets or rules).
  - `test_rulebook_every_leaf_has_text`; `test_adoption_evidence_for_other_rules_fails`; `test_rulebook_needs_three_items`; `test_committed_rulebook_current`.
  - `test_sign_records_adoption_sha`; `test_adoption_cli_writes_reports`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance tests/integration/test_governance_cli.py -q` and expect FAIL.
- [ ] **Step 3: Implement**, then regenerate the rulebook with `uv run python -m trading_system governance rulebook`. Calibration stays `missing` and the replay `failing` (D-82), so `evidence_complete: false`.
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add config/intelligence/governance.yaml src/trading_system/governance src/trading_system/__main__.py docs/GOVERNANCE_RULEBOOK.md tests && git commit -m "feat(governance): rule set 12.0 with regime cells, model adoption and its calibration"`

### Task 5: Expected edge from regime cells

**Files:**
- Modify: `src/trading_system/intelligence/selection.py`, `src/trading_system/integrations/freqtrade/pipeline.py`, `src/trading_system/integrations/freqtrade/validation.py`, `src/trading_system/strategies/promotion.py`, `src/trading_system/ops/governance.py`, `src/trading_system/__main__.py` (`strategy promote` passes the cell rule; `evidence cells`)
- Test: `tests/unit/intelligence/test_selection.py`, `tests/unit/strategies/test_promotion.py`, `tests/unit/integrations/test_validation.py`, `tests/unit/integrations/test_pipeline_state.py`, `tests/integration/test_promotion_flow.py`, `tests/integration/test_evidence_cli.py`, `tests/contract/test_validation_contract.py`

**Interfaces:**
- Consumes: `regime_cells`, `cell_trades`, `CellParams` (Task 3); `RegimeCellRule.params()` (Task 4); `RegimeClassification.volatility` (Task 2).
- Produces (`selection.py`):
  - `CELLS_BASIS = "regime-cells"`.
  - `EvidenceEntry` gains `volatility: RegimeLabel | None = None` and `lower_bound_r: float | None = Field(default=None, allow_inf_nan=False)`.
  - `Evidence.lookup(key, regime, volatility=None)`.
  - `Evidence.edge(key: str, regime: RegimeLabel, volatility: RegimeLabel | None = None) -> float`. With `basis == CELLS_BASIS` it returns the matching cell's `lower_bound_r`. With `volatility` None or UNCERTAIN, or without an exact cell, it returns the minimum `lower_bound_r` over that (key, regime)'s cells. With no cell or a None bound it returns 0.0. Any other basis keeps the shrunk point estimate (research mode, unchanged).
  - `Candidate` gains `volatility: RegimeLabel | None = None`. `select` reads `row["vol_label"]` and `_score` passes `c.volatility`. The formula and `top` are unchanged.
- Produces (`pipeline.py`): `RegimeClassification(volatility=RegimeLabel(row["vol_label"]))` and `Candidate(volatility=…)`.
- Produces (`validation.py`): `TradeResult.volatility: str = "UNCERTAIN"`, from `lineage(...).regime.volatility` (None → "UNCERTAIN"). `_r_rows` adds `"regime"` and `"volatility"`. `evidence.inputs.trades_r` ignores the extra keys. The report schema stays 2.
- Produces (`promotion.py`):
  - `NO_CELLS = "report has no regime cells (stressed in-sample rows need regime and volatility; run validate again)"`.
  - `cells_for(report: dict[str, Any], cfg: GateConfig, params: CellParams) -> CellMap` uses `report["trades_r"]["stressed"]`, `bound_confidence = cfg.in_sample.lower_bound_confidence`, `n_boot = cfg.bootstrap.samples` and `seed = cfg.bootstrap.seed`.
  - `check_promotion(..., cell_params: CellParams | None)`: None gives `"governance rules lack regime_cells"`, and a `ValueError` from `cells_for` gives `NO_CELLS`.
  - `promotion_payload(..., cells: list[dict[str, Any]])` adds `"cells"`. `promotion_record` and `promote` gain `cell_params`.
  - `evidence_for` builds entries only from `payload["cells"]` (`basis=CELLS_BASIS`). An event without `"cells"` contributes nothing.
- `ops/governance.py` passes `state.current.regime_cells.params()`, or None when the section is missing.
- CLI `evidence cells --report PATH` prints the `CellMap` JSON (with the current gate and governance files), exits 0, and exits 1 with `{"error"}`. It changes nothing.

- [ ] **Step 1: Write failing tests**:
  - `test_edge_is_cell_lower_bound`; `test_uncertain_volatility_uses_lowest_cell`; `test_missing_cell_edge_zero_no_trade` (`top` returns None).
  - `test_research_evidence_keeps_shrink`; `test_score_formula_unchanged` (same components as before for a research evidence file).
  - `test_r_rows_carry_regime_and_volatility`; `test_report_without_cells_refused`.
  - `test_promotion_payload_has_pooled_cells` (a report with no regime difference → one pooled bound equal to the gate's in-sample bound on the same stressed trades).
  - `test_evidence_for_ignores_events_without_cells`; `test_regime_record_carries_volatility`; `test_evidence_cells_cli`.
  - Contract (3.14): `test_validate_rows_have_regime_and_volatility`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/intelligence tests/unit/strategies tests/unit/integrations tests/integration/test_promotion_flow.py tests/integration/test_evidence_cli.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` and, on 3.14, `uv run pytest tests/contract -q`; expect PASS.
- [ ] **Step 5: Commit** `git add src user_data tests && git commit -m "feat(selection): expected edge is the gate lower bound of the strategy's regime cell"`

### Task 6: `trading_system.models`: inputs, artefact format, verified loading, registry queries

**Files:**
- Create: `src/trading_system/models/__init__.py`, `src/trading_system/models/inputs.py`, `src/trading_system/models/artefact.py`, `src/trading_system/models/registry.py`
- Test: `tests/unit/models/test_inputs.py`, `tests/unit/models/test_artefact.py`, `tests/integration/test_model_registry.py`, `tests/unit/test_package.py`

**Interfaces:**
- `inputs.py`:
  - `MODEL_FEATURES: tuple[str, ...] = ("atr_pct", "vol_rank", "rsi14", "ret_z", "ref_ret_z", "h4_adx14", "h4_ema50_slope", "h4_ema_sep", "rel_volume", "regime_confidence")`. Here `h4_ema_sep = h4_ema50 / h4_ema200 − 1` and `rel_volume = volume / vol_median20`; the rest are columns of `classify(build_features(...))`.
  - `model_inputs(row: Mapping[str, Any], features: Sequence[str]) -> list[float] | None` returns None when any input is missing, non-numeric or not finite, or a feature is unknown.
- `artefact.py`:
  - `FORMAT = "ts-model/1"`, `MAX_BYTES = 5_000_000`, `MODELS_DIR_ENV = "TRADING_SYSTEM_MODELS_DIR"`, `default_models_dir() -> Path` (env, else `/freqtrade/user_data/models`).
  - Strict pydantic models:
    - `LinearSpec(intercept: float; coef: list[float]; mean: list[float]; scale: list[float])`;
    - `TreeNode(feature: int | None; threshold: float | None; left: int | None; right: int | None; value: float | None)`: a leaf has `value` only, a split has the other four;
    - `Tree(nodes: list[TreeNode])`: children have higher indices than their parent, and node 0 is the root;
    - `GbtSpec(base: float; trees: list[Tree])`;
    - `ArtefactDoc(format: Literal["ts-model/1"]; kind: Rung; use: ModelUse; features: list[str]; linear: LinearSpec | None; gbt: GbtSpec | None)`: exactly the section of its `kind`, vector lengths equal `len(features)`, feature indices in range, every float finite.
  - `canonical_bytes(doc: ArtefactDoc) -> bytes` (sorted keys, compact separators, UTF-8). The research writer uses it, so the sha is defined.
  - `predict(doc: ArtefactDoc, x: Sequence[float]) -> float`. Linear: `intercept + Σ coef·(x − mean)/scale`. Trees: `base + Σ` leaf values, with `x[feature] <= threshold` going left.
  - `class ArtefactError(ValueError)`.
  - `load_artefact(models_dir: Path, art: ModelArtefact) -> ArtefactDoc`:
    - the name has no separator, and the path resolves inside `models_dir`;
    - the file is at most `MAX_BYTES`;
    - its sha256 equals `art.artefact_sha256`;
    - it parses, and `kind == art.rung`, `use == art.use`, `features == art.features`;
    - every sample row reproduces `|predict − prediction| ≤ 1e-9`.
    - Every failure raises `ArtefactError`.
- `registry.py`:
  - `model_status(ledger: Ledger, model_version_id: uuid.UUID) -> ModelStatus`: the newest `ModelTransition`'s `to_status`, otherwise RESEARCH.
  - `newest_model_transition(ledger, strategy_key) -> ModelTransition | None`.
  - `active_filter(ledger, spec_hash: str) -> tuple[ModelVersion, ModelArtefact] | None`. With more than one ACTIVE `trade_filter` for the spec it raises `ArtefactError("more than one active filter")`.
- Boundary: `trading_system.models` imports only the standard library, numpy, pydantic and `trading_system.domain` / `persistence`.

- [ ] **Step 1: Write failing tests**:
  - `test_model_inputs_derived_values`; `test_model_inputs_nan_is_none`; `test_unknown_feature_is_none`.
  - `test_predict_linear_known_values`; `test_predict_tree_hand_built`.
  - `test_cyclic_or_out_of_range_tree_refused`; `test_doc_with_both_sections_refused`.
  - `test_load_refuses_sha_mismatch`, `test_load_refuses_path_traversal`, `test_load_refuses_oversize`, `test_load_refuses_feature_mismatch`, `test_load_refuses_sample_mismatch`; `test_canonical_bytes_stable`.
  - Integration: `test_model_status_defaults_to_research`, `test_active_filter_found`, `test_two_active_filters_raise`.
  - In `test_package.py`:
    - `test_models_package_imports_no_training_or_research` (no `lightgbm`, `sklearn`, `trading_system.research` or LLM SDK);
    - `test_training_libraries_only_in_research_ml` (AST scan of `src/`).
- [ ] **Step 2: Run** `uv run pytest tests/unit/models tests/integration/test_model_registry.py tests/unit/test_package.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/models tests && git commit -m "feat(models): artefact format, verified read-only loading and registry queries"`

### Task 7: Research ML: dataset, purged walk-forward, ladder training and recording

**Files:**
- Modify: `pyproject.toml` (research extra: `"lightgbm>=4.6,<5"`; mypy override `lightgbm`, `lightgbm.*`), `uv.lock`, `scripts/check_trading_image.py`, `src/trading_system/__main__.py` (`research models train`)
- Create: `config/research/models.yaml`, `src/trading_system/research/ml/__init__.py`, `src/trading_system/research/ml/config.py`, `src/trading_system/research/ml/dataset.py`, `src/trading_system/research/ml/splits.py`, `src/trading_system/research/ml/fit.py`, `src/trading_system/research/ml/ladder.py`
- Test: `tests/unit/research/test_ml_splits.py`, `tests/unit/research/test_ml_fit.py`, `tests/unit/research/test_ml_ladder.py`, `tests/integration/test_research_models.py`, `tests/unit/test_package.py`

**Interfaces:**
- `models.yaml` (`version: 1.0.0`; fixed hyperparameters, never searched):
  ```yaml
  linear: {alpha: "10"}
  gbt: {num_leaves: 7, max_depth: 3, learning_rate: "0.05", num_boost_round: 100,
        min_data_in_leaf: 30, lambda_l2: "1", seed: 0}
  min_train_trades: 100
  sample_rows: 20
  ```
  Strict pydantic `LinearConfig`, `GbtConfig`, `ModelTrainingConfig` and `load_model_training_config(path) -> ModelTrainingConfig`.
- `dataset.py`:
  - `@dataclass(frozen=True) class LabelledTrade: pair: str; signal_at: datetime; exit_at: datetime; r: float; inputs: tuple[float, ...] | None`.
  - `labelled_trades(bases, strategy, params, costs, start, end, fundamentals) -> list[LabelledTrade]`: `standalone` trades at the given (stressed) costs, with `end_of_range` dropped and the inputs taken by `model_inputs(row at signal_at, MODEL_FEATURES)`.
- `splits.py`:
  - `@dataclass(frozen=True) class Fold: index: int; train: tuple[int, ...]; test: tuple[int, ...]; train_to: datetime; test_from: datetime; test_to: datetime`.
  - `walk_forward(trades: Sequence[LabelledTrade], start: datetime, end: datetime, folds: int, embargo: timedelta) -> list[Fold]`. `[start, end)` splits into `folds + 1` equal time blocks. Fold k (1..folds) tests the trades whose `signal_at` lies in block k. It trains on the trades with `exit_at < test_from − embargo` (purged by exit time, then embargoed), and `train_to = test_from − embargo`.
- `fit.py`:
  - `fit_linear(X: np.ndarray, y: np.ndarray, alpha: float, features: Sequence[str]) -> ArtefactDoc`: standardise with the training mean and std (a std of 0 becomes 1), closed-form ridge on the standardised X, intercept = mean(y).
  - `fit_gbt(X, y, cfg: GbtConfig, features) -> ArtefactDoc` imports `lightgbm` inside the function. It trains with objective `regression`, `deterministic=True`, `num_threads=1` and `verbose=-1`, and exports through `booster.dump_model()` to `GbtSpec`.
  - `ml_code_hash() -> str`: sha256 over the source of `research/ml/*.py`, `models/inputs.py`, `models/artefact.py`, the `lightgbm` version and `models.yaml`.
- `ladder.py`:
  - `class LadderRefused(ValueError)`.
  - `@dataclass(frozen=True) class LadderResult: adoption: ModelAdoption; artefacts: dict[str, ModelArtefact]`.
  - `train_ladder(ledger, trades: Sequence[LabelledTrade], *, key: str, version: str, spec: str, start: datetime, end: datetime, rule: ModelRule, cfg: ModelTrainingConfig, models_dir: Path, now: datetime) -> LadderResult`:
    - It refuses before any fit when `end > in_sample_end(ledger, now)`, or when the ledger already holds `rule.max_ladders_per_window` `ModelAdoption`s for `(spec, "trade_filter", data_to=end)`.
    - Per fold and rung: with at least `min_train_trades` training trades that have inputs it fits; otherwise every trade is kept. `kept = inputs is None or predict(...) > 0`.
    - The final models are fitted on every trade with inputs. Each artefact is written with `canonical_bytes` to `<name>-<version>-<sha8>.json` (temp file, then rename; an existing name is never overwritten).
    - It records in one `record_all`: per rung a `ModelVersion(name=f"{rung}-filter-{key}"[:64], version=f"{n}.0.0"` (n = 1 + rows of that name), `kind="ml", code_hash=ml_code_hash(), trained_until=end, metrics={"ladder_id", "trades", "trained": bool})` and a `ModelArtefact` (`sample` = the first `sample_rows` rows with inputs, with their predictions), plus one `ModelAdoption`. If the write fails, the files are removed.
    - It writes no status.
- CLI `research models train --strategy KEY [--from YYYYMMDD] [--now ISO]`. It runs over the point-in-time universe (`load_bases`), at gate stress costs, over `[history_from, in_sample_end)`. It prints `{"ladder_id", "trades", "folds", "models": {rung: "name@version"}}` and exits 0, or prints `{"refused"}` and exits 1.
- `check_trading_image.py`: `TRAINING_LIBS = frozenset({"lightgbm", "xgboost", "catboost", "torch"})`; each importable one is a `FAIL` line.

- [ ] **Step 1: Write failing tests**:
  - `test_walk_forward_five_blocks_four_folds`; `test_purge_and_embargo` (no training trade with `exit_at >= test_from − embargo`); `test_test_sets_disjoint`.
  - `test_fit_linear_recovers_coefficients`.
  - `test_gbt_export_matches_booster` (`importorskip`; max |Δ| ≤ 1e-9 on 500 rows); `test_gbt_deterministic_sha`.
  - `test_ladder_refuses_range_into_holdout` (a spy loader is never called); `test_second_ladder_in_window_refused`.
  - `test_ladder_records_adoption_and_artefacts` (digest valid; `kept` keys `{"linear", "gbt"}`; files present and sha-correct; `load_artefact` accepts them).
  - `test_nan_inputs_always_kept`; `test_files_never_overwritten`; `test_ladder_writes_no_status` (no `ModelTransition`).
  - `test_image_check_flags_training_library`; integration `test_research_models_cli`.
- [ ] **Step 2: Run** `uv add --optional research "lightgbm>=4.6,<5"` (this updates `uv.lock`). If it cannot resolve for Python 3.12, 3.13 or 3.14, stop and report. Do not add markers or drop the rung without an owner decision (D-93). Then run `uv sync --extra research && uv run pytest tests/unit/research/test_ml_splits.py tests/unit/research/test_ml_fit.py tests/unit/research/test_ml_ladder.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same tests plus `uv run pytest tests/integration/test_research_models.py tests/unit/test_package.py tests/unit/research/test_import_boundary.py -q`, `uv run mypy` and `uv run pip-audit` (or the CI audit command); expect PASS.
- [ ] **Step 5: Commit** `git add pyproject.toml uv.lock config/research/models.yaml scripts/check_trading_image.py src tests && git commit -m "feat(research): ML ladder with purged walk-forward folds and hashed JSON artefacts"`

### Task 8: Research models job and the models volume

**Files:**
- Modify: `src/trading_system/research/service.py` (`models_job`, `research_jobs(..., models=...)`), `src/trading_system/research/config.py`, `config/research/data.yaml` (`models: {at: "08:00", tz: UTC}`), `src/trading_system/__main__.py`, `docker-compose.yml`
- Test: `tests/unit/research/test_service.py`, `tests/security/test_compose.py`

**Interfaces:**
- `models_job(ledger: Ledger, keys: Callable[[], Sequence[str]], train: Callable[[str, datetime], LadderResult]) -> Callable[[datetime], JobResult]`. For each registry key whose newest row is CONFIRMED, PAPER or VALIDATED, and which has no `ModelAdoption` for `(identity, "trade_filter", data_to == in_sample_end(now))`, it calls `train(key, now)`. This trains once per in-sample window, about once a quarter. `LadderRefused`, `EvidenceRefused` and `ScreenRefused` are notes; any other exception gives `JobResult(False, …, [Alert("warning", "research.models", …)])`. The job writes no status.
- `research_jobs` appends `Job("models", s["models"], models)` last when given. The schedule key is required as for the others.
- Compose: a new volume `models`, mounted at `/freqtrade/user_data/models` read-write in `research` and with `:ro` in `freqtrade` and `ops`. `capture` and `app` do not mount it.

- [ ] **Step 1: Write failing tests**:
  - `test_models_job_trains_confirmed_and_paper_once_per_window`; `test_models_job_skips_draft_and_suspended`.
  - `test_models_job_never_writes_status`; `test_models_refusals_are_notes`.
  - `test_research_jobs_include_models_last`; `test_schedule_models_key_required`.
  - `test_models_volume_read_only_for_trading`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_service.py tests/security/test_compose.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/unit/test_package.py -q` and expect PASS.
- [ ] **Step 5: Commit** `git add src config/research/data.yaml docker-compose.yml tests && git commit -m "feat(research): quarterly model ladder job; models volume read-only for trading"`

### Task 9: Model lifecycle under the signed rulebook

**Files:**
- Create: `src/trading_system/governance/models.py`
- Modify: `src/trading_system/ops/governance.py` (`GovernancePaths.models_dir`, model steps in `run_once`, `GovernanceRun.model_transitions`), `src/trading_system/governance/owner.py` (`retire_model`), `src/trading_system/__main__.py` (`governance models`, `governance model-retire`)
- Test: `tests/unit/governance/test_models.py`, `tests/integration/test_model_governance.py`, `tests/integration/test_governance_cli.py`

**Interfaces:**
- Consumes: Tasks 2, 4 and 6; `governance.states.identity`, `RuleStamp`, `TransitionRefused`; `governance.decisions.Check`; `evidence.holdout.recorded_anchor` / `current_window`.
- Produces (`governance/models.py`):
  - `MODEL_EVENTS = {CANDIDATE: "model.candidate", VALIDATED: "model.validated", ACTIVE: "model.activated", RETIRED: "model.retired"}`.
  - `apply_model_transition(ledger, mv: ModelVersion, art: ModelArtefact, to: ModelStatus, *, trigger: Literal["rules", "owner"], rule: str, reason: str, evidence: Mapping[str, Any], stamp: RuleStamp, now: datetime) -> ModelTransition`. It refuses a transition not in `MODEL_TRANSITIONS`. It writes `[transition, SystemEvent(MODEL_EVENTS[to], …)]` with `newest_check=(ModelTransition, {"strategy_key": art.strategy_key}, newest id or None)`. `StaleState` becomes `TransitionRefused(["model status changed meanwhile"])`.
  - `adoption_for(ledger, art) -> ModelAdoption | None`.
  - `candidate_check(ledger, art, rule: ModelRule, strategy: StrategyDefinition | None, now: datetime) -> Check` (rule `model.adopt`). It fires only when all of these hold:
    - `ladder_decision(adoption.folds, rule).adopted == art.rung`;
    - the adoption is among the first `max_ladders_per_window` for its `(spec_hash, use, data_to)`, by `recorded_at`;
    - `len(folds) == rule.folds` and `embargo_hours >= rule.embargo_hours`;
    - `data_to <= ` the holdout window start;
    - the strategy's current identity is `art.spec_hash` and its status is CONFIRMED, PAPER or VALIDATED.
  - `verify_check(models_dir: Path, art: ModelArtefact) -> Check` (rule `model.verify`): `load_artefact` succeeds and `set(art.features) <= set(MODEL_FEATURES)`.
  - `activate_check(ledger, art, strategy) -> Check` (rule `model.activate`): the strategy is PAPER or VALIDATED with identity `art.spec_hash`, and no other ACTIVE filter exists for the spec.
  - `retire_check(ledger, art, status: ModelStatus, strategy: StrategyDefinition | None, models_dir: Path) -> Check | None` checks, in order:
    - `model.retire.strategy`: the strategy is missing or RETIRED, or its identity is no longer `art.spec_hash`;
    - `model.retire.suspended`: the model is ACTIVE and the strategy is not live;
    - `model.retire.artefact`: the model is ACTIVE and `verify_check` fails;
    - `model.retire.superseded`: the model is not ACTIVE and a newer `ModelAdoption` exists for the same spec and use.
  - `@dataclass(frozen=True) class ModelRun: transitions: list[ModelTransition]; alerts: list[Alert]; notes: list[str]`.
  - `run_models(ledger, models_dir: Path, rule: ModelRule | None, stamp: RuleStamp, frozen: Sequence[str], now: datetime) -> ModelRun`. It goes through every artefact whose model is not RETIRED. The retire step comes first and always runs (critical alert when an ACTIVE model retires). Then, only when `frozen` is empty and `rule` is set, one forward step per model: RESEARCH→CANDIDATE, CANDIDATE→VALIDATED or VALIDATED→ACTIVE (info alert on activation). An exception while a model is evaluated retires an ACTIVE model (`model.retire.error`) and is a note otherwise.
- `ops/governance.run_once` calls `run_models` after the strategy steps with the same freeze reasons, and the model transitions go into the JobResult summary.
- `owner.retire_model(ledger, name: str, version: str, reason: str, now: datetime) -> ModelTransition` (`trigger="owner"`, rule `owner.retired`).
- CLI:
  - `governance models` prints a JSON list of `{name, version, rung, strategy, spec8, status, adopted, raised_folds}` and changes nothing.
  - `governance model-retire --name N --version V --reason R` prints `{"retired": "N@V"}` and exits 0, or prints `{"refused": [...]}` and exits 1.

- [ ] **Step 1: Write failing tests**:
  - `test_model_forward_frozen_today` (shipped config; an adoption that passes → the model stays RESEARCH; the note names the freeze reasons).
  - `test_signed_open_model_reaches_active_in_three_runs` (freeze monkeypatched empty, strategy PAPER: RESEARCH→CANDIDATE→VALIDATED→ACTIVE, each with `rules_signed`).
  - `test_rung_not_adopted_stays_research`; `test_second_ladder_in_window_ignored`; `test_adoption_into_holdout_refused`.
  - `test_active_model_retired_when_strategy_suspended` (unsigned rules); `test_active_model_with_bad_artefact_retired` (critical alert).
  - `test_model_of_revised_strategy_retired`; `test_superseded_research_model_retired`.
  - `test_concurrent_model_transition_refused`; `test_owner_retire_model`; `test_governance_models_cli`.
  - `test_governance_and_ops_never_import_research` stays green.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance tests/integration/test_model_governance.py tests/integration/test_governance_cli.py tests/integration/test_governance_job.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` and expect PASS.
- [ ] **Step 5: Commit** `git add src tests && git commit -m "feat(governance): model lifecycle under the signed rule set; owner model retirement"`

### Task 10: The trading process loads an ACTIVE model read-only as a trade filter

**Files:**
- Modify: `src/trading_system/integrations/freqtrade/pipeline.py`, `user_data/strategies/ConductorStrategy.py` (passes `models_dir=default_models_dir()` outside research)
- Test: `tests/unit/integrations/test_pipeline_filter.py`, `tests/contract/test_pipeline_contract.py`

**Interfaces:**
- Consumes: `active_filter`, `load_artefact`, `predict`, `model_inputs`, `ArtefactError` (Task 6); `identity` (Phase 11).
- Produces:
  - `PipelineProposalSource.__init__(..., models_dir: Path | None = None)`.
  - `FILTER_EVENT = "model.filter"`.
  - `_filter(pair: str, row: pd.Series, key: str, candle_open: datetime, now: datetime) -> bool`. It returns True (keep) in research mode, without `models_dir`, or with no ACTIVE filter. Otherwise it reads the file and checks the hash on every call (no cache). Inputs that are None, an `ArtefactError` or any other exception give keep with `fallback = "<reason>"`. A prediction ≤ 0 drops the candidate. **Superseded by D-95 (owner decision): a failing ACTIVE model never falls back to the rules; the candidate is dropped (no entry) and the fallback reason is recorded. The test names were changed to match.**
  - Every application with an ACTIVE model records `SystemEvent(FILTER_EVENT, {"pair", "candle_open", "strategy", "spec_hash", "model", "version", "artefact_sha256", "prediction": float | None, "kept": bool, "fallback": str | None})`. If that write fails the candidate is dropped (no new entry).
  - `_top` keeps only candidates for which `_filter` is True. Nothing else in the candidate, the proposal, the stop, the sizing or the risk path changes.

- [ ] **Step 1: Write failing tests**:
  - `test_no_active_model_rules_unchanged`; `test_negative_prediction_vetoes`.
  - `test_positive_prediction_never_adds_or_sizes` (the proposal equals the no-model proposal field by field; a model can never turn a NO_TRADE into a trade).
  - `test_tampered_artefact_falls_back_to_rules`; `test_nan_input_falls_back`.
  - `test_filter_event_recorded`; `test_event_write_failure_blocks_entry`; `test_research_mode_ignores_models`.
  - Contract (3.14): `test_active_filter_in_dry_run_pipeline` (a kept candidate still reaches `RiskEngine`, and only the risk engine approves).
- [ ] **Step 2: Run** `uv run pytest tests/unit/integrations/test_pipeline_filter.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` and, on 3.14, `uv run pytest tests/contract -q`; expect PASS.
- [ ] **Step 5: Commit** `git add src user_data tests && git commit -m "feat(pipeline): ACTIVE model as a read-only veto filter with rule fallback"`

### Task 11: Library and daily report: regime cells and models

**Files:**
- Modify: `src/trading_system/governance/library.py`, `src/trading_system/ops/report.py`
- Test: `tests/unit/governance/test_library.py`, `tests/integration/test_daily_report.py`

**Interfaces:**
- `LibraryRow` gains:
  - `cells: list[dict[str, Any]] | None`: from the current spec's promotion event; otherwise None;
  - `model: dict[str, Any] | None`: the newest non-RETIRED filter `{name, version, rung, status, raised_folds}`.
  
  Reading failures become notes, as the existing fields do.
- Daily report: the "Strategy library" table gains a "Cells" column (`"<trend>/<vol> <bound> R"`, pooled shown once) and a "Model" column. The new section "Models today" lists the `ModelTransition` rows of the day and the count of `model.filter` events (kept, vetoed and fallback).

- [ ] **Step 1: Write failing tests** `test_library_shows_cells_and_model`, `test_library_cells_none_without_promotion` and `test_daily_report_models_section`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_library.py tests/integration/test_daily_report.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src tests && git commit -m "feat(report): regime cells and models in the library and the daily report"`

### Task 12: Documents, decisions and Phase 12 acceptance

**Files:**
- Modify:
  - `docs/ARCHITECTURE.md` (the `models` package, `research.ml`, the models volume, the data flow);
  - `docs/AI_INTELLIGENCE_SPECIFICATION.md` (volatility axis, regime cells, ranking edge, ML ladder, filter);
  - `docs/STRATEGY_ENGINE_SPECIFICATION.md` (grammar refuses volatility labels);
  - `docs/BACKTESTING_AND_VALIDATION.md` (report rows with regime and volatility; promotion cells);
  - `docs/OPERATIONS_RUNBOOK.md` (new §12 "Regime and models (Phase 12)");
  - `docs/OPEN_TECHNICAL_DECISIONS.md` (D-07, D-28 and D-30 updated; D-87 to D-96 added);
  - `docs/CHANGELOG.md`, `docs/PROJECT_STATUS.md`.
- Test: `tests/security/test_runbook_commands.py`

Decisions to record (each a *recommendation (plan's call)* unless stated):
- **D-87 Volatility axis.** It is the percentile of `atr_pct` over 720 1h candles, split at 0.5, with UNCERTAIN while the rank is NaN. It is computed in `classify` (ruleset 1.1.0) and recorded on `RegimeClassification.volatility`. It is not an entry filter: grammar and registry refuse volatility labels in `regimes`. **Verified fact (code):** the existing `atr_pct_rank` needs 2,160 candles and the Conductor loads 1,000, so it is likely NaN in dry-run; hence the shorter window. **Known limitation:** the first 30 days of any screener range have UNCERTAIN volatility (screener warm-up 1,000 candles).
- **D-88 Regime cells and differentiation.** A cell is trend label × volatility label. Each cell is tested against the rest of the strategy's trades with a two-sided weekly-block bootstrap of the difference in mean R. Holm correction runs across the tested cells at α = 1 − 0.95, with at least 30 trades a side. Significant cells keep their own group; all others merge into one pooled group. The test runs on the validate report's in-sample trades at stressed costs; the values live in `governance.yaml` `regime_cells` (signed with the rules).
- **D-89 Scope of "regime filter".** **Open question, owner decision needed.** Spec 6.6 says a filter that is not significant is merged. The plan applies this to the per-regime evidence that selection uses. A strategy's entry `regimes` set is part of its spec hash, so widening it would be a new spec, a new trial and a new gate run. Phase 12 therefore never changes it automatically.
- **D-90 Expected edge.** It is the gate's in-sample lower bound (`in_sample.lower_bound_confidence`, stressed costs, gate bootstrap) of the candidate's cell group, with no shrinkage. With UNCERTAIN volatility it is the lowest bound among that trend label's cells; with no cell it is 0, so there is no trade. Promotion events without cells (any made before Phase 12) give no evidence. Research mode keeps shrunk point estimates. **Open question, owner awareness:** `− cost_penalty` is still subtracted (ranking "stays as built"), but the stressed bound already includes 2× fees and 3× slippage. Scores may then be ≤ 0 for most candidates (NO_TRADE): fail closed, possibly too strict.
- **D-91 ML scope.** The Phase 12 use is the trade-quality filter (meta-labelling: a regression on stressed R; keep when the prediction is > 0). The regime model and volatility forecasts for stops are deferred: a stop change is a spec change, and the regime model needs its own adoption metric. Sequence models are deferred because a few hundred trades per strategy cannot support them.
- **D-92 Ladder and adoption.** The rungs are rules → ridge (closed form, α 10) → LightGBM (fixed hyperparameters, no search). There are 5 equal time blocks and 4 expanding folds, purged by exit time with a 168 h embargo. A rung is adopted when the 80% weekly-block lower bound of its kept trades beats the lower rung's in ≥ 3 of 4 folds; a fold with fewer than 30 kept trades does not count. GBT is compared with the highest adopted rung below it. One ladder per strategy spec per in-sample window. The adoption test is calibrated with null and planted-power scenarios as rulebook evidence; the numbers measured at acceptance go here.
- **D-93 Dependencies and images.** LightGBM is only in the `research` extra, pinned in `uv.lock`; scikit-learn is not added. Artefacts are canonical JSON evaluated with numpy in `trading_system.models`, never pickle. The trading-image check refuses `lightgbm`, `xgboost`, `catboost` and `torch`. **Assumption:** the Freqtrade base image may ship scikit-learn as Freqtrade's own dependency; our code never imports it (test). This is checked at acceptance.
- **D-94 Model registry and lifecycle.** The records are `ModelVersion` (kind `ml`), `ModelArtefact`, `ModelAdoption` (raw per-fold trades with kept flags; governance recomputes) and `ModelTransition`. The forward steps (adopt, verify, activate) need empty `freeze_reasons`. Retirement always runs (strategy retired, revised or no longer live, bad artefact, superseded, error, owner). Artefacts sit on the `models` volume, read-write only for `research`.
- **D-95 Model use in trading.** Models apply in dry-run only, as a veto of a candidate. No ACTIVE model means the rules apply. An ACTIVE model that fails (unreadable artefact, hash mismatch, evaluation error, missing feature) means no new entry for that strategy until it works or is retired (CLAUDE.md fail closed; *recommendation (controller ruling)*), recorded as a `model.filter` event; a failed event write means no entry. The suspension reference stays rules-only (**assumption:** a harmful filter lowers dry-run expectancy, so suspension still fires). Spec 6.6's "rule fallback" is read as "no adopted model → rules"; a failing adopted model blocks entries, which reconciles it with CLAUDE.md's "errors → no new entry" (stricter only).
- **D-96 Rule set 12.0.** `GOVERNANCE_CODE_VERSION` becomes 12.0, which voids any signature (none exists: D-42, D-82). The new sections are optional in the model so an older signed snapshot still drives suspension. The rulebook gains the regime-cell and model sections and the adoption-calibration evidence. **Verified fact:** nothing can reach CANDIDATE until the rules and the gate are signed.

- [ ] **Step 1: Write failing test** `test_phase12_commands_documented`. The runbook contains:
  - `docker compose exec ops python -m trading_system governance models`
  - `docker compose exec ops python -m trading_system governance model-retire --name`
  - `docker compose exec ops python -m trading_system governance adoption-calibration --out /freqtrade/reports/governance`
  - `docker compose exec ops python -m trading_system evidence cells --report`
  - `docker compose exec research python -m trading_system research models train --strategy`
  - `docker compose exec ops python -m trading_system evaluate regime`
  
  It contains no `governance` command run in `research` or `freqtrade`.
- [ ] **Step 2: Run** `uv run pytest tests/security/test_runbook_commands.py -v` and expect FAIL.
- [ ] **Step 3: Update** the documents, with every statement labelled. Runbook §12 gives "Success looks like" for each command. It says plainly that until the rules and the gate are signed, no model leaves RESEARCH and no strategy trades, so the filter and the cells are dormant.
- [ ] **Step 4: Run** `uv sync --locked --extra research && uv run pytest -q && uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run python -m trading_system governance rulebook --check` and expect PASS.
- [ ] **Step 5: Commit** `git add docs tests/security/test_runbook_commands.py && git commit -m "docs: Phase 12 regime and models, runbook, decisions D-87 to D-96"`

## Phase 12 acceptance (owner runs on the PC after merge)

1. `docker compose build && docker compose up -d`: `migrate` applies 0009, and `ops`, `research` and `freqtrade` are running. Run `docker compose run --rm app python - < scripts/check_trading_image.py` and expect `OK`. Run `docker compose run --rm app python -c "import importlib.util as u; print(u.find_spec('sklearn') is not None)"` and record the answer in D-93.
2. `evaluate regime` shows a `volatility` block with both labels and their separation. The ledger's newest `regime_classifications` rows carry `volatility`.
3. `governance adoption-calibration --out /freqtrade/reports/governance` reports the null and power adoptions. The numbers go into D-92 and `PROJECT_STATUS.md`. If a target is missed, report it; do not change targets or rules.
4. `governance status` still shows promotion frozen; the regenerated rulebook shows three evidence items with `evidence_complete: false`.
5. A `validate` report for `trend-pullback` written after the upgrade, then `evidence cells --report <that JSON>` prints the cells. Report which are significant and their bounds; "all pooled" is an acceptable result.
6. The `research` job trains nothing (no strategy is CONFIRMED or PAPER). Run by hand, `research models train --strategy trend-pullback` records a ladder (it uses up that window's one ladder; harmless, since a DRAFT strategy's model can never become CANDIDATE). Report the raised folds per rung. `governance models` lists the models as RESEARCH. A second run in the same window is refused.
7. After a day of `ops`: no `model_transitions` row, and no `model.filter` event (nothing is PAPER). The daily report has the "Models today" section.

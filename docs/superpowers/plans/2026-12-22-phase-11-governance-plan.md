# Phase 11 Autonomous Governance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the strategy-status state machine (DRAFT → SCREENED → CONFIRMED → PAPER, SUSPENDED, RETIRED) with an append-only evidence record for every transition; a hashed, owner-signed governance rule set (`config/intelligence/governance.yaml`) with a generated rulebook that must be current and backed by passing evidence before it can be signed; a 2-year replay that proves the suspension and retirement rules; an ops job that promotes only when every signature holds and always runs suspension and retirement; the kill switch, forced demotion, and a strategy-library view in the daily report.

**Architecture:** The status vocabulary and the two new ledger records live in `domain/` (migration 0008). A new trading-side package `trading_system.governance` holds the transition writer, the rule set and its signature, the pure decision rules, the replay, the rulebook and the library view; `ops/governance.py` runs it on a schedule and replaces the D-39 drift pause. Nothing in `governance` or `ops` imports `trading_system.research`: the two research-computed inputs the rules need, the one-slot reference trades for suspension and the post-suspension forward test for reinstatement, are produced in the research image and handed over as `GovernanceEvidence` ledger rows holding raw per-trade R. Ops recomputes every statistic from those raw trades. Promotion keeps going through `strategies.promotion.check_promotion` (the evidence gate, recomputed). Today the gate is unsigned (D-42) and so is the governance rule set, so promotion stays frozen from end to end. Tests pin this.

**Tech Stack:** Python 3.12–3.14, pydantic, PyYAML, numpy, SQLAlchemy ledger (migration 0008), Freqtrade 2026.11 (contract tests on 3.14 only), pytest + hypothesis. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-12-autonomous-research-design.md` (sections 2, 3, 4, 4a items 1 and 7, 6.4 items 6–7, 6.5, 6.7, 7, 8 row "11 Governance"). Work packages 11.1–11.5: `/mnt/project-files/strategy/2026-12-12-phases-8-12-breakdown.md`, "Phase 11". Project rules: `CLAUDE.md`.

## Global Constraints

- No live trading, no API keys, no `dry_run` change, no network in tests. No change to `config/risk/*`, `config/freqtrade/*` (incl. `pairs.json`), the risk engine (`src/trading_system/risk/*`), or any risk limit. The kill switch is the existing emergency-stop flag, which the risk engine already reads; it is not a limit. The only change the risk engine sees is `StrategyDefinition.eligible` (Task 1): status in {PAPER, legacy VALIDATED} and enabled.
- The gate stays unsigned: `approved_sha256` and `calibration_sha256` in `config/intelligence/gate.yaml` stay `null`. `governance.yaml` ships with `approved_sha256: null`. D-42 stays open. No task signs anything. Only the owner signs, and only through the CLI.
- Promotion (any transition into SCREENED, CONFIRMED or PAPER) needs all of the following, or it is frozen and the freeze reasons are recorded: governance rules readable, `approved_sha256` = the current rules hash, a `governance.signed` ledger event for that hash, gate `owner_approved` and `calibrated_for` the current risk values, and the kill switch off. Spec 6.4 item 7 (system comparison, D-44) is still not built. While any strategy is PAPER or VALIDATED, `check_promotion` refuses (fail closed). With today's files, promotion is frozen from end to end, and Tasks 2, 9 and 10 test this.
- Risk-reducing changes (PAPER → SUSPENDED, → RETIRED, the kill switch, forced demotion) always work, signed or not (spec 6.5). While unsigned, the suspension and retirement checks run with the current file and with the last signed rule set from the ledger (if any), and they act if either set fires. An edit cannot weaken them.
- Every status change is one ledger transaction of exactly three rows: the new `StrategyDefinition` row, a `StrategyTransition` evidence row (rule, trigger, reason, rule-set hash, signed flag, gate thresholds hash, evidence: report hashes, trial ids and counts, metrics, parity and reference ids), and a `SystemEvent`. Illegal transitions are refused. A spec hash that was ever RETIRED never leaves DRAFT or RETIRED again.
- The ops job never creates, sizes or approves a trade. It never writes `config/`, never touches `dry_run` or `config/risk`, and never bypasses the risk engine: a PAPER strategy only becomes eligible for selection, and every entry still passes `RiskEngine` and `confirm_trade_entry`.
- Import boundaries (Phase 10): `governance`, `ops`, `evidence`, `strategies`, `integrations` and `user_data/strategies` never import `trading_system.research`. `research` never imports `freqtrade` or `trading_system.integrations.freqtrade`. Only `__main__.py` wires the two together (for example, by injecting the parity runner into the research job). The trading image stays free of research code (`scripts/check_trading_image.py` unchanged and green).
- Spec values, verbatim: suspension after ≥ 20 dry-run trades if dry-run expectancy is below the 5th percentile of the one-slot simulation; also on data or parity failure; SUSPENDED → PAPER only on ≥ 30 standalone trades on data that arrived after the suspension, with expectancy one-sided 80% lower bound > 0 at stressed costs, never the old holdout; → RETIRED when suspended twice or 90 days suspended; retired specs cannot be re-promoted; any rule change voids the signature and freezes promotion; the signing command refuses unless the rulebook was generated from the current rules and its evidence section is complete and passing; kill switch stops all new entries within one candle; LIVE is never entered.
- Fail closed: an unreadable rule set, a missing or corrupt reference, an exception while a PAPER strategy is being evaluated, or a ledger race all lead to no promotion. A PAPER strategy that cannot be evaluated is suspended.
- Python 3.12–3.14 for unit/integration tests; Freqtrade contract tests on 3.14 only. Commands: `uv run pytest …`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
- Branch `feat/phase-11-governance` (from `feat/phase-10-research-engine` at `cfb0206`; rebase onto `main` once Phase 10 is merged). Commit steps run only under the owner's approval for executing this plan (CLAUDE.md). If that approval has not been given, stop at the first commit step and ask. No merge to `main` without the final whole-branch review and the owner's approval.
- Docs: every statement labelled owner decision, verified fact, recommendation, assumption or open question. Decisions D-72 onward go into `docs/OPEN_TECHNICAL_DECISIONS.md` (Task 13), with each spec and doc change also in `docs/CHANGELOG.md`.

## Review Focus

- The owner's command and the ops job change the same strategy at the same moment. One wins and the other is refused with "status changed meanwhile". There are never two competing newest rows. → Task 1 `test_concurrent_transition_refused`.
- An unsigned edit loosens suspension (for example `min_dry_run_trades: 20 → 500` or `percentile: 0.05 → 0.001`) while a strategy is PAPER. The last signed values still suspend it. → Task 3 `test_unsigned_loosening_cannot_weaken_suspension`, Task 10 `test_edited_rules_still_suspend_with_signed_snapshot`.
- Code is reverted to a version whose spec hash was RETIRED. Registry sync records a DRAFT row, but that hash can never advance again. → Task 1 `test_retired_spec_hash_never_advances`.
- A PAPER strategy's one-slot reference is missing, or its stored trades do not match their hash. The strategy is suspended (rule `suspend.no_reference`), not left trading. → Task 1 `test_evidence_trades_hash_mismatch_refused`, Task 10 `test_missing_reference_suspends`.
- `governance.yaml` is deleted or unparsable while a strategy is PAPER. Promotion freezes, suspension runs with the last signed snapshot, and without a snapshot the PAPER strategy is suspended (`suspend.rules_unusable`) with a critical alert. → Task 10 `test_unusable_rules_still_suspend`, `test_unusable_rules_without_snapshot_suspend_paper`.

---

### Task 1: Status vocabulary, transition and evidence records, migration 0008

**Files:**
- Modify: `src/trading_system/domain/enums.py`, `src/trading_system/domain/intelligence.py`, `src/trading_system/persistence/models.py`, `src/trading_system/persistence/ledger.py`
- Create: `src/trading_system/domain/governance.py`, `src/trading_system/persistence/migrations/versions/0008_governance.py`, `src/trading_system/governance/__init__.py`, `src/trading_system/governance/states.py`
- Test: `tests/unit/domain/test_governance_records.py`, `tests/unit/domain/test_intelligence.py` (existing transition tests), `tests/integration/test_migrations.py`, `tests/integration/test_ledger_schema.py`, `tests/integration/test_governance_states.py`

**Interfaces:**
- Produces (`enums.py`): `StrategyStatus` gains `SCREENED`, `CONFIRMED`, `PAPER`. `BACKTESTED` and `VALIDATED` stay because old rows are append-only. They are commented as legacy and no transition enters them after Task 9.
- Produces (`domain/intelligence.py`): `LIVE_STATUSES = frozenset({PAPER, VALIDATED})`, `FORWARD_STATUSES = frozenset({SCREENED, CONFIRMED, PAPER})`. `StrategyDefinition.eligible` returns `status in LIVE_STATUSES and enabled`. `ALLOWED_TRANSITIONS` gains DRAFT→SCREENED, BACKTESTED→SCREENED, SCREENED→CONFIRMED, CONFIRMED→PAPER, PAPER→SUSPENDED, SUSPENDED→PAPER, and X→RETIRED for each of SCREENED, CONFIRMED and PAPER. The legacy entries stay until Task 9.
- Produces (`domain/governance.py`):
  - `class StrategyTransition(Record)` with fields `strategy_key: Slug; version: SemVer; spec_hash: Sha256Hex; definition_id: uuid.UUID` (the new row), `previous_definition_id: uuid.UUID; from_status: StrategyStatus; to_status: StrategyStatus; trigger: Literal["rules", "owner"]; rule: str` (pattern `^[a-z][a-z0-9_.]{0,63}$`), `reason: str` (1–500 chars), `rules_sha256: Sha256Hex | None; rules_signed: bool; gate_thresholds_sha256: Sha256Hex | None; evidence: dict[str, Any]`.
  - `class GovernanceEvidence(Record)` with fields `kind: Literal["one_slot_reference", "forward_test"]; spec_hash: Sha256Hex; strategy_key: Slug; version: SemVer; data_from: UtcDatetime; data_to: UtcDatetime; costs: dict[str, Any]; pairs: list[str]; trades: list[dict[str, Any]]` (each `{"pair", "closed"` ISO 8601 UTC, `"r"` finite float`}`), `trades_sha256: Sha256Hex; engine_version: str`. Validators: `data_from < data_to`; every trade is well formed, with `closed` in `[data_from, data_to]`; `trades_sha256 == sha256(json.dumps(trades, sort_keys=True, separators=(",", ":")))`. Helper `trades_digest(trades: Sequence[Mapping[str, Any]]) -> str` and method `trade_rs() -> list[TradeR]`.
- Produces (`ledger.py`): `Ledger.record_all(items: Sequence[Record], *, newest_check: tuple[type[Record], dict[str, Any], uuid.UUID] | None = None) -> list[Record]` writes everything in one transaction. On PostgreSQL it first takes `pg_advisory_xact_lock(hashtext(<key>))`, where `<key>` is the filter's `strategy_key`. With `newest_check`, inside that transaction, it refuses with `StaleState("status changed meanwhile")` unless the newest row matching the filters has that id. It refuses `TradeProposal` and `FeatureSnapshot` (`TypeError`).
- Produces (`governance/states.py`):
  - `@dataclass(frozen=True) class RuleStamp: rules_sha256: str | None; rules_signed: bool; gate_thresholds_sha256: str | None`
  - `class TransitionRefused(ValueError)` with `reasons: list[str]`
  - `identity(ledger: Ledger, d: StrategyDefinition) -> str`: `evidence.trials.spec_hash(key, version, config_version.config_hash, code_hash)`, the hash `validate` and `research parity --strategy` already use. A missing config version raises `TransitionRefused`.
  - `ever_retired(ledger: Ledger, spec: str) -> bool`
  - `apply_transition(ledger: Ledger, current: StrategyDefinition, to: StrategyStatus, *, trigger: Literal["rules", "owner"], rule: str, reason: str, evidence: Mapping[str, Any], stamp: RuleStamp, event_kind: str, now: datetime, event_payload: Mapping[str, Any] | None = None) -> tuple[StrategyDefinition, StrategyTransition]`. It runs `domain.intelligence.transition` (refusal → `TransitionRefused`), refuses `to in FORWARD_STATUSES` when `ever_retired(identity)` with `"spec <hash8> was retired: a retired spec is never re-promoted"`, then `record_all([row, transition, SystemEvent(kind=event_kind, payload={strategy, version, from, to, definition_id, transition_id, rule, reason, **event_payload})], newest_check=(StrategyDefinition, {"strategy_key": key}, current.id))`. `StaleState` becomes `TransitionRefused(["status changed meanwhile"])`.
- Migration 0008 (`down_revision = "0007"`):
  - PostgreSQL: drop and re-add `ck_strategy_definitions_status` with the eight values.
  - SQLite: run `batch_alter_table("strategy_definitions", recreate="always")` with the new check, then re-create `strategy_definitions_no_update` and `strategy_definitions_no_delete` exactly as 0002 does.
  - Create `strategy_transitions` (indexes `(strategy_key, recorded_at)` and `(spec_hash)`) and `governance_evidence` (index `(spec_hash, kind, recorded_at)`), both with append-only triggers as 0007.
  - The downgrade refuses with a clear message when any row uses a new status.

- [ ] **Step 1: Write failing tests**:
  - `test_new_statuses_and_legacy_kept` (all eight values; `PAPER` and `VALIDATED` eligible when enabled, nothing else eligible).
  - `test_new_transitions_allowed` (parametrised over the new pairs) and `test_live_is_not_a_status` (`"LIVE" not in StrategyStatus.__members__`).
  - `test_transition_record_validates_rule_pattern`.
  - `test_evidence_trades_hash_mismatch_refused`, `test_evidence_trade_outside_range_refused` and `test_evidence_trade_rs_round_trip`.
  - Integration, over the `ledger_url` fixture (SQLite and PostgreSQL):
    - `test_migration_0008_upgrade_downgrade` (round trip on an empty ledger; downgrade refused with a PAPER row).
    - `test_new_tables_append_only` (UPDATE and DELETE raise).
    - `test_strategy_definitions_still_append_only_after_0008`.
    - `test_apply_transition_writes_three_rows_atomically` (a `SystemEvent` that fails validation leaves no new `StrategyDefinition` and no transition).
    - `test_illegal_transition_refused` (DRAFT→PAPER, SUSPENDED→CONFIRMED: refused, nothing written).
    - `test_retired_spec_hash_never_advances` (DRAFT row with a hash that has an older RETIRED row: →SCREENED refused, →RETIRED allowed).
    - `test_concurrent_transition_refused` (two `apply_transition` calls from the same `current`: the second raises `TransitionRefused(["status changed meanwhile"])`; one new row only).
    - `test_identity_matches_validate_spec_hash`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/domain tests/integration/test_migrations.py tests/integration/test_ledger_schema.py tests/integration/test_governance_states.py -q` and expect FAIL.
- [ ] **Step 3: Implement** the code above, register both tables in `LEDGER_RECORDS` and `INDEXES`, and check that `db setup` grants SELECT and INSERT on the new tables to `trading_app` (it walks `LEDGER_TABLES`; add `test_app_role_can_insert_governance_rows` to `tests/integration/test_app_role.py` if it does not cover this already).
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/integration/test_app_role.py -q` and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/domain src/trading_system/persistence src/trading_system/governance tests && git commit -m "feat(governance): status vocabulary, transition and evidence records, migration 0008"`

### Task 2: Governance rule set, hash, signature state and freeze reasons

**Files:**
- Create: `config/intelligence/governance.yaml`, `src/trading_system/governance/rules.py`
- Modify: `src/trading_system/evidence/calibration.py` (`set_hash_line` gains `fields: Collection[str] = _HASH_FIELDS`; `_stored_result` is renamed `stored_result` and kept importable under the old name), `src/trading_system/__main__.py` (`governance status`)
- Test: `tests/unit/governance/test_rules.py`, `tests/integration/test_governance_cli.py`

**Interfaces:**
- `governance.yaml` (all values provisional; quoted decimals; header comment states unsigned, provisional, and that any edit voids the signature and freezes promotion but not suspension or retirement):
  ```yaml
  approved_sha256: null
  screen:        {min_trades: 30, min_expectancy_r: "0"}
  suspension:    {min_dry_run_trades: 20, percentile: "0.05", bootstrap_samples: 10000, seed: 0}
  reinstatement: {min_forward_trades: 30, lower_bound_confidence: "0.80", min_lower_bound_r: "0",
                  bootstrap_samples: 10000, seed: 0, forward_every_days: 7}
  retirement:    {max_suspensions: 2, max_suspended_days: 90}
  replay:        {runs: 100, seed: 0, years: 2, trades_per_week: 3, win_r: "2", loss_r: "-1",
                  reference_edge_r: "0.2", decayed_edge_r: "-0.25", decay_after_trades: 60,
                  max_trades_to_suspend: 100, min_detections: 80, max_false_suspensions: 10}
  ```
- Produces (`rules.py`):
  - `GOVERNANCE_CODE_VERSION = "11.0"`, `SIGNED = "governance.signed"`.
  - Strict pydantic models `ScreenRule`, `SuspensionRule`, `ReinstatementRule`, `RetirementRule`, `ReplayTargets`, and `GovernanceRules(approved_sha256: str | None, screen, suspension, reinstatement, retirement, replay)`, with bounds `percentile ∈ (0, 0.5]`, `lower_bound_confidence ∈ [0.5, 1)`, `min_* ≥ 1`, `win_r > 0 > loss_r` and `loss_r < reference_edge_r < win_r`.
  - `GovernanceRules.rules_sha256() -> str` hashes every value except `approved_sha256`, plus `governance_code_version`, canonicalised exactly as `GateConfig.thresholds_sha256`.
  - `load_rules(path: Path) -> GovernanceRules`.
  - `@dataclass(frozen=True) class RuleState: current: GovernanceRules | None; error: str | None; signed_snapshot: GovernanceRules | None; signed: bool`.
  - `rule_state(path: Path, ledger: Ledger) -> RuleState`. `signed` is true only when the current file is readable, `approved_sha256 == rules_sha256()`, and the newest `governance.signed` event has `payload["rules_sha256"]` equal to it. `signed_snapshot` is the rule set stored in the newest such event, accepted only when its recomputed hash equals the stored one; otherwise it is None.
  - `stamp(state: RuleState, gate: GateConfig | None) -> RuleStamp`.
  - `freeze_reasons(state: RuleState, gate: GateConfig | None, risk_max_drawdown: Decimal, risk_per_trade: Decimal, kill_switch_on: bool) -> list[str]` gives the exact strings, in this order:
    - `"governance rules unusable: {error}"`
    - `"governance rules not signed (approved_sha256 does not match the current rules)"`
    - `"no governance.signed ledger event for the current rules"`
    - `promotion.UNSIGNED`
    - `"kill switch is on"`
  - `promotion_open(...) -> bool` is `not freeze_reasons(...)`.
- CLI: `governance status` prints `{"rules_sha256", "signed", "frozen": [...], "kill_switch": bool, "gate_signed": bool}` and exits 0. A configuration error prints `{"error": ...}` and exits 1.

- [ ] **Step 1: Write failing tests**:
  - `test_shipped_rules_load_and_are_unsigned`.
  - `test_every_value_is_in_the_hash` (parametrised over every leaf path of the shipped YAML except `approved_sha256`: a changed value changes `rules_sha256()`).
  - `test_comment_only_edit_keeps_hash`.
  - `test_code_version_in_hash` (monkeypatched `GOVERNANCE_CODE_VERSION`).
  - `test_bounds_refused` (percentile 0 and 0.6; `loss_r >= 0`).
  - `test_signed_needs_matching_file_and_ledger_event` (file hash only → unsigned; event only → unsigned; both → signed; event for another hash → unsigned).
  - `test_tampered_snapshot_ignored` (event whose rules do not re-hash to its `rules_sha256` → `signed_snapshot is None`).
  - `test_freeze_reasons_today` (shipped governance and gate files, risk from `config/risk/provisional.yaml`, kill switch off → exactly the 2nd, 3rd and 4th strings).
  - `test_kill_switch_freezes`.
  - `test_unreadable_rules_reason`.
  - `test_set_hash_line_other_fields`.
  - CLI: `test_governance_status_reports_frozen`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance tests/unit/evidence/test_calibration.py tests/integration/test_governance_cli.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add config/intelligence/governance.yaml src/trading_system/governance src/trading_system/evidence/calibration.py src/trading_system/__main__.py tests && git commit -m "feat(governance): hashed rule set, signature state and promotion freeze"`

### Task 3: Decision rules (pure): screen, suspend, reinstate, retire

**Files:**
- Create: `src/trading_system/governance/decisions.py`
- Test: `tests/unit/governance/test_decisions.py`

**Interfaces:**
- Consumes: `GovernanceRules` and its parts (Task 2); `evidence.stats.TradeR` and `expectancy_lower_bound`; `evidence.parity.ParityResult` and `passes`; `evidence.gate.ParityGate`; `domain.research.ResearchTrial` and `ParityCheck`.
- Produces:
  - `@dataclass(frozen=True) class Check: fire: bool; rule: str; reason: str; metrics: dict[str, Any]`
  - `reference_percentile(reference_r: Sequence[float], n: int, percentile: Decimal, samples: int, seed: int) -> float`: the `percentile` quantile (numpy default method) of `samples` means of `n` draws with replacement from `reference_r`, using `rng = np.random.default_rng([seed, n])` so that the value is reproducible per `n`.
  - `screen_check(trial: ResearchTrial | None, rule: ScreenRule) -> Check` (rule `screen.trial`). It reads the trade count and point expectancy from `metrics["trades"]`/`metrics["expectancy_r"]` (engine `freqtrade`) or `metrics["standalone"]["trades"|"expectancy_r"]` (engine `screener`). It fires when trades ≥ `min_trades` and expectancy > `min_expectancy_r`. A malformed metric does not fire, and the reason names it.
  - `confirm_check(check: ParityCheck | None, gate: ParityGate) -> Check` (rule `confirm.parity`). It recomputes with `evidence.inputs.latest_parity` semantics and `parity.passes`, never trusting the stored `passed`.
  - `suspension_checks(dry_run_r: Sequence[float], reference_r: Sequence[float] | None, parity_after_entry: ParityCheck | None, rule_sets: Sequence[SuspensionRule], gate_parity: ParityGate) -> list[Check]` gives every check that fires, from these rules:
    - `suspend.no_reference`: reference None or empty.
    - `suspend.expectancy`: for any rule set with `len(dry_run_r) >= min_dry_run_trades`, `mean(dry_run_r) < reference_percentile(reference_r, len(dry_run_r), …)`.
    - `suspend.data`: the parity check carries no counts, so it was refused before measuring; its `metrics["reason"]` goes into the reason.
    - `suspend.parity`: the parity check was measured and fails.
  - `reinstatement_check(forward: Sequence[TradeR], rule: ReinstatementRule, signed_rule: ReinstatementRule | None) -> Check` (rule `reinstate.forward`). It fires only when every given rule set passes: trades ≥ `min_forward_trades` and `expectancy_lower_bound(forward, confidence, n_boot=bootstrap_samples, seed=seed) > min_lower_bound_r`. `Insufficient` does not fire.
  - `retirement_check(suspensions: int, suspended_since: datetime, now: datetime, rule_sets: Sequence[RetirementRule]) -> Check`. Rules: `retire.suspended_twice` when `suspensions >= max_suspensions`, and `retire.suspended_days` when `now - suspended_since >= timedelta(days=max_suspended_days)`.
  - `risk_rule_sets(state: RuleState) -> list[GovernanceRules]`: `[current, signed_snapshot]` with None and duplicates removed. It is empty only when both are None.

- [ ] **Step 1: Write failing tests**:
  - `test_reference_percentile_known_values` (reference `[1.0]*50 + [-1.0]*50`, n=100, samples 20000: p5 ≈ −0.165 ± 0.02; same seed and n gives the same value; another n gives an independent stream).
  - `test_no_suspension_below_min_trades` (19 trades, all −1 R → no `suspend.expectancy`).
  - `test_suspends_at_20_trades_below_p5`.
  - `test_no_reference_fires`.
  - `test_parity_refused_is_data_failure` and `test_parity_failed_is_parity_failure` (stored `passed: true` but recomputed share 0.5 still fires).
  - `test_unsigned_loosening_cannot_weaken_suspension` (current `min_dry_run_trades` 500 plus signed 20 → fires at 20 trades).
  - `test_reinstatement_needs_30_and_bound` (29 trades → no; 30 trades with bound ≤ 0 → no; bound > 0 → yes).
  - `test_reinstatement_needs_every_rule_set`.
  - `test_retire_twice_and_90_days` (89 days 23 h → no; 90 days → yes).
  - `test_screen_check_both_engines_and_malformed`.
  - `test_confirm_never_trusts_stored_passed`.
  - Hypothesis property `test_percentile_monotone_in_percentile`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_decisions.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/governance/decisions.py tests/unit/governance && git commit -m "feat(governance): screen, suspension, reinstatement and retirement rules"`

### Task 4: Research side: one-slot reference and forward test as `GovernanceEvidence`

**Files:**
- Create: `src/trading_system/research/governance.py`
- Modify: `src/trading_system/__main__.py` (`research governance reference|forward`)
- Test: `tests/unit/research/test_governance_evidence.py`, `tests/integration/test_research_governance.py`

**Interfaces:**
- Consumes: `research.screener.data.load_frames`, `bases_from_frames`, `load_bases`; `research.screener.oneslot.one_slot`; `research.screener.engine.standalone`; `research.screener.costs.research_costs` and `CostModel.stressed`; `research.screener.trials.in_sample_end`; `governance.states.identity`; `domain.governance.GovernanceEvidence`, `trades_digest`.
- Produces:
  - `REFERENCE_ENGINE = f"screener {SCREENER_VERSION}/governance 11.0"`.
  - `class EvidenceRefused(ValueError)`.
  - `one_slot_reference(ledger: Ledger, bases: Mapping[str, PairBase], key: str, version: str, spec: str, strategy: StrategySpec, params: Mapping[str, float], *, start: datetime, end: datetime, costs: CostModel, half_spread: float, min_quote_volume_24h: float, fundamentals: FundamentalsView | None, now: datetime) -> GovernanceEvidence`. It is the one-slot view (the trading the dry-run does) on the **allowlisted pairs** (`config/freqtrade/pairs.json`, as parity), at **base** research costs, over `[start, end)` with `end ≤ in_sample_end(ledger, now)` (otherwise `EvidenceRefused`, before data is read). It records `kind="one_slot_reference"`. It refuses with fewer than 20 trades (`"reference has {n} trades; at least 20 needed"`): with nothing to compare against, the strategy cannot be promoted.
  - `forward_test(ledger: Ledger, bases: Mapping[str, PairBase], key: str, version: str, spec: str, strategy: StrategySpec, params: Mapping[str, float], *, suspended_at: datetime, end: datetime, costs: CostModel, half_spread: float, fundamentals: FundamentalsView | None, now: datetime) -> GovernanceEvidence`. It is the standalone view on the point-in-time **universe members**, at **stressed** costs (gate.yaml `in_sample.stress_fee_multiplier` and `stress_slippage_multiplier`). Signal candles open at or after `suspended_at`, and `end ≤ now`. This is the only screener path allowed to read holdout-window data: it is a fixed spec evaluated on data that arrived after its suspension, not a selection, so it is neither a trial nor a holdout access (D-78). It records `kind="forward_test"`, with `data_from = suspended_at` and `costs` that include the multipliers.
- CLI (research image only):
  - `research governance reference --strategy KEY [--from YYYYMMDD] [--now]` uses the registry module (`--from` defaults to the universe `history_from`).
  - `research governance forward --strategy KEY [--now]` reads `suspended_at` from the newest `StrategyTransition` into SUSPENDED for the key's current row. It refuses unless the current row is SUSPENDED.
  - Both print `{"kind", "spec_hash", "trades", "evidence_id"}`, exit 0 when the record is written, and exit 1 with `{"refused": ...}`.

- [ ] **Step 1: Write failing tests**:
  - `test_reference_is_one_slot_base_costs` (synthetic `PairBase`s from `statekit`: trades equal `one_slot(...)` at `research_costs`; record kind, pairs, costs, digest).
  - `test_reference_refuses_range_into_holdout` (nothing read: the loader is a spy that is never called).
  - `test_reference_refuses_under_20_trades`.
  - `test_forward_uses_only_post_suspension_signals` (no trade entry before `suspended_at`).
  - `test_forward_is_standalone_at_stressed_costs`.
  - `test_forward_refuses_when_not_suspended`.
  - `test_spec_hash_is_registry_identity` (equals `identity` of the ledger row).
  - Integration `test_research_governance_cli_records_evidence` (SQLite ledger, store fixture from Phase 10 `test_research_cli.py`).
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_governance_evidence.py tests/integration/test_research_governance.py -q` and expect FAIL.
- [ ] **Step 3: Implement.** The loading code is factored from `_parity_run` (frames → bases → simulation) into a helper in `__main__.py` (`_registry_target(config_dir, key)`) shared by parity and both commands.
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/unit/test_package.py -q` and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/research/governance.py src/trading_system/__main__.py tests && git commit -m "feat(research): one-slot reference and forward test recorded as governance evidence"`

### Task 5: Research governance job (references, forward tests, parity refresh)

**Files:**
- Modify: `src/trading_system/research/service.py` (`governance_job`, `research_jobs(..., governance=...)`), `src/trading_system/research/config.py` and `config/research/data.yaml` (schedule `governance: {at: "07:00", tz: UTC}`, after the inbox), `src/trading_system/__main__.py` (builds the job, injecting the parity runner)
- Test: `tests/unit/research/test_service.py`, `tests/integration/test_research_governance.py`

**Interfaces:**
- Produces: `governance_job(ledger: Ledger, keys: Callable[[], Sequence[str]], reference: Callable[[str, datetime], GovernanceEvidence], forward: Callable[[str, datetime], GovernanceEvidence], parity: Callable[[str, datetime], ParityCheck], every_days: int) -> Callable[[datetime], JobResult]`. In each pass, for each registry key (newest row `d`, `spec = identity(d)`):
  - status CONFIRMED, PAPER or VALIDATED with no `one_slot_reference` for `spec` → `reference(key, now)`;
  - status PAPER or VALIDATED whose newest `ParityCheck` for `spec` has `data_to < in_sample_end(now)` → `parity(key, now)` over `[history_from, in_sample_end)` (D-77: the holdout rolls quarterly, so new in-sample data reaches parity once a quarter);
  - status SUSPENDED whose newest `forward_test` for `spec` (with `data_from` = that suspension) is missing or older than `every_days` → `forward(key, now)`.
  
  `EvidenceRefused` and `ScreenRefused` become notes, not failures. Any other exception gives `JobResult(False, …, [Alert("warning", "research.governance", …)])`. The job writes no status.
- `__main__` wires `parity` through the existing `_parity_run` with a `--strategy` target. The `research` package still never imports `integrations.freqtrade`.

- [ ] **Step 1: Write failing tests**:
  - `test_job_records_missing_reference_for_confirmed_and_paper`.
  - `test_job_reruns_parity_after_quarter_roll` (in-sample end moved past the newest check's `data_to` → parity called once; not again in the same quarter).
  - `test_job_runs_forward_weekly_while_suspended` (day 0 → called; day 3 → not; day 7 → called).
  - `test_job_never_writes_status` (no `StrategyDefinition` or `StrategyTransition` rows added).
  - `test_refusals_are_notes`.
  - `test_research_jobs_include_governance_last`.
  - `test_schedule_key_required` (config without `governance` → error as for other keys).
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_service.py tests/integration/test_research_governance.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/unit/test_package.py -q` and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/research src/trading_system/__main__.py config/research/data.yaml tests && git commit -m "feat(research): daily governance evidence job (references, forward tests, quarterly parity)"`

### Task 6: Two-year replay of suspension and retirement

**Files:**
- Create: `src/trading_system/governance/replay.py`
- Modify: `src/trading_system/__main__.py` (`governance replay`)
- Test: `tests/unit/governance/test_replay.py`, `tests/integration/test_governance_cli.py`

**Interfaces:**
- Consumes: `GovernanceRules`, `decisions.reference_percentile`, `suspension_checks`, `reinstatement_check`, `retirement_check`.
- Produces:
  - `@dataclass(frozen=True) class ReplayResult: rules_sha256: str; runs: int; seed: int; trades_per_run: int; detections: int; early_suspensions: int; false_suspensions: int; median_trades_to_suspend: float | None; p80_trades_to_suspend: float | None; retirement_checks: dict[str, bool]; passed: bool; failed: list[str]` with `to_json() -> dict[str, Any]`.
  - `replay(rules: GovernanceRules, *, runs: int | None = None, seed: int | None = None) -> ReplayResult`.
  - `write_replay(result: ReplayResult, out_dir: Path) -> tuple[Path, Path]` writes `replay-<rules8>.json` and `.md`.
- Model:
  - Trades are `win_r` with probability `p(e) = (e − loss_r) / (win_r − loss_r)`, otherwise `loss_r`.
  - `trades_per_run = round(years × 52 × trades_per_week)` (312).
  - One reference of `trades_per_run` trades at `reference_edge_r`, drawn from `default_rng(seed)`, is shared by all runs. A percentile table for n = `min_dry_run_trades` … `trades_per_run` is computed once with `reference_percentile`.
  - Run i uses `default_rng([seed, i])`. In the stable path every trade has `reference_edge_r`. In the decaying path the first `decay_after_trades` trades have `reference_edge_r` and the rest `decayed_edge_r`.
  - The cumulative mean is checked after every trade from `min_dry_run_trades` on, as the ops job does.
  - Detection: the first suspension of the decaying path lies in `(decay_after_trades, decay_after_trades + max_trades_to_suspend]`. A suspension before the onset counts as an early suspension, not a detection. False suspension: any suspension of the stable path.
- Retirement checks (deterministic timelines through the same functions, no ledger):
  - `ninety_days`: suspended at t0, every forward test fails → not retired at t0 + 89 d 23 h, retired at t0 + 90 d.
  - `second_suspension`: suspended, reinstated on passing forward trades, suspended again → retired at that second suspension.
  - `forward_not_holdout`: forward trades closed before `suspended_at` are refused by `forward_test`'s contract, which this check asserts through `GovernanceEvidence` validation.
  - `owner_forced_sticky`: an owner-forced suspension is not reinstated by passing forward trades.
- `passed` = `detections ≥ min_detections`, `false_suspensions ≤ max_false_suspensions`, and every retirement check true. `failed` names each miss, for example `"detections 74 < 80"`.
- CLI: `governance replay --out reports/governance [--runs N] [--seed S]` prints the summary JSON and exits 0 on pass, 1 on fail. A reduced `--runs` is labelled `"runs": N` and can never be used as rulebook evidence (Task 7 requires `runs == rules.replay.runs`).

- [ ] **Step 1: Write failing tests**:
  - `test_replay_is_deterministic` (same seed twice → equal JSON).
  - `test_detects_decay_with_shipped_rules` (`runs=100`: `detections >= 80`, `false_suspensions <= 10`; assumption from a plan-time simulation: about 90 detections and 3 false suspensions; if this fails on the implementer's run, report the numbers and do not change targets or rules).
  - `test_no_edge_change_rarely_suspends`.
  - `test_retirement_checks_all_true`.
  - `test_failed_lists_misses` (rules with `min_detections: 101` → `passed is False`, `failed == ["detections N < 101"]`).
  - `test_reference_shared_across_runs`.
  - `test_replay_cli_writes_reports`.
  - Speed: `test_replay_100_runs_under_60s` (marked `slow`; CI runs it on 3.14 only).
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_replay.py -q` and expect FAIL.
- [ ] **Step 3: Implement** with a vectorised percentile table (one `(samples × n)` draw per n, in chunks of 1,000 samples to bound memory).
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/integration/test_governance_cli.py -q` and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/governance/replay.py src/trading_system/__main__.py tests && git commit -m "feat(governance): two-year replay of suspension and retirement rules"`

### Task 7: Rulebook generator with its test evidence

**Files:**
- Create: `src/trading_system/governance/rulebook.py`, `docs/GOVERNANCE_RULEBOOK.md` (generated)
- Modify: `src/trading_system/__main__.py` (`governance rulebook`)
- Test: `tests/unit/governance/test_rulebook.py`, `tests/integration/test_governance_cli.py`

**Interfaces:**
- Consumes: `load_rules`, `GovernanceRules.rules_sha256` (Task 2); `ReplayResult`, `replay` (Task 6); `evidence.gate.load_gate`, `GateConfig.thresholds_sha256`; `evidence.calibration.stored_result`, `failed_targets` and `calibration_key`; `config.risk.load_risk_config`.
- Produces:
  - `RULEBOOK_VERSION = "1"`.
  - `@dataclass(frozen=True) class RuleText: source: Literal["governance", "gate"]; path: str` (dotted YAML path), `words: str` (plain-words template with `{value}`), `rationale: str`.
  - `RULES: tuple[RuleText, ...]`: one entry per leaf of `governance.yaml` (except `approved_sha256`) and of `gate.yaml` (except both hash lines). Rationales cite spec sections, for example "6.5: suspension compares with the one-slot simulation because that is the trading dry-run does".
  - `@dataclass(frozen=True) class EvidenceItem: name: Literal["gate_calibration", "governance_replay"]; status: Literal["passing", "failing", "missing"]; lines: list[str]; sha256: str | None`.
  - `calibration_evidence(path: Path | None, gate: GateConfig, risk_max_drawdown: Decimal, risk_per_trade: Decimal) -> EvidenceItem`. It is `missing` without a file. It is `failing` when the result did not pass, misses a target (recomputed with `failed_targets`), was made for other thresholds (`thresholds_sha256`), or for other risk values (`calibration_sha256 != calibration_key`), or when gate.yaml `calibration_sha256` does not equal the key. Each reason is one line. `sha256` is that of the file bytes.
  - `replay_evidence(result: ReplayResult, rules: GovernanceRules) -> EvidenceItem`. It is `failing` unless `result.passed`, `result.rules_sha256 == rules.rules_sha256()`, and `result.runs == rules.replay.runs`.
  - `render(rules: GovernanceRules, gate: GateConfig, risk_max_drawdown: Decimal, risk_per_trade: Decimal, evidence: Sequence[EvidenceItem], calibration_name: str | None) -> str`. The output is byte-deterministic: no clock, no absolute paths. It contains:
    - a header block of `key: value` lines: `rulebook_version`, `governance_code_version`, `rules_sha256`, `gate_thresholds_sha256`, `gate_code_version`, `calibration_file`, `calibration_sha256_of_file`, `evidence_complete: true|false`;
    - a section per state transition (spec 6.5 order) listing its rules, each "value — words — rationale";
    - "What always works unsigned" (suspension, retirement, kill switch, forced demotion);
    - "Evidence" with each item's status and lines;
    - "What signing authorises" (autonomous promotion under these values only; never LIVE; nothing about risk limits).
  - `generate(config_dir: Path, calibration: Path | None) -> tuple[str, bool]` returns the text and whether the evidence is complete and passing. It runs `replay(rules)` in process.
- CLI:
  - `governance rulebook [--calibration PATH] [--out docs/GOVERNANCE_RULEBOOK.md]` writes the file and prints `{"out", "rules_sha256", "evidence_complete", "evidence": {name: status}}`. It exits 0 even when the evidence is incomplete, because the rulebook shows the gaps.
  - `governance rulebook --check [--calibration PATH]` exits 1 when the file differs from a fresh generation.
- The committed `docs/GOVERNANCE_RULEBOOK.md` is generated with no calibration file, so the gate calibration evidence is `missing` and `evidence_complete: false` (verified fact today, D-42).

- [ ] **Step 1: Write failing tests**:
  - `test_every_rule_value_has_text` (the set of `RULES` paths equals the leaf paths of both shipped YAML files, minus hash lines).
  - `test_render_is_deterministic`.
  - `test_rulebook_shows_every_value` (each leaf's canonical value string appears).
  - `test_missing_calibration_is_incomplete`.
  - `test_calibration_for_other_thresholds_fails` and `test_calibration_targets_recomputed` (a JSON saying `passed: true` with power 23 of 100 → failing, line `"power 23 < 80"` from `failed_targets`).
  - `test_replay_for_other_rules_fails` and `test_reduced_replay_runs_fail`.
  - `test_committed_rulebook_current` (`governance rulebook --check` exits 0 on the repo).
  - `test_rules_edit_makes_rulebook_stale`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_rulebook.py tests/integration/test_governance_cli.py -q` and expect FAIL.
- [ ] **Step 3: Implement**, then generate `docs/GOVERNANCE_RULEBOOK.md` with `uv run python -m trading_system governance rulebook`.
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/governance/rulebook.py src/trading_system/__main__.py docs/GOVERNANCE_RULEBOOK.md tests && git commit -m "feat(governance): rulebook generated from the rules with its test evidence"`

### Task 8: Signing command

**Files:**
- Create: `src/trading_system/governance/signing.py`
- Modify: `src/trading_system/__main__.py` (`governance sign`)
- Test: `tests/unit/governance/test_signing.py`, `tests/integration/test_governance_cli.py`

**Interfaces:**
- Consumes: `rulebook.generate`, `load_rules`, `rules.SIGNED`, `calibration.set_hash_line(..., fields=("approved_sha256",))`.
- Produces:
  - `class SignRefused(ValueError)` with `reasons: list[str]`.
  - `sign_rules(config_dir: Path, rulebook: Path, calibration: Path | None, ledger: Ledger, now: datetime) -> str`. It refuses (nothing written, every reason listed) unless:
    - (a) the rulebook file exists and its bytes equal `generate(config_dir, calibration)[0]` (`"rulebook is not current: regenerate it with governance rulebook"`);
    - (b) `generate(...)[1]` is true (`"rulebook evidence is incomplete or failing: {name}: {status}"` per item);
    - (c) the rules load.
  
  Then it writes `approved_sha256: <rules_sha256>` into `governance.yaml`, re-reads the file to verify, and records `SystemEvent(kind="governance.signed", payload={"rules_sha256", "rules": rules.model_dump(mode="json"), "rulebook_sha256", "calibration_file_sha256", "replay_rules_sha256", "gate_thresholds_sha256"})`. If the ledger write fails after the file write, the hash line goes back to its old value and `SignRefused` is raised. It returns the hash.
- CLI: `governance sign --rulebook docs/GOVERNANCE_RULEBOOK.md [--calibration PATH]` first prints to stderr: `WARNING (owner only): signing authorises autonomous promotion, suspension and retirement of strategies under these rules. It never authorises live trading.` It prints `{"approved_sha256"}` and exits 0, or prints `{"refused": [...]}` and exits 1.

- [ ] **Step 1: Write failing tests**:
  - `test_sign_refused_today` (shipped files, rulebook generated without calibration → refused with the gate_calibration `missing` reason; `governance.yaml` bytes unchanged; no event).
  - `test_sign_refused_when_rulebook_stale`.
  - `test_sign_refused_when_replay_fails`.
  - `test_sign_succeeds_with_passing_evidence` (tmp config dir with a gate.yaml whose `calibration_sha256` is set by `record_calibration` from a monkeypatched passing `CalibrationResult`, and the replay monkeypatched to pass → file hash written, event recorded, `rule_state(...).signed is True`).
  - `test_any_edit_after_signing_voids_and_freezes` (edit one value → `signed False`, `freeze_reasons` contains the "not signed" string).
  - `test_sign_rolls_back_file_when_ledger_fails`.
  - `test_sign_cli_warns_on_stderr`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_signing.py tests/integration/test_governance_cli.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/governance/signing.py src/trading_system/__main__.py tests && git commit -m "feat(governance): owner signing that requires a current rulebook with passing evidence"`

### Task 9: Promotion on the new states; legacy path closed

**Files:**
- Modify: `src/trading_system/strategies/promotion.py`, `src/trading_system/domain/intelligence.py` (legacy transitions removed), `src/trading_system/evidence/inputs.py` (`has_validated` → `has_live`, the `PHASE_11` text), `src/trading_system/integrations/freqtrade/validation.py` (uses `has_live`; message text), `src/trading_system/ops/report.py` (`promoted_at` for `LIVE_STATUSES`; "No PAPER strategy"), `user_data/strategies/ConductorStrategy.py` (docstring), `src/trading_system/__main__.py` (`strategy` commands)
- Test: `tests/unit/strategies/test_promotion.py`, `tests/integration/test_promotion_flow.py`, `tests/unit/evidence/test_inputs.py`, `tests/unit/integrations/test_validation.py`, `tests/integration/test_daily_report.py`, `tests/contract/test_pipeline_contract.py`

**Interfaces:**
- Consumes: `apply_transition`, `RuleStamp`, `identity` (Task 1); `rule_state`, `stamp` (Task 2); `GovernanceEvidence` (Task 1).
- Produces (`promotion.py`):
  - `check_promotion(...)` (signature unchanged) now requires `current.status is CONFIRMED` (`"status is {s}; only CONFIRMED can be promoted"`) and adds `NO_REFERENCE = "no one-slot reference for this spec (research governance reference)"` when no `GovernanceEvidence(kind="one_slot_reference", spec_hash=identity)` exists. Every Phase 8 and 10 check stays.
  - `promotion_payload(report: dict[str, Any], digest: str, report_name: str, key: str, cfg: GateConfig, reference_id: uuid.UUID) -> dict[str, Any]` (the existing payload plus `reference_id`).
  - `promote(ledger, key, report_path, reason, cfg, risk_max_drawdown, risk_per_trade, now, *, stamp: RuleStamp) -> StrategyDefinition`: CONFIRMED → PAPER through `apply_transition(trigger="owner", rule="owner.promote", event_kind=PROMOTED, event_payload=promotion_payload(...))`. The gate is still required. The governance signature is not required for this explicit owner command (CLAUDE.md), and the kill switch still refuses it.
  - `suspend` and `retire` route through `apply_transition(trigger="owner", rule="owner.suspend" | "owner.retire")`.
  - `mark_backtested` is removed.
  - `evidence_for`, `promoted_at` and `_promotion_event` match rows in `LIVE_STATUSES`. A SUSPENDED → PAPER return keeps the evidence of the original promotion of that exact spec.
- `evidence/inputs.py`: `has_live(ledger) -> bool` (newest row in `LIVE_STATUSES`) and `require_no_live(ledger) -> None`. `PHASE_11 = "system comparison with PAPER strategies is not built (D-44)"`; the constant name is kept for imports.
- `domain/intelligence.py`: DRAFT→BACKTESTED, BACKTESTED→VALIDATED and SUSPENDED→VALIDATED are removed. BACKTESTED→SCREENED, BACKTESTED→RETIRED, VALIDATED→SUSPENDED and VALIDATED→RETIRED remain for legacy rows.
- CLI: `strategy mark-backtested` is removed. `strategy promote` help: `"CONFIRMED -> PAPER; refused unless the signed evidence gate passes and a one-slot reference exists"`. `strategy suspend` help: `"PAPER -> SUSPENDED"`.

- [ ] **Step 1: Write failing tests**:
  - `test_only_confirmed_can_be_promoted` (DRAFT, SCREENED and BACKTESTED refused).
  - `test_promotion_needs_reference`.
  - `test_promotion_still_refused_today` (shipped gate.yaml → `UNSIGNED` in reasons).
  - `test_promote_writes_transition_record` (with a monkeypatched passing gate: row PAPER, `StrategyTransition` with `trigger "owner"`, `rule "owner.promote"`, evidence containing `report_sha256` and `reference_id`, `strategy.promoted` event).
  - `test_paper_strategy_is_eligible_and_ranked` (`evidence_for` returns its holdout evidence).
  - `test_reinstated_strategy_keeps_promotion_evidence`.
  - `test_legacy_transitions_refused` (DRAFT→BACKTESTED, BACKTESTED→VALIDATED).
  - `test_mark_backtested_command_gone` (CLI exit 2).
  - `test_has_live_blocks_second_promotion` (one PAPER → `check_promotion` returns `[PHASE_11]`).
  - In `test_validation.py`, update the Phase 11 expectations to the new text.
  - In `test_daily_report.py`: `test_dry_run_clock_starts_at_paper`.
  - Contract: `test_paper_strategy_trades_in_dry_run_path` (the Conductor pipeline with a ledger row PAPER behaves as VALIDATED did: a candidate reaches the risk engine and is approved only by it).
- [ ] **Step 2: Run** `uv run pytest tests/unit/strategies tests/unit/evidence tests/unit/integrations/test_validation.py tests/integration/test_daily_report.py tests/integration/test_promotion_flow.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command, `uv run pytest -q`, and on 3.14 `uv run pytest tests/contract -q`; expect PASS.
- [ ] **Step 5: Commit** `git add src user_data tests && git commit -m "feat(strategies): promotion is CONFIRMED -> PAPER with a one-slot reference; legacy statuses closed"`

### Task 10: Autonomous governance job in ops (replaces the D-39 drift pause)

**Files:**
- Create: `src/trading_system/ops/governance.py`
- Delete: `src/trading_system/ops/drift.py`, `tests/unit/ops/test_drift.py`, `tests/integration/test_drift_pause.py` (their scenarios are re-expressed below)
- Modify: `src/trading_system/ops/service.py` (job `governance` replaces `drift`; the report job and `__main__`'s `ops report` pass `pauses={}` until Task 12 removes the parameter), `src/trading_system/ops/config.py` (`DriftConfig` removed; schedules need `governance` instead of `drift`), `config/ops/ops.yaml` (`version: 1.2.0`; `governance: {every_minutes: 60}`; `drift:` section removed), `src/trading_system/integrations/freqtrade/pipeline.py` (`current_evidence` no longer reads drift pauses), `src/trading_system/intelligence/evaluation/trades.py` and `ledger_view.py` (`TradeOutcome.definition_id: uuid.UUID | None = None`), `src/trading_system/__main__.py` (`governance run-once`; `strategy clear-pause` removed), `docker-compose.yml` (ops: `./config/intelligence:/freqtrade/config/intelligence:ro`)
- Test: `tests/unit/ops/test_governance_job.py`, `tests/integration/test_governance_job.py`, `tests/integration/test_ops_service.py`, `tests/security/test_compose.py`, `tests/unit/test_package.py`

**Interfaces:**
- Consumes: Tasks 1–3 and 9. Also `evidence.inputs.latest_parity`, `evidence.gate.load_gate`, `config.risk.load_risk_config`, `risk.controls.emergency_stop_active` and `intelligence.evaluation.ledger_view.trade_outcomes`.
- Produces:
  - `@dataclass(frozen=True) class GovernancePaths: config_dir: Path; reports_dir: Path` (`reports_dir / "validation"` holds `validate` reports).
  - `find_promotion_report(validation_dir: Path, spec: str) -> Path | None`: the newest file, by name, with `schema == SCHEMA`, `report_spec_hash(report) == spec` and `holdout.label == FIRST_USE`. Unreadable files are skipped.
  - `@dataclass(frozen=True) class GovernanceRun: transitions: list[StrategyTransition]; frozen: list[str]; notes: list[str]; alerts: list[Alert]`.
  - `run_once(ledger: Ledger, keys: Sequence[str], paths: GovernancePaths, now: datetime) -> GovernanceRun`.
  - `governance_job(ledger: Ledger, keys: Callable[[], Sequence[str]], paths: GovernancePaths) -> Callable[[datetime], JobResult]`.
- `run_once` algorithm (per key, newest row `d`, `spec = identity(d)`; risk-reducing steps first):
  1. `state = rule_state(...)`, `sets = risk_rule_sets(state)`. A gate or risk file that fails to load becomes a freeze reason; it does not stop the risk-reducing steps.
  2. If `d.status in LIVE_STATUSES`:
     - With `sets` empty, suspend with `suspend.rules_unusable`.
     - Otherwise collect `dry_run_r`: outcomes whose `definition_id` belongs to a row with identity `spec`, closed after the newest transition of this spec into PAPER (the promotion or the reinstatement; for legacy VALIDATED with no transition, the promotion event time).
     - `reference_r` is the newest `one_slot_reference` for `spec`. Its `trade_rs()` failing validation counts as missing.
     - `parity_after_entry` is the newest `ParityCheck` for `spec` recorded after that entry.
     - Run `suspension_checks` with `[r.suspension for r in sets]` (and `retirement_check` below with `[r.retirement for r in sets]`). The first firing check (in the order no_reference, data, parity, expectancy) triggers PAPER → SUSPENDED with `trigger="rules"`, `event_kind="strategy.suspended"`. The evidence holds `n`, `mean_r`, `p5_r` (the percentile value), `reference_id` and `reference_trades`, `parity_check_id`, and every firing check's metrics.
     - Any exception while evaluating a LIVE strategy suspends it with `suspend.error` (`"{type}: {message}"[:300]`).
  3. If SUSPENDED (including one just suspended in step 2):
     - `suspensions` = the count of `StrategyTransition` rows into SUSPENDED for `spec` (owner-forced included). `suspended_since` is the newest one.
     - If `retirement_check` fires, the strategy goes SUSPENDED → RETIRED with `event_kind="strategy.retired"`.
  4. `frozen = freeze_reasons(...)`. If it is non-empty, no forward step runs. The freeze reasons go into the JobResult note, once per run, and are not alerted.
  5. Forward steps, at most one per key per run, with `trigger="rules"`:
     - DRAFT/BACKTESTED → SCREENED (`screen.trial`) on the newest selecting trial for `spec`.
     - SCREENED → CONFIRMED (`confirm.parity`) on the newest `ParityCheck` for `spec`.
     - CONFIRMED → PAPER (`promote.gate`) when `find_promotion_report` finds a report and `check_promotion(...)` returns `[]`. The payload is `promotion_payload(...)` and `event_kind=PROMOTED`. Otherwise it is a note listing the reasons.
     - SUSPENDED → PAPER (`reinstate.forward`) on the newest `forward_test` for `spec` whose `data_from` is the current suspension's time, unless the suspension was owner-forced and not released (Task 11 `owner_forced`; until Task 11 this is treated as forced whenever `trigger == "owner"`).
  6. Alerts:
     - `critical` per suspension and retirement: `"{key} {version} SUSPENDED ({rule}): {reason}. It opens no new trades."`
     - `info` per promotion or reinstatement.
     - `critical` `governance.rules` when the rules are unusable.
- The pipeline's `current_evidence` is `promotion_evidence(ledger, current)`: status alone decides. A suspended strategy has no evidence, scores ≤ 0 and is never selected. Its open trades keep their exits.

- [ ] **Step 1: Write failing tests** (integration on the `ledger_url` fixture; dry-run outcomes built with the Phase 7 `test_daily_report.py` helpers):
  - `test_unsigned_no_forward_transition` (DRAFT with a passing screen trial, shipped rules → still DRAFT; note lists the freeze reasons).
  - `test_signed_but_gate_unsigned_still_frozen` (rules signed through `sign_rules` with monkeypatched evidence; gate unsigned → no forward step).
  - `test_end_to_end_frozen_today` (shipped config dir copy: CONFIRMED with a report and a reference → stays CONFIRMED).
  - `test_signed_open_advances_one_step_per_run` (all signatures monkeypatched valid: DRAFT → SCREENED, then → CONFIRMED, then → PAPER over three runs; each with a `StrategyTransition` whose `rules_signed is True` and whose evidence names the trial id, parity check id and report sha).
  - `test_suspends_below_p5_unsigned` (PAPER, shipped unsigned rules, 20 trades of −1 R → SUSPENDED, critical alert).
  - `test_missing_reference_suspends`.
  - `test_parity_failure_after_entry_suspends` and `test_parity_before_entry_ignored`.
  - `test_edited_rules_still_suspend_with_signed_snapshot`.
  - `test_unusable_rules_still_suspend` (file deleted, signed snapshot in the ledger → expectancy suspension still fires).
  - `test_unusable_rules_without_snapshot_suspend_paper`.
  - `test_error_while_evaluating_live_suspends`.
  - `test_second_suspension_retires` and `test_ninety_days_suspended_retires`.
  - `test_reinstates_on_forward_evidence_when_open` and `test_no_reinstatement_when_frozen`.
  - `test_reinstated_strategy_counts_trades_since_reinstatement`.
  - `test_trades_of_other_spec_hash_ignored`.
  - `test_job_never_writes_config` (config dir byte-identical after runs).
  - `test_job_never_records_orders_or_decisions` (no `TradeProposal`, `RiskDecision` or `Order` rows added).
  - `test_find_promotion_report_newest_first_use`.
  - In `test_ops_service.py`: `test_schedules_need_governance_not_drift`.
  - In `test_compose.py`: `test_ops_mounts_intelligence_config_read_only`.
  - In `test_package.py`: `test_governance_and_ops_never_import_research` (explicit list: every module under `governance/` and `ops/`).
  - Contract (3.14): `test_suspension_stops_entries_next_candle` (the ledger row moves to SUSPENDED between two candles → no entry decision for that strategy afterwards; an open trade still exits).
- [ ] **Step 2: Run** `uv run pytest tests/unit/ops tests/integration/test_governance_job.py tests/integration/test_ops_service.py tests/security/test_compose.py tests/unit/test_package.py -q` and expect FAIL.
- [ ] **Step 3: Implement**, delete the drift module, and update `ops/__init__.py` docstring.
- [ ] **Step 4: Run** `uv run pytest -q` and, on 3.14, `uv run pytest tests/contract -q`; expect PASS.
- [ ] **Step 5: Commit** `git add -A src config/ops docker-compose.yml tests && git commit -m "feat(ops): autonomous governance job; promotion frozen unless signed, suspension and retirement always on (replaces D-39 drift pause)"`

### Task 11: Kill switch and forced demotion

**Files:**
- Create: `src/trading_system/governance/owner.py`
- Modify: `src/trading_system/__main__.py` (`governance kill-switch|demote|release`; `strategy suspend|retire` call `owner.demote`), `src/trading_system/ops/governance.py` (uses `owner.owner_forced`)
- Test: `tests/unit/governance/test_owner.py`, `tests/integration/test_governance_cli.py`, `tests/contract/test_pipeline_contract.py`

**Interfaces:**
- Produces:
  - `RELEASED = "governance.released"`.
  - `kill_switch(ledger: Ledger, on: bool, reason: str, now: datetime) -> SystemEvent`: a thin alias of `risk.controls.set_emergency_stop`, writing the same `risk.emergency_stop.*` events (D-83). No new mechanism exists and no limit changes.
  - `demote(ledger: Ledger, key: str, to: Literal["SUSPENDED", "RETIRED"], reason: str, now: datetime, stamp: RuleStamp) -> StrategyTransition` uses `apply_transition(trigger="owner", rule=f"owner.{to.lower()}")`. SUSPENDED is allowed from PAPER or VALIDATED. RETIRED is allowed from any status but RETIRED. A blank reason is refused. It works signed or unsigned and with the kill switch on.
  - `owner_forced(ledger: Ledger, d: StrategyDefinition) -> bool`: true when the newest transition into `d`'s SUSPENDED row has `trigger == "owner"` and no `governance.released` event for that row's `definition_id` came after it.
  - `release(ledger: Ledger, key: str, reason: str, now: datetime) -> SystemEvent` is refused unless the current row is an owner-forced SUSPENDED. It hands the strategy back to the rules, so reinstatement then needs forward evidence like any suspension.
- CLI:
  - `governance kill-switch on|off --reason TEXT` prints `{"event", "at"}`.
  - `governance demote KEY --to SUSPENDED|RETIRED --reason TEXT`. RETIRED first prints to stderr: `"RETIRED is permanent for this spec: it can never be promoted again."`
  - `governance release KEY --reason TEXT`.
  - `risk emergency-stop` stays as it is, and both commands set the same state.

- [ ] **Step 1: Write failing tests**:
  - `test_kill_switch_is_the_emergency_stop` (after `kill_switch(on)`, `controls.emergency_stop_active` is true and `freeze_reasons` contains `"kill switch is on"`).
  - `test_kill_switch_changes_no_limit` (`config/risk/provisional.yaml` bytes and `RiskConfig` unchanged).
  - `test_demote_works_unsigned_and_with_kill_switch`.
  - `test_demote_suspended_only_from_live`.
  - `test_retire_any_and_permanent` (then the job cannot advance that spec).
  - `test_owner_forced_suspension_not_auto_reinstated` and `test_release_hands_back_to_rules`.
  - `test_release_refused_unless_forced`.
  - `test_strategy_suspend_alias_writes_owner_transition`.
  - Contract (3.14): `test_kill_switch_mid_candle_blocks_next_entry`. Set the stop from inside the Conductor's decision for candle t, after the stake is decided (a hook on `_decide_stake`). Then: no trade has an open date after candle t + 1 h. An approval decided before the stop is refused by `confirm_trade_entry` (the trade list is empty for that pair). Every `RiskDecision` after the stop is not APPROVED and names `EMERGENCY_STOP`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_owner.py tests/integration/test_governance_cli.py -q` and, on 3.14, `uv run pytest tests/contract/test_pipeline_contract.py -q`; expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same commands and expect PASS.
- [ ] **Step 5: Commit** `git add src tests && git commit -m "feat(governance): kill switch, forced demotion and release (owner commands)"`

### Task 12: Library view in the daily report and CLI

**Files:**
- Create: `src/trading_system/governance/library.py`
- Modify: `src/trading_system/ops/report.py` (`DailyReport.library`, `DailyReport.governance`, `DailyReport.transitions`; markdown and Telegram), `src/trading_system/ops/service.py`, `src/trading_system/__main__.py` (`governance library`)
- Test: `tests/unit/governance/test_library.py`, `tests/integration/test_daily_report.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class LibraryRow` with these fields:
    - `key: str; version: str; status: str; spec_hash: str; since: datetime | None` (the current row's `recorded_at`), `last_rule: str | None; suspensions: int`;
    - `family: str; family_selecting_trials: int; latest_trial: dict[str, Any] | None` (`engine`, `trades`, `expectancy_r`, `lower_bound_r` or None, `data_from`, `data_to`);
    - `parity: dict[str, Any] | None` (`passed` recomputed, `match_share`, `expectancy_diff_r`, `at`);
    - `gate_verdict: str | None` (`gate_v2.verdict` of the newest schema-2 report for `spec_hash`), `reference_trades: int | None`;
    - `by_market_state: dict[str, dict[str, Any]]` (newest screener trial for the key: `metrics.standalone.by_regime`), `dry_run_trades: int`, `dry_run_mean_r: float | None`.
  - `library_view(ledger: Ledger, keys: Sequence[str], validation_dir: Path) -> list[LibraryRow]` is read-only. An unreadable item becomes `None`, with a note, and never an exception.
  - `governance_header(state: RuleState, frozen: Sequence[str], kill_switch_on: bool) -> dict[str, Any]`.
  - Report: `daily_report(..., library: Sequence[LibraryRow], governance: Mapping[str, Any])`. The `pauses` parameter is removed. Transitions recorded that day are read from the ledger. The markdown gains "Governance" (signed or frozen with reasons, kill switch), "Strategy changes today" (one line per transition: time, key, from → to, rule, reason) and "Strategy library" (one table row per strategy, then per-state results for strategies with screener trials). The Telegram summary gains `"Governance: frozen (n reasons)"` or `"signed"` and any transition of the day.
- CLI: `governance library` prints a JSON list of rows.

- [ ] **Step 1: Write failing tests**:
  - `test_library_row_from_ledger` (trials, parity, reference, transitions, outcomes → every field).
  - `test_library_tolerates_unreadable_report`.
  - `test_library_counts_family_trials_by_family_key`.
  - `test_report_has_governance_and_library_sections`.
  - `test_report_lists_todays_transitions`.
  - `test_telegram_mentions_frozen_and_suspension`.
  - `test_governance_library_cli`.
  - The integration `test_daily_report.py` is updated so the report job wires the library.
- [ ] **Step 2: Run** `uv run pytest tests/unit/governance/test_library.py tests/integration/test_daily_report.py -q` and expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command and expect PASS.
- [ ] **Step 5: Commit** `git add src tests && git commit -m "feat(ops): strategy library and governance state in the daily report"`

### Task 13: Documents, decisions and Phase 11 acceptance

**Files:**
- Modify:
  - `docs/ARCHITECTURE.md` (governance package, data handover from the research image, the job);
  - `docs/STRATEGY_ENGINE_SPECIFICATION.md` (state machine, legacy statuses, transition records);
  - `docs/BACKTESTING_AND_VALIDATION.md` (promotion CONFIRMED → PAPER, reference, D-44 still deferred);
  - `docs/RISK_MANAGEMENT_SPECIFICATION.md` (the kill switch is the emergency stop; no limit changed);
  - `docs/OPERATIONS_RUNBOOK.md` (new §11 "Governance (Phase 11)"; §3 and §7 command changes; §8 drift text replaced);
  - `docs/OPEN_TECHNICAL_DECISIONS.md` (D-39 marked "replaced by Phase 11 governance (spec 6.5, owner-approved design)"; D-44, D-45 and D-69 updated; D-72 onward added);
  - `docs/CHANGELOG.md`, `docs/PROJECT_STATUS.md`, `CLAUDE.md` (no wording change unless the owner asks; check the status rule already says "under the owner-signed rule set or by explicit owner command").
- Test: `tests/security/test_runbook_commands.py`

Decisions to record (each a *recommendation (plan's call)* unless stated):
- **D-72 State vocabulary.** SCREENED, CONFIRMED and PAPER are added. BACKTESTED and VALIDATED stay readable as legacy: BACKTESTED is treated as DRAFT (it may go to SCREENED or RETIRED), and VALIDATED as PAPER (eligible; it may be suspended or retired). No transition enters a legacy status. `mark-backtested` and `clear-pause` are removed. LIVE does not exist (Phase 13).
- **D-73 Governance identity.** It is the registry spec hash (`spec_hash(key, version, config_hash, code_hash)`, the one `validate` and `research parity --strategy` use). Phase 11 governs registry strategies only. A grammar spec cannot reach PAPER until the owner adds it to the trading registry. D-69 stays open for grammar specs.
- **D-74 Screen and confirm rules.** SCREENED needs a selecting trial for the exact spec hash (screener standalone or the Freqtrade `validate` base run) with ≥ 30 trades and point expectancy > 0. CONFIRMED needs the gate.yaml parity rule, recomputed from the newest parity record. Both values are provisional and not in the spec.
- **D-75 Promotion.** The rule is `check_promotion` (the gate, recomputed) plus a recorded one-slot reference, and every signature (rules, gate) with the kill switch off. While the system comparison (D-44) is unbuilt, at most one strategy can be PAPER (fail closed). **Owner awareness:** D-44 stays deferred, now explicitly beyond Phase 11.
- **D-76 Suspension reference.** The reference is the screener one-slot view on allowlisted pairs over the in-sample range at base research costs, produced in the research image and stored as raw trades in `governance_evidence`. The 5th percentile is the bootstrap of the mean of n reference trades (n = the dry-run trade count; 10,000 samples seeded by (seed, n)). Dry-run expectancy is the mean R of this spec's trades closed since its latest entry into PAPER. The check runs hourly once there are ≥ 20 trades. A missing or corrupt reference suspends. **Assumption:** risk-engine refusals in dry-run (cooldown) make dry-run a subset of the screener's one-slot trades (D-60, D-68).
- **D-77 Data and parity failure.** A parity check recorded after entry into PAPER that fails is a parity failure; one refused before measuring is a data failure. The research job re-runs parity once a quarter, when the rolling holdout moves new data in-sample.
- **D-78 Forward test.** It uses the screener standalone view on the point-in-time universe at gate stress costs, on signal candles at or after the suspension, recorded as `governance_evidence` (not a trial, not a holdout access). It is evaluated weekly. **Known limitation:** repeated weekly looks are optional stopping; the 90-day retirement bounds them to about 13.
- **D-79 Retirement.** It happens after two suspensions of the same spec hash (any cause, owner-forced included) or 90 days in SUSPENDED. A retired hash never advances again, even if the same code returns.
- **D-80 Signature.** `approved_sha256` in `governance.yaml` must equal the rules hash, and a `governance.signed` ledger event (holding the full rules) must exist. Any edit voids it. While unsigned, suspension and retirement run with the current file and the last signed snapshot, acting if either fires. Every forward transition needs both signatures and the kill switch off.
- **D-81 Rulebook.** It is generated from both YAML files and code-held wording and rationale. Its evidence is the gate calibration result (re-verified) and the replay (run in process). The output is byte-deterministic, and signing regenerates it and compares bytes. The committed rulebook shows calibration "missing" (verified fact today).
- **D-82 Replay.** It is synthetic, over 2 years at 3 trades a week, with +2 R and −1 R outcomes, a reference edge of +0.2 R and a decay to −0.25 R after 60 trades. The targets are ≥ 80 of 100 decays suspended within 100 trades and ≤ 10 of 100 stable runs suspended, plus four deterministic retirement timelines. Provisional; the measured result goes here after acceptance.
- **D-83 Kill switch.** It is the existing emergency stop (`risk emergency-stop` = `governance kill-switch`), which also freezes promotion. Forced demotion is `governance demote`. An owner-forced suspension is never auto-reinstated until `governance release`.
- **D-84 Config mounts.** `./config/intelligence` is mounted read-only into `ops`, so the job sees edits and signatures without a rebuild. `governance rulebook` and `governance sign` (and `evidence calibrate`) run as one-off `docker compose run --rm` with `./config/intelligence` and `./docs` mounted read-write. This answers D-45 for `gate.yaml` and `governance.yaml`.
- **D-85 Open question, owner decision needed.** Spec 6.5 (owner-approved) lets suspension and retirement change a status while the rule set is unsigned. The CLAUDE.md rule reads "status changes only under the owner-signed rule set or by explicit owner command". The plan follows the spec (risk-reducing only). This is moot until a strategy can be PAPER, which needs a signed gate and signed rules.

- [ ] **Step 1: Write failing test** `test_phase11_governance_commands_documented`. The runbook contains:
  - `docker compose exec ops python -m trading_system governance status`
  - `... governance library`
  - `... governance replay --out /freqtrade/reports/governance`
  - `docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" ops governance rulebook --out /freqtrade/docs/GOVERNANCE_RULEBOOK.md --calibration /freqtrade/reports/evidence/<file>.json`
  - the same `run` form for `governance sign --rulebook /freqtrade/docs/GOVERNANCE_RULEBOOK.md`
  - `... governance kill-switch on --reason`
  - `... governance demote`
  - `docker compose exec research python -m trading_system research governance reference --strategy`
  
  It must also contain no `clear-pause` or `mark-backtested`, and no `governance` command run in `research` or `freqtrade`.
- [ ] **Step 2: Run** `uv run pytest tests/security/test_runbook_commands.py -v` and expect FAIL.
- [ ] **Step 3: Update** the documents, with every statement labelled. Runbook §11 gives "Success looks like" for each command and the owner's signing path in order:
  1. `evidence calibrate` passes (today it fails: D-42);
  2. `governance replay` passes;
  3. `governance rulebook --calibration …`;
  4. read the rulebook;
  5. `governance sign`;
  6. `evidence sign` if not done.
  
  It also says plainly that today the gate cannot be signed, so nothing is promoted.
- [ ] **Step 4: Run** `uv sync --locked --extra research && uv run pytest -q && uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run python -m trading_system governance rulebook --check` and expect PASS.
- [ ] **Step 5: Commit** `git add docs CLAUDE.md tests/security/test_runbook_commands.py && git commit -m "docs: Phase 11 governance, runbook, decisions D-72 to D-85"`

## Phase 11 acceptance (owner runs on the PC after merge)

1. `docker compose build && docker compose up -d`: `migrate` applies 0008, and `ops` and `research` are running. `docker compose exec ops python -m trading_system strategy status` shows the three strategies with no BACKTESTED or VALIDATED row; any other status is reported to the owner before continuing.
2. `governance status`: `signed: false`, and `frozen` lists "not signed", "no governance.signed ledger event" and the gate reason (D-42). `governance library` lists the three strategies.
3. `governance replay --out /freqtrade/reports/governance` reports detections and false suspensions. The numbers go into D-82 and `PROJECT_STATUS.md`. If a target is missed, report it; do not change targets or rules.
4. `evidence calibrate`, then the one-off `governance rulebook --calibration <that file>`: the rulebook shows the calibration as failing (D-42). The one-off `governance sign` is refused, naming the gate calibration, and `governance.yaml` is unchanged.
5. After a day of `ops`: `strategy_transitions` holds no row (nothing is PAPER, promotion is frozen), and the `ops` log shows the `governance` job with its freeze reasons.
6. `governance kill-switch on --reason "acceptance"`: `risk status` shows `emergency_stop: true`, and the next daily report shows the kill switch. Then `governance kill-switch off --reason "acceptance"`.
7. `docker compose exec research python -m trading_system research governance reference --strategy trend-pullback` records a reference (or refuses with fewer than 20 trades; report the number), and `governance library` shows `reference_trades`.
8. The next morning's daily report has the "Governance", "Strategy changes today" and "Strategy library" sections.

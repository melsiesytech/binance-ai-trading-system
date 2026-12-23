# Pre-signing Rule Changes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change the evidence gate, model adoption and ranking so that their own calibration tests pass and the owner can sign the rules.

**Architecture:** Statistics go in `evidence/stats.py` as pure functions. The gate, the adoption test and `validate` call them. Every threshold lives in `config/intelligence/*.yaml`, inside the signed hashes. Code versions are bumped, so nothing made under the old rules can count.

**Tech Stack:** Python 3.12+, numpy, pandas, pydantic, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-22-pre-signing-rules-design.md` (copied in by Task 1 from `/mnt/project-files/strategy/`).

## Global Constraints

- Branch `feat/pre-signing-rules` from `main` (b99bf17 or later). No change to `config/risk/*`, `config/freqtrade/*`, `src/trading_system/risk/` or `dry_run`.
- `approved_sha256` and `calibration_sha256` stay `null` in both YAML files. Nobody but the owner signs.
- `GATE_CODE_VERSION` "10.0" -> "13.0" (Task 4). `GOVERNANCE_CODE_VERSION` "12.1" -> "13.0" (Task 2). Report `SCHEMA` 2 -> 3 (Task 4).
- Calibration targets are never changed and values are never tuned to meet them. On a miss: stop and report.
- Every rule leaf needs a catalogue entry in `governance/rulebook.py` (`test_rulebook_every_leaf_has_text`). A task that changes a YAML key changes its entry too. `docs/GOVERNANCE_RULEBOOK.md` is regenerated once, in Task 6.
- Fail closed: missing or non-finite input fails the check.
- Each task ends with `uv run ruff check . && uv run ruff format --check . && uv run mypy` clean, plus its own tests.

## Review Focus

1. A strategy that trades only one pair: removing its best pair leaves no trades. Expect FAIL on `best_pair_out`, not a crash or INSUFFICIENT (Task 4).
2. Two pairs in the same strong trend with equal scores: expect the cheaper one to trade, not NO_TRADE (Task 1).
3. A candidate with an invalid stop at or above entry: expect no trade, although cost no longer lowers the score (Task 1).
4. `span_days` edited in `gate.yaml` alone: the research tools would read holdout data. Expect the file to be refused (Task 3).
5. A report made before this change: expect a clear "run validate again" refusal, not a missing-key error (Task 4).

---

### Task 1: Ranking without the second cost deduction (D-90)

**Files:**
- Create: `docs/superpowers/specs/2026-12-22-pre-signing-rules-design.md`, `docs/superpowers/plans/2026-12-22-pre-signing-rules-plan.md` (copies of the two project files)
- Modify: `src/trading_system/intelligence/selection.py` (module doc, `_score`, `rank`, `top`)
- Test: `tests/unit/intelligence/test_selection.py`

**Interfaces:**
- Produces: `Ranked.components` keeps `expected_edge`, `regime_confidence`, `liquidity_factor`, `cost_penalty` (the amount actually subtracted) and gains `cost_r` (round-trip cost in R). `rank` and `top` keep their signatures.

- [ ] **Step 1: Write failing tests.** Use the file's `vcand` helper and a `CELLS_BASIS` evidence with one TREND_UP/HIGH cell of `lower_bound_r` 0.08; the candidate has confidence 0.8, full liquidity and a 2% stop.
  - `test_promoted_score_does_not_subtract_cost`: `score == approx(0.08 * 0.8)`, `components["cost_penalty"] == 0.0`, `components["cost_r"] == approx(0.15)`, and `top([r], research=False) is r`.
  - `test_research_score_still_subtracts_cost`: with basis `"in-sample"`, `components["cost_penalty"] == components["cost_r"]` and the score is unchanged from today.
  - `test_invalid_stop_never_trades`: `replace(cand, stop=cand.entry_price)` gives `top(rank([c], ev, False), False) is None`.
  - `test_equal_scores_take_lower_cost`: two pairs with equal scores and stops of 2% and 3%: `top` returns the 3% one, in both input orders.
  - `test_equal_scores_and_cost_is_no_trade`: equal stops too: `top(...) is None` outside research.
- [ ] **Step 2:** `uv run pytest tests/unit/intelligence/test_selection.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** For `ev.basis == CELLS_BASIS`: penalty 0.0 when cost is finite, else the infinite cost (score `-inf`). `rank` sorts by `(-score, cost_r, pair, strategy_key)`. In `top`, a tie outside research means both `score` and `cost_r` are close (same tolerances as now).
- [ ] **Step 4:** Run the file again. Expected: PASS. Update an existing test only where it pins the old promoted score or component set; list each such change in the commit body.
- [ ] **Step 5:** `uv run pytest tests/unit/integrations tests/integration -q -k "pipeline or select or rank"`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(selection): do not subtract cost twice for promoted strategies (D-90)`

### Task 2: Pooled check for model adoption (D-92)

**Files:**
- Modify: `src/trading_system/evidence/stats.py`, `src/trading_system/governance/adoption.py`, `src/trading_system/governance/rules.py`, `src/trading_system/governance/rulebook.py`, `config/intelligence/governance.yaml`
- Test: `tests/unit/evidence/test_stats.py`, `tests/unit/governance/test_adoption.py`, `tests/unit/governance/test_rules.py`, `tests/unit/governance/test_rulebook.py`

**Interfaces:**
- Produces: `expectancy_difference_lower_bound(kept: Sequence[TradeR], baseline: Sequence[TradeR], confidence: float, *, n_boot: int = 10_000, seed: int | Sequence[int] = 0) -> float` in `stats.py`. One-sided lower bound of `mean(kept) - mean(baseline)`. Weeks of both sides are resampled together. Raises `Insufficient` when either side spans fewer than 2 weeks or more than 5% of resamples leave a side empty.
- Produces: `ModelRule.pooled_confidence: Decimal = Field(ge=Decimal("0.5"), lt=1)`, required; `models.pooled_confidence: "0.99"` in the YAML.
- Produces: `AdoptionResult.pooled: dict[str, float | None]`, the bound per judged rung.

- [ ] **Step 1: Write failing tests.**
  - stats: identical sides give exactly 0.0; kept = only the winners of a mixed baseline gives a bound above 0; the result is the same on a second call; one-week input raises `Insufficient`.
  - adoption: `test_ladder_needs_pooled_gain`: monkeypatch `ad.expectancy_difference_lower_bound` to return `0.0`; `_ladder("ab", "abc")` then stays `"rules"`, although `_raised(result, "linear") == 4`, and the reason names the pooled bound. A second case raises `Insufficient`: also `"rules"`, and `result.pooled["linear"] is None`.
  - rules: `pooled_confidence == Decimal("0.99")`; 0.49 and 1 are refused; `GOVERNANCE_CODE_VERSION == "13.0"`.
- [ ] **Step 2:** Run the four test files. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** A rung is adopted when `count >= min_folds_improved` and the pooled bound over all folds' trades is above 0. Seed `[rule.seed, rule.folds + 1]`, so it never reuses a fold's stream. Use `rule.bootstrap_samples`. Add the catalogue entry `models.pooled_confidence`: "over all folds together, the kept trades beat the comparison trades at one-sided confidence {value}".
- [ ] **Step 4: Measure.** Run `calibrate_adoption` with the shipped rules at calibration seeds 0, 1000 and 2000. Each needs at most 5 null and at least 80 power adoptions. (Prototype: null 1, 1, 4; power 93, 94, 87; exact numbers may differ by a few.) On a miss: stop and report.
- [ ] **Step 5:** Replace `MEASURED` in `test_adoption.py` with the seed-0 result (`passed` True, `failed` []). Rename `test_shipped_rules_adoption_evidence_fails` to `..._passes` and assert a passing item. Update tests that expect signing to be blocked by adoption evidence.
- [ ] **Step 6:** `uv run pytest tests/unit/governance tests/unit/evidence tests/integration/test_governance_job.py tests/unit/research/test_ml_ladder.py -q`. Expected: PASS.
- [ ] **Step 7: Commit** `feat(governance): model adoption also needs a pooled gain at 99% (D-92)`

### Task 3: 12-month holdout everywhere (D-42)

`screener/trials.py` and `governance/models.py` call `current_window(anchor, now)` with the default `SPAN`, while `validate` reads `gate.yaml`. Changing only the YAML would let research and model training read six months of holdout data.

**Files:**
- Modify: `src/trading_system/evidence/holdout.py`, `src/trading_system/evidence/gate.py` (`HoldoutGate`), `src/trading_system/integrations/freqtrade/validation.py` (only if its call needs it), `config/intelligence/gate.yaml`
- Test: `tests/integration/test_holdout_guard.py`, `tests/unit/evidence/test_gate.py`, `tests/unit/research/test_screener_trials.py`, plus tests that pin 182 days

**Interfaces:**
- Produces: `holdout.SPAN = timedelta(days=364)` (four rolls of 91 days); `ROLL` stays 91 days; `holdout.span_days: 364` in the YAML.
- Produces: `HoldoutGate` refuses `span_days != SPAN.days` or `roll_days != ROLL.days` on validation. If importing `holdout` from `gate` makes an import cycle, move the two constants to `gate.py` and import them in `holdout.py`.
- Produces: `refusal_reason(ledger, spec, window, max_per_window)` keeps its signature and gains one reason.

- [ ] **Step 1: Write failing tests.**
  - `test_span_edit_in_gate_yaml_is_refused`: `GateConfig.model_validate` with `span_days` 182 raises, and the message contains "holdout.SPAN".
  - `test_research_and_validate_share_the_holdout_start`: with one anchor, `in_sample_end(ledger, now)`, `governance.models._in_sample_end(ledger, now)` and `current_window(anchor, now, timedelta(days=cfg.holdout.span_days), timedelta(days=cfg.holdout.roll_days)).start` are equal.
  - `test_spec_that_already_used_the_window_is_refused`: a selecting `ResearchTrial` of this spec with `data_to` one day after `window.start` gives a reason containing "already used data inside the holdout window"; with `data_to == window.start` the reason is `""`.
  - `test_old_trial_is_fine_after_the_window_rolls`: the same trial, with `now` 91 days later, gives `""`.
- [ ] **Step 2:** Run the three files. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** The new reason looks at selecting trials with this `spec_hash` and compares `data_to > window.start`. It is checked after the once-per-spec rule and before the per-window budget.
- [ ] **Step 4:** Update tests that pin 182 days. Contract tests that shorten the span with `model_copy(update=...)` skip validation and stay as they are.
- [ ] **Step 5:** `uv run pytest tests/unit/evidence tests/unit/research tests/unit/strategies tests/unit/integrations tests/integration -q`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(evidence): 12-month holdout, one length for every tool (D-42)`

### Task 4: New gate checks (D-42)

**Files:**
- Modify: `src/trading_system/evidence/stats.py`, `src/trading_system/evidence/gate.py`, `src/trading_system/evidence/inputs.py`, `src/trading_system/evidence/calibration.py` (`_inputs` only, to fill the new field), `src/trading_system/integrations/freqtrade/validation.py`, `src/trading_system/governance/rulebook.py`, `config/intelligence/gate.yaml`
- Test: `tests/unit/evidence/test_stats.py`, `test_gate.py`, `test_inputs.py`, `test_calibration.py`; `tests/unit/strategies/test_promotion.py`; `tests/unit/integrations/test_validation.py`; fixtures with `"schema": 2`

**Interfaces:**
- Produces: `typical_year_drawdown(closes: Sequence[datetime], equity: Sequence[float], start_equity: float, start: datetime, end: datetime) -> float` in `stats.py`. `equity[i]` is the equity after the trade closed at `closes[i]`.

```python
# windows [a, a + 365 d) for a = start, start + 30 d, ... while a + 365 d <= end;
# none fits: the single window [start, end)
# per window: opening equity = equity after the last close before a (start_equity if none);
#   drawdown = max(1 - e / running peak), the peak starting at the opening equity; 0.0 without trades
# result = numpy median of the window drawdowns
```

- Produces: `OneSlotResult(trades, max_drawdown, typical_year_drawdown)`; the new field is required and must be a finite share.
- Produces: report `one_slot` = `{"max_drawdown", "typical_year_drawdown", "trades"}`, `SCHEMA = 3`.
- Gate checks: `one_slot_drawdown` measures `typical_year_drawdown`. `pair_share` becomes `best_pair_out`. `holdout_lower_bound` is removed (also from `validation.HOLDOUT_CHECKS`). `one_slot_vs_baseline` keeps using `max_drawdown`.
- YAML: remove `holdout.lower_bound_confidence`, `holdout.min_lower_bound_r`, `robustness.max_pair_share`. Add `robustness.best_pair_out_confidence: "0.80"` and `robustness.min_best_pair_out_bound_r: "0"`. Set `sample.min_in_sample_trades: 600`. The rulebook catalogue follows.

- [ ] **Step 1: Write failing tests.**
  - stats: 24 months of flat equity with one 10% dip in month 3 that recovers in month 4 gives 0.0 (few windows contain it); a 10% dip that recovers, once every quarter, gives `approx(0.10)`; a 6-month history equals its plain maximum drawdown; no trades gives 0.0; a window that opens during a drawdown uses the opening equity as its peak.
  - gate: `test_typical_year_drawdown_limit`: 0.041 fails only `one_slot_drawdown`, 0.039 passes, also with `max_drawdown=0.09`.
  - gate: `test_best_pair_out`: a sample whose profit comes from one pair fails only `best_pair_out`; the default fixture passes.
  - gate: `test_single_pair_strategy_fails_best_pair_out`: verdict FAIL, measured `None`.
  - gate: `test_holdout_needs_only_a_positive_mean`: a holdout with a mean slightly above 0 passes; a mean of 0 fails `holdout_expectancy`.
  - inputs: a schema 2 report raises the existing `LEGACY_REPORT` error; schema 3 without `typical_year_drawdown` is refused as malformed.
  - `GATE_CODE_VERSION == "13.0"`; `ALL_CHECKS` holds the new names.
- [ ] **Step 2:** Run the listed files. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** The best pair is the one with the highest net stressed R; ties go to the first name. The bound uses the remaining stressed trades and the gate's bootstrap. Fewer than two weeks left: measured `None`, check fails, and the sample is not marked short. `validate` computes the new field from the stressed trades, `start_equity`, `start` and `split`. `_inputs` in the calibration uses its compounded equity.
- [ ] **Step 4:** Update fixtures to schema 3 and at least 600 in-sample trades where they expect PASS. Set `LEGACY_REPORT = "report predates the current gate (schema 3): run validate again"`.
- [ ] **Step 5:** `uv run pytest tests/unit tests/integration -q`. Expected: PASS, except calibration tests that Task 5 changes; name them in the commit body.
- [ ] **Step 6: Commit** `feat(gate): typical-year drawdown, best-pair-out, mean-only holdout, 600 trades (D-42)`

### Task 5: Calibration at 600 trades, and the measurement (D-42)

**Files:**
- Modify: `src/trading_system/evidence/calibration.py`, `src/trading_system/evidence/gate.py` (`CalibrationTargets`), `src/trading_system/governance/rulebook.py`, `config/intelligence/gate.yaml`
- Test: `tests/unit/evidence/test_calibration.py`, `tests/unit/evidence/test_gate.py`

**Interfaces:**
- Produces: `CalibrationTargets.trades_per_year: int = Field(ge=1)`; YAML `calibration.trades_per_year: 133`, `calibration.power_trades: 600`.
- `synthetic_inputs`, `best_of_null_inputs` and `clustered_null_inputs` take `trades_per_year: int` and `holdout_days: int` instead of `years` and the `HOLDOUT_DAYS` constant. Period = `n_trades / trades_per_year` years. Holdout trades = `round(trades_per_year * holdout_days / 365.25)`. `calibrate` passes `cfg.holdout.span_days`.

- [ ] **Step 1: Write failing tests.** At 600 trades, 133 a year and 364 days: 600 in-sample and 133 holdout trades; the first possible close is `600 / 133` years before `REFERENCE_END`; every holdout close is within 364 days after it. All three scenarios have the same counts. `cfg.calibration.power_trades == 600`.
- [ ] **Step 2:** `uv run pytest tests/unit/evidence/test_calibration.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, then run the file again. Expected: PASS.
- [ ] **Step 4: Measure.** Run `calibrate` with the shipped `gate.yaml`, `max_drawdown` 0.05, `risk_per_trade` 0.0025 and 100 runs, for seeds 0, 1000 and 2000, as three parallel processes. Do not write `calibration_sha256`. Each seed needs every null at most 5 and power at least 80. (Prototype: power 82 to 90 per 100, nulls up to about 2.) On a miss: stop and report the counts.
- [ ] **Step 5:** Save the three results to `/mnt/project-files/strategy/pre-signing-decisions/calibration-results.md`.
- [ ] **Step 6: Commit** `feat(evidence): calibrate the gate at 600 trades and a 12-month holdout (D-42)`

### Task 6: Documents, rulebook and the full check

**Files:**
- Modify: `docs/OPEN_TECHNICAL_DECISIONS.md` (D-30, D-40, D-41, D-42, D-76 if it names the version, D-89, D-90, D-92, D-96), `docs/superpowers/specs/2026-12-12-autonomous-research-design.md` (dated notes in 6.4 and 6.6), `docs/BACKTESTING_AND_VALIDATION.md`, `docs/AI_INTELLIGENCE_SPECIFICATION.md`, `docs/OPERATIONS_RUNBOOK.md`, `docs/CHANGELOG.md`, `docs/PROJECT_STATUS.md`, `docs/GOVERNANCE_RULEBOOK.md` (generated), comments in both YAML files
- Test: `tests/security/test_runbook_commands.py`

- [ ] **Step 1:** Record the four owner decisions with date 2026-12-22, the measured numbers from Tasks 2 and 5, and the *(my call)* items from the spec as recommendations. State the holdout budget effect and the refusal for already-used data.
- [ ] **Step 2:** `grep -rn "80% lower bound\|six months\|6 months\|182\|30% of net\|400 trades\|cost_penalty" docs --include=*.md`. Correct each current statement; leave dated history and old plans alone.
- [ ] **Step 3:** The runbook gives the owner's signing order: run `evidence calibrate`, regenerate the rulebook with its result, read it, then `evidence sign` and `governance sign`. Use the exact command forms already in the runbook.
- [ ] **Step 4:** Regenerate the rulebook with the CLI. The gate-calibration item still shows "missing" (the owner's run fills it); the adoption item and the replay item show passing.
- [ ] **Step 5: Full check**, in parallel where independent: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest -q`, both coverage gates from `.github/workflows`, and `uv run python -m trading_system governance rulebook --check`. Expected: all pass.
- [ ] **Step 6:** `git diff main -- config/risk config/freqtrade src/trading_system/risk` prints nothing, and both YAML files still have `approved_sha256: null`.
- [ ] **Step 7: Commit** `docs: record D-42, D-89, D-90 and D-92 and regenerate the rulebook`

## After the merge (owner, on the PC)
Pull and rebuild, run the calibration, read the rulebook, then sign. Existing validation reports must be made again.

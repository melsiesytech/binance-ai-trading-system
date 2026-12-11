# Phase 6 — Intelligence Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove and govern the intelligence that Phase 5 built in its first version. The four owner-roadmap areas are covered as follows:
- **Regime detection:** an evaluation report and a walk-forward harness for comparing models.
- **Opportunity ranking:** a calibration report, plus block-only fundamentals.
- **Strategy selection:** an owner-gated promotion workflow, after which the dry-run uses the promoted strategy's own holdout evidence.
- **Portfolio intelligence:** pair correlation fed to the risk engine, plus a capital-use report.

Nothing in this phase can create a trade on its own, raise a limit, or promote a strategy without the owner.

**Architecture:** The new pure modules are:
- `intelligence/fundamentals/` (sources, rules, assessment);
- `intelligence/evaluation/` (regime evaluation, ranking calibration, walk-forward harness);
- `portfolio/correlation.py` and `portfolio/capital.py`;
- `strategies/promotion.py`.

None of them imports Freqtrade. `integrations/freqtrade/pipeline.py` wires fundamentals and correlation into the market snapshot and the gate. The owner commands live under `python -m trading_system strategy|fundamentals|evaluate`. Fundamental assessments get one new append-only ledger table (migration 0003).

**Tech Stack:** As in Phase 5. There are no new runtime dependencies: the announcements fetcher uses `urllib`, and statistics use numpy/pandas. scikit-learn is **not** added in this phase.

**Spec:**
- Owner roadmap (2026-12-11): Phase 6 = regime detection, opportunity ranking, strategy selection, portfolio intelligence.
- `docs/AI_INTELLIGENCE_SPECIFICATION.md`: regime evaluation; fundamentals rules 1–4; model governance.
- `docs/BACKTESTING_AND_VALIDATION.md`: promotion gate.
- `docs/PORTFOLIO_MANAGEMENT_SPECIFICATION.md`: correlation.
- `docs/RISK_MANAGEMENT_SPECIFICATION.md`: FUNDAMENTAL_BLOCK and CORRELATED_EXPOSURE.
- Open decisions D-12, D-18, D-25, D-31 and D-32.

## Global Constraints

- No live trading, no API keys, Spot only, long-only. `dry_run` stays true. No existing risk limit changes. The correlation limit stays the 0.8 constant (D-25).
- **Fundamentals only block.**
  - A flag is `CLEAR`, `BLOCK` or `UNKNOWN`. It can only reach the existing `FUNDAMENTAL_BLOCK` check, never ranking or sizing.
  - Every observation carries `known_at`. An assessment at time t uses only observations with `known_at ≤ t`.
  - **Dry-run:** a category whose source is older than its `max_age` is `UNKNOWN`. `UNKNOWN` blocks unless that category's policy says otherwise; the default is block.
  - **Backtests:** staleness is not applied, since history is point-in-time. A category with no coverage for the period is listed in the validation report as "not covered".
- **Fundamentals sources (owner decision 2026-12-11: free sources plus curated files):**
  - `config/fundamentals/macro.yaml` holds CPI, FOMC and NFP release times. Each has its official source URL, and `known_at` is the date the schedule was published.
  - `config/fundamentals/unlocks.yaml` holds token unlocks, curated by hand.
  - `config/fundamentals/exchange-events.yaml` holds manual delisting and monitoring-tag notices.
  - A keyless public announcements cache comes from `fundamentals refresh`. **Assumption:** Binance's announcements list is publicly readable. The official delist-schedule endpoint needs an API key, so it is **not** used.
- **Provisional thresholds (Claude Code calls; owner may change; block-only, so they cannot add risk):**
  - macro window 2 h before to 2 h after the release;
  - unlock ≥ 1% of circulating supply within 7 days;
  - delisting or monitoring-tag notice blocks from `known_at` onward;
  - `max_age` 7 days for curated files and 24 h for the announcements cache.
- **Promotion:**
  - `strategy promote` refuses unless all of the following hold:
    - `config/intelligence/promotion.yaml` has `owner_approved: true` (D-31). It ships as `false`.
    - The report's strategy, version, config hash and code hash equal the current ledger row.
    - The report's holdout label is "holdout (first use)".
    - The gate passes on the **holdout** metrics, not only in-sample.
    - The status is `BACKTESTED`.
    - A non-empty owner reason is given.
  - Promotion records the `VALIDATED` row and a `strategy.promoted` event. That event holds the report's sha256, the reason and the holdout evidence entries.
  - Nothing promotes automatically. Suspend and retire are owner commands too.
- **Dry-run evidence:** in dry-run, ranking reads each VALIDATED strategy's evidence from its `strategy.promoted` event, never from a file. Research keeps `evidence_file`.
- **Correlation:** Pearson correlation of 1h log returns over the last 720 closed candles, between the proposal pair and each open-trade pair. With fewer than 240 common candles, or a missing frame, the value is 1.0 (the worst case, so it fails closed). Every value is recorded in the decision's check detail.
- Reports (regime evaluation, ranking calibration, capital use) only write files. They never change config, status or limits. Each one carries the Phase 5 disclaimer.
- ML: only the harness and the rule baseline are built. No ML model or ML dependency is added (the roadmap says ML only if it beats the rules walk-forward).
- No commit or push without owner approval.

## Review Focus

1. A fundamental observation published after the decision time must not block a backtest entry (look-ahead). Test: an observation with a `known_at` one hour after the candle leaves the flag `CLEAR`.
2. A malformed or missing fundamentals file in dry-run means every category it feeds is `UNKNOWN`, which blocks. It must never mean `CLEAR`. In research, the run must refuse to start.
3. A strategy edited after its validation report (new config hash) must not be promotable from that report. A strategy edited after promotion falls back to DRAFT (the existing `sync_strategies` behaviour) and loses its evidence.
4. Correlation with a short or misaligned history must fail closed (1.0), not 0.0.
5. The announcements parser, given unexpected JSON, must raise. It must never write an empty "all clear" cache.

---

### Task 1: Fundamental assessment record and ledger table

**Files:** `domain/intelligence.py` (`FundamentalAssessment`), `persistence/models.py`, `persistence/migrations/versions/0003_fundamentals.py`, tests in `tests/unit/domain/`, `tests/integration/test_ledger_fundamentals.py` (SQLite and PostgreSQL).

**Interfaces:**
- Produces: `FundamentalAssessment(Record)` with these fields:
  - `pair: Pair`
  - `as_of: UtcDatetime`
  - `flags: dict[Category, FundamentalFlag]`
  - `reasons: dict[Category, str]`
  - `sources: list[SourceRef]`, where `SourceRef(category, name, fetched_at, sha256)`
  - `valid_until: UtcDatetime`
  - `version: SemVer`
  - `Category = Literal["exchange_events", "token_unlocks", "macro"]`
- The table is append-only (update and delete triggers, as in 0002). `Ledger.record` and `Ledger.latest` work unchanged.

- [ ] Write the failing round-trip, append-only and `valid_until > as_of` tests. Run them and see them fail.
- [ ] Implement the record, the table and the migration. Run the tests on SQLite and PostgreSQL; they pass.

### Task 2: Fundamentals sources and rules

**Files:**
- Code: `intelligence/fundamentals/{__init__,sources,rules}.py`
- Config: `config/fundamentals/{policy,macro,unlocks,exchange-events}.yaml`
- Tests: `tests/unit/intelligence/test_fundamentals.py`

**Interfaces:**
- `Observation(category, pair: str | None, known_at, starts_at, ends_at | None, detail, source)`. A pair of `None` means global.
- `SourceFile(name, category, reviewed_at, observations)`.
- `load_sources(dir) -> list[SourceFile]`. It raises `FundamentalsError` on any invalid file. It never returns partial data.
- `Policy(max_age: dict[Category, timedelta], unknown_blocks: dict[Category, bool], macro_window: timedelta, unlock_min_pct: Decimal, unlock_horizon: timedelta)`.
- `assess(pair, at, sources, policy, *, research: bool) -> FundamentalAssessment`. It is pure.

Tests, with exact cases:
- A CPI at 12:30 blocks every pair from 10:30 to 14:30 inclusive. At 14:31 the flag is CLEAR.
- An unlock of 1.2% in 5 days blocks that pair only. An unlock of 0.8% gives CLEAR.
- A delisting notice with `known_at` T blocks from T onward. At T − 1 s it gives CLEAR (Review Focus 1).
- A file reviewed 8 days ago in dry-run gives UNKNOWN for its category. In research the same file gives no UNKNOWN.
- An invalid YAML file raises (Review Focus 2).
- Hypothesis property: adding an observation with `known_at > at` never changes `assess(...)` at `at`.

- [ ] Write the tests, run them and see them fail. Implement. Run them; they pass.

### Task 3: Macro calendar data

**Files:** `config/fundamentals/macro.yaml`, `tests/unit/intelligence/test_macro_calendar.py`.

- Fill in US CPI, FOMC statement and NFP release times for 2024-01 to 2027-12 from the official BLS and Federal Reserve schedules. Each year gets a `source:` URL and the schedule's publication date as `known_at`.
- Times are stored in UTC. The DST conversion is checked by a test against a few hand-checked dates.
- If a year's official schedule cannot be confirmed, leave the year out. A gap in coverage shows in reports as "not covered"; it is never invented.

- [ ] Test the file's shape: sorted, no duplicates, every entry has a source, and spot-checked dates. Then add the data.

### Task 4: Announcements cache (`fundamentals refresh`)

**Files:** `intelligence/fundamentals/announcements.py`, the `__main__.py` subcommand, `tests/unit/intelligence/test_announcements.py` with recorded JSON fixtures. Tests never use the network.

**Interfaces:**
- `parse_announcements(payload: Mapping, allowlist) -> list[Observation]`. It finds notices that say "delist", "will delist" or "monitoring tag" and name an allowlisted base asset.
- `refresh(fetch: Callable[[], Mapping], out: Path, now) -> SourceFile`. It writes `user_data/fundamentals/announcements.json` atomically, including `reviewed_at=now`.

Tests:
- The fixture with a delist notice for an allowlisted coin gives a BLOCK observation for that pair.
- An unrelated coin gives no observation.
- Schema drift (a missing key) raises, and the old cache stays untouched (Review Focus 5).
- An HTTP error raises, the cache stays untouched, and the exit code is nonzero.

- [ ] Write the tests, see them fail, implement, see them pass. In the runbook, the owner checks this on their machine (this sandbox cannot reach binance.com).

### Task 5: Wire fundamentals into the pipeline

**Files:**
- `integrations/freqtrade/pipeline.py`: `SyntheticBook` and `TickerBook` take a `FundamentalsView`. `record_assessment` writes the assessment to the ledger.
- `user_data/strategies/ConductorStrategy.py`: load the sources at `bot_start`. In research, an invalid source stops the start (fail closed). In dry-run, an invalid source gives `UNKNOWN` everywhere.
- `integrations/freqtrade/validation.py`: the report lists covered and uncovered categories.
- Contract test `tests/contract/test_fundamentals_contract.py`: a fixture macro event inside the contract timerange blocks the entry the shock data would otherwise make. The decision's FUNDAMENTAL_BLOCK detail names `macro`.

- [ ] Write the contract and integration tests. See them fail (flags are `{}` today). Implement. Run the full suite.

### Task 6: Correlation into the risk gate

**Files:** `portfolio/correlation.py`, `risk/service.py` (`assess(..., correlations: Mapping[str, Decimal] | None = None)`), the pipeline, and tests.

**Interfaces:**
- `pair_correlations(frames: Mapping[str, DataFrame], pair, others, at, window=720, min_common=240) -> dict[str, Decimal]`. It uses closed candles up to `at` only.

Tests:
- Two identical series give 1.0.
- Inverted series give −1.0.
- 100 common candles give 1.0 (Review Focus 4).
- A candle after `at` doesn't change the result.
- When the gate receives `None` and there is an open trade, CORRELATED_EXPOSURE fails. When there is no open trade, nothing binds.

- [ ] Write the tests, see them fail, implement. The risk coverage stays at 100%.

### Task 7: Promotion workflow

**Files:**
- `strategies/promotion.py`
- `config/intelligence/promotion.yaml`: the D-31 thresholds and `owner_approved: false`
- `__main__.py` `strategy` subcommands: `status`, `mark-backtested --report`, `promote --report --reason`, `suspend --reason`, `retire --reason`
- `validation.py`: the report gains `code_hash`, and a `gate` computed on the holdout metrics
- `pipeline.py`: dry-run evidence from the ledger
- `tests/unit/strategies/test_promotion.py`, `tests/integration/test_promotion_flow.py`

**Interfaces:**
- `check_promotion(report: dict, current: StrategyDefinition, config_hash: str, thresholds: PromotionConfig) -> list[str]`. It returns the failure reasons; an empty list means it may promote.
- `promote(ledger, key, report_path, reason, now) -> StrategyDefinition`.
- `evidence_for(ledger, definition) -> Evidence`.

Tests, one per refusal:
- not approved;
- hash mismatch (Review Focus 3);
- in-sample label;
- holdout gate fails;
- wrong status;
- empty reason.

The happy path records the VALIDATED row plus the event. After it, `current_registry` shows VALIDATED and dry-run `select` can pick the strategy with that evidence. Editing the YAML afterwards makes it DRAFT with no evidence.

- [ ] Write the tests, see them fail, implement, run them.

### Task 8: Evaluation reports and the walk-forward harness

**Files:**
- `intelligence/evaluation/{regime,ranking,walkforward}.py`
- `portfolio/capital.py`
- `__main__.py` `evaluate regime|ranking|capital`
- `tests/unit/intelligence/test_evaluation.py`

**Interfaces:**
- `regime_report(frames, horizon_h=24) -> dict`. Per label, it gives the count, flip rate, mean and standard deviation of the forward return, and the forward volatility. It also gives a Kruskal–Wallis-style separation statistic, computed with numpy.
- `strategy_by_regime(trades) -> dict`. Per strategy and label, it gives the expectancy in R and the number of trades.
- `ranking_report(ledger) -> dict`. Over research trades, it gives score quintiles against realised R and Spearman's rho.
- `walk_forward(model: RegimeModel, frames, folds=4) -> dict`. It uses an expanding window; the model is refit for each fold, and the rule baseline is a no-op fit. The metric is the out-of-sample separation.
- `capital_report(ledger, config) -> dict`. It gives the average deployed share, the idle cash and the share of proposals rejected by sizing caps. It **recommends** only.

Tests:
- Synthetic data where the label truly separates returns gives a positive separation; shuffled labels give about 0.
- The fold boundaries never overlap.
- Ranking on fixture trades gives a known rho.
- The reports write files only and leave the ledger and config unchanged.

- [ ] Write the tests, see them fail, implement, run them.

### Task 9: Docs, CI and runbook

- The CI research-coverage gate (95% branch) adds `intelligence/fundamentals`, `intelligence/evaluation`, `portfolio/correlation.py`, `portfolio/capital.py` and `strategies/promotion.py`.
- Update these docs:
  - `AI_INTELLIGENCE_SPECIFICATION` (implementation status);
  - `PORTFOLIO_MANAGEMENT_SPECIFICATION` and `BACKTESTING_AND_VALIDATION` (the promotion workflow);
  - `RISK_MANAGEMENT_SPECIFICATION` (correlation source);
  - `OPEN_TECHNICAL_DECISIONS`: D-18 sources, plus new entries for the fundamentals thresholds, the announcements assumption, the correlation window and the promotion evidence;
  - `OPERATIONS_RUNBOOK` (`fundamentals refresh`, `evaluate`, `strategy promote`);
  - `PROJECT_STATUS` and `CHANGELOG`.
- [ ] Run ruff, mypy, and the full suite on 3.12, 3.13 and 3.14 plus PostgreSQL. Then the whole-branch review and the report.

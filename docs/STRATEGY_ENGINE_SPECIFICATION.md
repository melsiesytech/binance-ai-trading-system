# Strategy Engine Specification

**Status:** Proposed. No strategy is approved or validated yet.

## Strategy as a plugin

Each strategy in our library is a pure-Python module implementing:

```python
class StrategySpec(Protocol):
    definition: StrategyDefinition          # metadata, loaded from config/strategies/<id>.yaml
    def signals(self, df: DataFrame, params: Params) -> DataFrame: ...   # adds entry_signal, exit_signal
    def stop_distance(self, row, params) -> float: ...                   # used for sizing and custom_stoploss
    def exit(self, trade_state, row, params) -> ExitDecision | None: ...
```

Strategies do not import Freqtrade, read wallets or size positions. `ConductorStrategy` runs every enabled strategy's `signals()` per pair and stores the results as columns; selection decides which one may act.

## Registry record

id, name, semver version, category, description, supported regimes, timeframes, required data, entry/exit/stop rules (prose + code reference), sizing requirements, parameters with allowed ranges, risk characteristics, backtest history, out-of-sample results, validation status (`DRAFT → SCREENED → CONFIRMED → PAPER`, with `SUSPENDED` and `RETIRED`; see Status state machine below), enabled flag, code hash. Only `PAPER` (or legacy `VALIDATED`) + enabled strategies are eligible. Any code or parameter change resets status to `DRAFT`.

History (Phase 3, superseded by the Phase 11 state machine below): allowed transitions are DRAFT→BACKTESTED→VALIDATED, VALIDATED⇄SUSPENDED, and any non-retired status→RETIRED; RETIRED is final; every change is a new ledger row. `revise()` creates a new DRAFT row for any code, parameter, version or regime change. The promotion evidence (D-16 thresholds) is not checked yet; that is Phase 6 and needs owner approval of the thresholds.

## Selection

For each pair and candle: eligible = enabled ∧ PAPER (or legacy VALIDATED) ∧ regime ∈ supported_regimes ∧ signal present ∧ stop distance tradeable at current equity. Pick the eligible strategy with the best **out-of-sample, regime-conditioned, cost-adjusted expectancy** with a penalty for drawdown and small samples. None → NO_TRADE. Output includes the reason for each excluded strategy.

Open trades are exited only by the strategy that opened them (`enter_tag`).

## Initial baselines (Phase 5, research candidates only)

1. **Trend pullback (long-only):** 4h EMA50 > EMA200; 1h RSI dips below 40 and turns up; ATR-based stop; exit on trend break or 2R target.
2. **Range mean-reversion:** regime RANGE; close below the lower Bollinger band (20, 2) with RSI < 30; exit at the middle band; stop below recent swing low.
3. **Volatility breakout:** regime BREAKOUT; close above the 20-period Donchian high with volume confirmation; ATR trailing stop.

All long-only spot. Excluded permanently: martingale, unlimited averaging down, grids without a hard stop. DCA and grid categories stay research-only until a capped design exists.

## Implementation status (Phase 5, 2026-12-11)

- **Verified fact:** `trading_system.strategies` implements the three baselines of `docs/STRATEGY_BASELINES.md` behind one interface (`signals`, `exit_reason`, `trailing_stop`), all causal (property-tested: adding later candles never changes an earlier row).
- **Verified fact:** the registry loads `config/strategies/*.yaml`. Only implementations listed in code can load (a file cannot point at a module); defaults must lie in their ranges; supported regimes must match the code; any bad file fails the whole load. A file may declare only DRAFT or BACKTESTED: VALIDATED, SUSPENDED and RETIRED come only from status rows in the ledger.
- **Verified fact:** each strategy is versioned by `code_hash` (its module source and, since Phase 10, every block file; D-59) and a config hash (file content + code hash). An unchanged strategy keeps its ledger row, so an owner's status change sticks; a changed file or code becomes a new DRAFT/BACKTESTED row and must be validated again.
- **Verified fact:** selection excludes, with a stated reason, any strategy that is disabled, not eligible, without a signal, outside its regimes, without an entry, or whose stop is more than 4.5% away; among eligible ones it picks the highest evidence-backed edge, then the strategy key.
- **Recommendation (Claude Code call):** sensitivity runs may move a parameter outside its documented range; those values are recorded in a new config version of the research ledger only.

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact (history, superseded by Phase 11):** owner commands change status only through the allowed transitions, with a required reason and a `strategy.*` system event. Since Phase 11 the governance job also changes statuses, by the written rules.

## Blocks and grammar (Phase 10)

**Verified fact (code and tests).** `trading_system.strategies.blocks` holds one pure, causal function per rule. The three module strategies and the grammar compiler call the same functions; their signals are identical to the pre-Phase-10 modules (frozen copies under `tests/unit/strategies/legacy`).

| Kind | Blocks |
|---|---|
| Entry trigger | `rsi_cross_up`, `close_below_lower_band`, `donchian_breakout`, `breakout_retest` (a dip back to a recently broken high that holds), `liquidity_sweep_reclaim` (a break below the recent low that closes back above it) |
| Confirmation | `rsi_below`, `volume_above_sma` |
| Filter | `h4_uptrend`, `atr_pct_rank_between`, `min_quote_volume_24h` |
| Stop | `atr_stop`, `swing_low_stop`, `percent_stop` |
| Exit | `r_target`, `h4_trend_break`, `middle_band`, `donchian_exit`, `atr_trail`, `time_stop`, `rsi_cross_down` (the opposite signal) |

**Grammar 1.0 (verified fact).** A spec is JSON, validated by strict pydantic models in `strategies/grammar/model.py`; `schema.json` is generated from them (`scripts/build_grammar_schema.py`, checked by a test). It holds: `entry` (one trigger and 0 to 3 confirmations), up to 5 `filters`, one `stop`, `exits` (at least one, including exactly one `time_stop` fed by `$max_hours`), `params` with `default`/`min`/`max`, and the mandatory `mechanism`, `market_state` (regimes and at most 5 state-feature conditions), `sources` and `evidence_label` (verified fact, recommendation, assumption or open question; never "owner decision"). The 4.5% tradeable-stop rule is always applied; a spec cannot remove it.

**Volatility labels (verified fact, code and tests; recommendation D-87).** `LOW_VOLATILITY` and `HIGH_VOLATILITY` are a separate axis from the trend label. The grammar (`market_state.regimes`) and the registry (`supported_regimes`) refuse them; a spec that wants a volatility condition uses a feature condition.

**Behaviour (recommendation, D-58).** Regimes are applied by selection and conditions to entries. A condition on a missing value (NaN) is false, including `!=`; condition values are finite numbers. A missing column raises `MissingFeatureError` (never a silent "no trades"). `ParamRange` is the search space; the safety limits are each block argument's bounds, so a ±20% perturbation may leave the range but not the bounds; non-whole values of whole-number arguments are truncated as in the modules. Registry category for grammar specs: `grammar`. A spec that reads a research-only feature is not confirmable (D-57).

**Library specs (verified fact).** `config/strategies/grammar/` holds `trend-pullback.json`, `range-reversion.json` and `vol-breakout.json`, the grammar form of the three baselines. They carry `evidence_label: assumption`. The module strategies in `config/strategies/*.yaml` remain the registered ones until the owner retires them after parity on PC data (recommendation, Phase 11).

**Code identity (verified fact; owner awareness D-59).** A strategy's `code_hash` covers its module source and every block file, so editing any block makes all three strategies new versions (DRAFT) that must be validated again.

**How a new block is added (recommendation).**
1. Write the function in `blocks/entry.py`, `stops.py` or `exits.py`: pure, closed candles only (row t reads rows ≤ t); an exit's `hit`/`trail` must work for scalars and numpy arrays.
2. Add its `BlockDef` to that file's `BLOCK_LIST` with the argument bounds (`ArgSpec`) and the columns it reads.
3. Run the block tests: `tests/unit/strategies/test_blocks.py` includes the look-ahead test every block must pass (spec requirement). Add a test of its values.
4. Update this table and `CHANGELOG.md`, and tell the owner that all strategy versions change (D-59).

## Status state machine (Phase 11)

**Owner decision (spec 6.5, owner-approved design).** Statuses change only under the owner-signed rule set or by explicit owner command; there is no live status. **Owner decision (2026-12-22, D-85):** suspension and retirement (risk-reducing only) may also run while the rule set is unsigned; promotion stays frozen until it is signed.

**Verified fact (code and tests).** Allowed transitions (`domain/intelligence.py`):

| From | To | Who and on what |
|---|---|---|
| `DRAFT`, legacy `BACKTESTED` | `SCREENED` | job: screening trial |
| `SCREENED` | `CONFIRMED` | job: parity over the full allowlist |
| `CONFIRMED` | `PAPER` | job or `strategy promote`: evidence gate and one-slot reference; both need signed governance rules and a signed gate |
| `PAPER`, legacy `VALIDATED` | `SUSPENDED` | job: suspension rules; or the owner |
| `SUSPENDED` | `PAPER` | job: forward test at the current stress costs (never while the owner holds it) |
| any but `RETIRED` | `RETIRED` | job (from `SUSPENDED`) or the owner |

- **Legacy statuses (recommendation, D-72).** `BACKTESTED` counts as `DRAFT` and `VALIDATED` as `PAPER`. No transition enters them. `mark-backtested` and `clear-pause` are removed. A strategy file may still declare `DRAFT` or `BACKTESTED` only.
- **Transition records (verified fact).** Each transition is one ledger transaction of the new `StrategyDefinition` row, a `StrategyTransition` (trigger `rules` or `owner`, rule, reason, spec hash, rules hash and whether signed, gate thresholds hash, evidence) and a system event. A write that lost a race is refused ("status changed meanwhile"). Entering `PAPER` is also refused, inside the same write, while another strategy is live or the kill switch is on, and leaving `SUSPENDED` for `PAPER` while the owner holds the suspension. Owner rules are `owner.promote`, `owner.suspended` and `owner.retired`. **Open question (D-86):** the registry sync, which records new `DRAFT`/`BACKTESTED` rows for changed code, does not take that lock; **verified fact (stopgap):** the pipeline treats a newest row of another code or config than it loaded as not eligible.
- **Retired specs (verified fact).** A spec hash that was ever `RETIRED` never enters `SCREENED`, `CONFIRMED` or `PAPER` again, also if the same code returns.
- **Identity (recommendation, D-73).** The registry spec hash (key, version, config hash, code hash). Grammar specs that are not in the registry are not governed (D-69).

The rules and values are in `config/intelligence/governance.yaml`, explained in [the rulebook](GOVERNANCE_RULEBOOK.md); decisions D-72 to D-86.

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

id, name, semver version, category, description, supported regimes, timeframes, required data, entry/exit/stop rules (prose + code reference), sizing requirements, parameters with allowed ranges, risk characteristics, backtest history, out-of-sample results, validation status (`DRAFT → BACKTESTED → VALIDATED → SUSPENDED → RETIRED`), enabled flag, code hash. Only `VALIDATED` + enabled strategies are eligible. Any code or parameter change resets status to `DRAFT`.

Implemented in Phase 3 (`domain/intelligence.py`): allowed transitions are DRAFT→BACKTESTED→VALIDATED, VALIDATED⇄SUSPENDED, and any non-retired status→RETIRED; RETIRED is final; every change is a new ledger row. `revise()` creates a new DRAFT row for any code, parameter, version or regime change. The promotion evidence (D-16 thresholds) is not checked yet; that is Phase 6 and needs owner approval of the thresholds.

## Selection

For each pair and candle: eligible = enabled ∧ VALIDATED ∧ regime ∈ supported_regimes ∧ signal present ∧ stop distance tradeable at current equity. Pick the eligible strategy with the best **out-of-sample, regime-conditioned, cost-adjusted expectancy** with a penalty for drawdown and small samples. None → NO_TRADE. Output includes the reason for each excluded strategy.

Open trades are exited only by the strategy that opened them (`enter_tag`).

## Initial baselines (Phase 5, research candidates only)

1. **Trend pullback (long-only):** 4h EMA50 > EMA200; 1h RSI dips below 40 and turns up; ATR-based stop; exit on trend break or 2R target.
2. **Range mean-reversion:** regime RANGE; close below the lower Bollinger band (20, 2) with RSI < 30; exit at the middle band; stop below recent swing low.
3. **Volatility breakout:** regime BREAKOUT; close above the 20-period Donchian high with volume confirmation; ATR trailing stop.

All long-only spot. Excluded permanently: martingale, unlimited averaging down, grids without a hard stop. DCA and grid categories stay research-only until a capped design exists.

## Implementation status (Phase 5, 2026-12-11)

- **Verified fact:** `trading_system.strategies` implements the three baselines of `docs/STRATEGY_BASELINES.md` behind one interface (`signals`, `exit_reason`, `trailing_stop`), all causal (property-tested: adding later candles never changes an earlier row).
- **Verified fact:** the registry loads `config/strategies/*.yaml`. Only implementations listed in code can load (a file cannot point at a module); defaults must lie in their ranges; supported regimes must match the code; any bad file fails the whole load. A file may declare only DRAFT or BACKTESTED: VALIDATED, SUSPENDED and RETIRED come only from status rows in the ledger.
- **Verified fact:** each strategy is versioned by `code_hash` (its module source) and a config hash (file content + code hash). An unchanged strategy keeps its ledger row, so an owner's status change sticks; a changed file or code becomes a new DRAFT/BACKTESTED row and must be validated again.
- **Verified fact:** selection excludes, with a stated reason, any strategy that is disabled, not eligible, without a signal, outside its regimes, without an entry, or whose stop is more than 4.5% away; among eligible ones it picks the highest evidence-backed edge, then the strategy key.
- **Recommendation (Claude Code call):** sensitivity runs may move a parameter outside its documented range; those values are recorded in a new config version of the research ledger only.

## Implementation status (Phase 6, 2026-12-11)

- **Verified fact:** owner commands `strategy mark-backtested | promote | suspend | retire` change status only through the allowed transitions, with a required reason and a `strategy.*` system event. Nothing changes status automatically.

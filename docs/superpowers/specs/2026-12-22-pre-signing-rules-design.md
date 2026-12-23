# Pre-signing rule changes: design

Date: 2026-12-22. Status: the four decisions are **owner decisions** ("approved proceed", 2026-12-22). Lines marked *(my call)* are details I filled in. Evidence: `pre-signing-decisions/evidence.md`.
Repo target: `docs/superpowers/specs/2026-12-22-pre-signing-rules-design.md`.

## Intent

The gate and the governance rules cannot be signed, because their own tests fail. Fix the rules so that they refuse luck and still accept a real edge. The owner can then sign, and the paper system can start promoting strategies.

**Not in scope:** risk limits, the 5% drawdown breaker, signing (the owner does that), live trading, the system comparison (D-44), new strategies.
**Would be a failure:** meeting a target by picking a lucky seed, or weakening a check without recording it.

## Decisions

### D-42: evidence gate
- At least **600** in-sample trades (was 300). The planted 0.2 R test runs at 600 trades (was 400). Its targets stay: at least 80 of 100 real edges pass, at most 5 of 100 lucky ones in each null test.
- The holdout is the most recent **364** days (was 182). It must have a mean above 0 R at stressed costs. The 80% lower-bound check is removed. The 30-trade minimum stays.
- *(my call)* 364 rather than 365, because the window rolls in 91-day steps and 364 is exactly four of them.
- Drawdown: the **median over rolling 12-month windows** is at most 4% (0.8 x the 5% limit). It replaces the whole-history maximum.
- One-pair dependence: without its best pair, the strategy's expectancy lower bound at 80% confidence and stressed costs is above 0. It replaces "no pair above 30% of net R".
- *(my call)* Rolling windows start every 30 days. A history shorter than a year is one window.
- *(my call)* The calibration assumes 133 trades a year, so 600 trades cover about 4.5 years and the holdout has 133.
- *(my call)* The limit of 10 holdout looks stays. Because the window is twice as long, that is about 10 final tests a year, not about 10 every six months.
- *(my call)* Six months of old in-sample data move into the holdout. A strategy whose own recorded in-sample trials already used that data is refused a holdout look until the window has rolled past it. This applies to the three existing drafts for about six months. They are only kept for comparison.

### D-92: model adoption
- Keep "raises the bound in at least 3 of 4 folds", and also require that over all folds together, the kept trades beat the comparison trades at **99%** confidence (paired weekly bootstrap).

### D-89: regime filter
- Accepted as built. The system never widens a strategy's entry regimes. No code change.

### D-90: expected edge
- For promoted strategies, score = edge x confidence x liquidity. The normal cost is no longer subtracted, because the edge is already a lower bound at 2x fees and 3x slippage. Research mode is unchanged.
- *(my call)* If two candidates score the same, the one with the lower cost in R wins. If cost ties too, there is no trade, as today. Without this, strong trends would often tie (confidence and liquidity both cap at 1) and nothing would trade.
- *(my call)* A candidate with an invalid stop still never trades.

## Approaches considered

| Decision | Chosen | Not chosen |
|---|---|---|
| D-42 | More trades, 12-month holdout, two better checks | The fix in the log (35 to 49 of 100); looser limits at 400 trades (72) |
| D-92 | Extra pooled check at 99% | 4 of 4 folds (about 80 good models found); pooled at 97.5% (some seeds miss the limit) |
| D-90 | Drop the second deduction | Keep it: with a 2% stop, about 70% of good simulated strategies never trade |

## Done when
- `evidence calibrate` passes with seed 0 and the repo's own code, and also with seeds 1000 and 2000 *(my call, guards against a lucky seed)*.
- `governance adoption-calibration` passes with seed 0, and also with seeds 1000 and 2000.
- If a target is missed, the build stops and reports the number. No value is tuned to pass.
- Nothing is signed, and `config/risk` is unchanged.

## Left to the builder
Function bodies, test fixtures, wording of the rulebook text.

## Addendum, 2026-12-22 (owner decision after the first measurement)
The first build missed the power target at seed 0 (79 of 100; seeds 1000 and 2000 gave 82 and 85). The owner chose: a leftover shorter than a 3-month stability window joins the window before it, and every calibration scenario runs 1,000 times with the same rates (at most 5%, at least 80%). Results are in D-42.

The separate review of the whole change then found that the 12-month drawdown windows left out up to the last 29 days of the history; the last 365 days are now always one of the windows, and the calibration was run again.

The review also raised holdout looks per strategy. The owner chose: one look per strategy, whatever its version, until the window has rolled past that data (D-97).

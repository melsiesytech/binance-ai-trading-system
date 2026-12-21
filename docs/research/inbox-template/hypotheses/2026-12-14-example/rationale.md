# Example: RSI dip in a 4h uptrend

This folder is a template. Copy it to `hypotheses/<date>-<short-name>/` in the inbox
repository and replace every statement. Label each statement as one of: verified fact,
recommendation, assumption, open question (never "owner decision").

## Mechanism

- (assumption) In an established 4h uptrend, short-lived 1h pullbacks are often bought by
  trend followers, so momentum turning back up tends to resume the trend.

## Market state

- (verified fact) The spec's `market_state` names the regimes and conditions in which the
  hypothesis is expected to work: here TREND_UP, a 4h uptrend (EMA50 above EMA200).

## Sources

- (verified fact) Every source in `spec.json` has a title, an accessed date and a URL or a
  citation. This example cites the project's own baseline document.

## What would falsify it

- (open question) Negative expectancy after costs in the TREND_UP regime across the weekly
  universe, or a result that does not survive the stressed-cost runs.

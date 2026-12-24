# Market Data Specification

**Status:** Proposed.

## Sources

- OHLCV: Freqtrade's ccxt-based downloader and live refresh (public Binance Spot endpoints, no keys). Timeframes: 1h (decision), 4h and 1d (context), 5m (backtest detail for stop realism).
- Market metadata: precision, step size, min notional from ccxt `load_markets()`; snapshotted into the ledger daily.
- Spread/liquidity: ticker bid/ask and 24h quote volume in dry-run; not available historically, so backtests use conservative assumed spreads per pair.

## Universe

Static allowlist (trading; unchanged by Phase 9, see the research universe below), quote currency USDT, about 8–12 large pairs (for example BTC, ETH, BNB, SOL, XRP, ADA, LINK, AVAX), chosen by 90-day median quote volume and spread. Changes need a config change and review. Static lists also keep FreqAI compatible. Survivorship bias is recorded: the list is chosen today, so backtests on earlier periods flatter it.

## Quality rules

Each pair/timeframe gets a status per evaluation:

- `OK` — last closed candle at the expected time, no gaps in the lookback window.
- `STALE` — last candle older than one interval + grace (provisional 2 minutes for 1h). Data feed problem.
- `MISSING` — gaps or duplicate timestamps in the lookback window; timestamps without a timezone or not aligned to the timeframe; a candle that has not closed yet (still forming or in the future); invalid values (NaN, price ≤ 0, negative volume, high/low inconsistent with open/close).
- `INACTIVE` — candles present but any zero-volume candle in the lookback window / exchange reports trading halted. A genuine market state. (Recommendation, implemented in Phase 2: any zero volume in the window blocks entries, because indicators over it are distorted; revisit if a reviewed pair trips it often.)
- `UNAVAILABLE` — fetch failed, no data file for an allowlisted pair, or required columns missing.

Precedence when several apply: `UNAVAILABLE`, `MISSING`, `STALE`, `INACTIVE`, `OK`.

Only `OK` allows entries. All timestamps are UTC, candle open time, and only closed candles are used for features (Freqtrade's dataframe excludes the forming candle).

## Storage

Freqtrade's feather files hold raw OHLCV. The ledger stores observations and data-quality events, not duplicate candles, and references candles by `(pair, timeframe, open_time)`. Implemented in Phase 3 as `MarketObservation` (pair, timeframe, candle open time, quality status, detail, optional last price, spread and 24h quote volume).

## Connectivity note

The current development sandbox cannot reach `api.binance.com`. Data download and dry-run connectivity tests (Phase 2) run on the owner's machine or the deployment host.

## Research data platform (Phase 9)

Labels: *owner decision*, *verified fact* (tests or build-time check), *recommendation (plan's call)*, *assumption*, *open question*. The static trading allowlist above is **unchanged**: the research universe is research data and never edits `config/freqtrade/pairs.json` (D-49).

### Store and layout
- *Recommendation (D-46).* Parquet files under `user_data/marketdata` (Docker volume `marketdata`): `klines/interval=<1h|1m>/symbol=<SYM>/month=<YYYY-MM>/data.parquet`, plus `universe/`, `capture/book`, `capture/depth`, `capture/minutes`, `manifest.jsonl` and `universe/current.json`. Writes are atomic (temp file, then rename).
- *Verified fact.* Every row has `known_at`. Candles: `close_time` = `open_time` + interval and `known_at` = `close_time`. Capture: book and minutes rows `known_at` = the minute's end, depth rows their receipt time. Universe rows: `known_at` = the selection's `as_of`. Macro releases: their own `known_at` (D-53).
- *Verified fact.* All research reads go through `ResearchStore.connect(as_of, datasets)`: DuckDB views filtered by `known_at <= as_of`, built only for the datasets asked for (all by default; selection asks for `klines_1h`, the capture spread for `capture_minutes` and `capture_book`, and so on). `klines()` for named symbols reads only those symbols' files. A dataset with no files has no view, so a query raises an error rather than returning zero rows.
- *Verified fact (D-46).* Writers hold an exclusive lock file, `.lock` under the store root (dot-prefixed, so reads ignore it): archive sync (command and service job), universe selection (command and service job) and backfill. A second holder does not wait: a command exits 1 with "busy", a service job logs "busy" and runs again on the next scheduler tick.
- *Verified fact.* Archive files from 2025-01-01 carry microsecond timestamps, older ones milliseconds; both parse to the same candles.

### Archive scope
- *Recommendation (D-47).* 1h candles for every USDT spot symbol, delisted ones included, from each symbol's first month; 1m candles from 2023-01 only for symbols ever selected into a universe. Leveraged tokens and stablecoin or fiat bases are excluded (`config/research/data.yaml`). Up to 8 listings and downloads run at once; a connection silent for 10 s is dropped and tried again, up to 6 attempts; verified files are parsed, budget-checked, written and recorded one at a time in a fixed order (verified fact, code). Zip files are not kept; the sha256 of each is in `manifest.jsonl`. Monthly files are authoritative over daily ones.
- *Verified fact (fail closed).* A missing or mismatching CHECKSUM file is never written and makes the command exit 1; every gap is reported per pair.

### Universe (spec sections 4 and 6.1; values provisional)
- *Owner-approved spec values.* 30-day median daily quote volume at least 20M USDT; listed at least 365 days; round-trip cost (2 x 0.1% fee, estimated spread, modelled slippage) at most 10% of the median 1R stop distance (switched off, D-99 below); at most 0.1% missing 1h candles over the last year and no gap longer than 6 h; then the top 30 by volume; refreshed weekly. Selection order: volume, listing, quality, cost.
- *Recommendation (D-48), details the spec leaves open.* 1R stop = median stop distance of the library strategies on entry candles only (entry signal true and the stop within the 4.5% tradeable cap), computed causally over each pair's whole stored history and sliced at `as_of`; no entries means insufficient data. A day counts for volume when at least 20 of its 24 1h candles are known (its quote volume is the sum of the candles present); the 30-day median needs at least 28 such days, else insufficient data. Missing candles are judged by the data-quality rule only, so one archive gap (even one hour missing for every pair) does not remove pairs for 30 days. Slippage 0.05% per side. Spread = 30-day mean Corwin-Schultz on UTC daily candles; a pair's spread is replaced by the capture median only when that pair has at least 80% book-minute coverage in the last 7 days. Listing age restarts after a gap longer than 30 days (a relisted symbol counts from its relisting). Young pairs' quality window starts at their listing. Delisting or monitoring notices in the last 180 days exclude a pair. History runs weekly from 2023-01-02.
- *Verified fact (code).* One implementation decides eligibility: weekly selection and `pair_metrics` both evaluate through `PairHistory`, and `eligibility` decides each criterion; the spec boundary tests (20,000,000 vs 19,999,999 USDT; cost 0.0032 against a 3.2% vs 3.19% stop; 8 vs 9 missing candles; 6 h vs 7 h gap; 365 vs 364 days; relisting) run through `select_universe`.
- *Verified fact (code).* A stored week's sha256 covers the decisions (symbol, selected, rank, reasons, notice) and the metrics rounded to 10 significant digits, with the code version (9.1), so float noise between machines does not make a past week "change".
- *Verified fact.* Fewer than 30 eligible pairs gives a smaller universe, never padded; the weekly report lists each dropped pair with its reason and the number failing each rule. Stored weeks are immutable; backfill skips them and `backfill --verify` recomputes and reports mismatches.
- *Recommendation (D-52).* Week W is selected with data known by Monday 00:00 UTC, by a 04:00 UTC job that waits and retries until Sunday's archive is in: every candidate (pairs with a candle known in the 7 days before Monday) must have at least one 1h candle known on Sunday and Sunday's archive source ingested (manifest status `ingested` for the symbol's daily file of that day, or the monthly file covering it); missing hours inside an ingested day are the data-quality rule's job (D-48), not readiness; once the week is more than 24 h old, at least 95% of the candidates is enough and the rest ("stragglers") are listed in the week's report and in the command's JSON output. The command's `--as-of` must be a Monday 00:00 UTC. A live selection whose inputs (exchangeInfo, notices) cannot be fetched is not published, and an empty universe is never published.
- *Verified fact (code).* Ledger events are written only for live (published) selections; re-selecting a stored week is a no-op (it only re-publishes `current.json` if that is stale); backfill stops before the current week, which is selected live only.
- *Stated limitation.* A live week's rows carry `known_at` = Monday 00:00 even though live inputs are fetched at run time (conservative). Monitoring-tag history before capture is not available.
- *Owner decision (D-99, 2026-12-24; replaces D-54).* No cost cap: `max_cost_to_stop` is `null`, so trading cost is measured and reported for each pair but excludes none, and a missing cost or stop does not exclude either. Every simulated trade still pays its costs. A number in the config switches the rule back on.

### Live capture (D-50)
- *Recommendation.* `wss://data-stream.binance.vision` (public, no keys): `bookTicker` summarised per minute and one `depth20@1000ms` snapshot a minute, for the universe pairs, or the trading allowlist while no universe file exists. Missing minutes are never forward-filled after a disconnect.
- *Verified fact.* A pair with no bookTicker for 10 minutes while others stream is "silent": it leaves the expected set and is reported (warning). A minute is complete when every non-silent pair has book and depth and at least half the universe is non-silent. No data for 60 s forces a reconnect. Stale capture (no complete minute for 5 minutes) is critical; 30-day uptime below 99% is a warning.
- *Open question.* Message throughput at 30 pairs has not been measured on the owner's PC.

### Budget and retention (D-51)
- *Recommendation.* 50 GB budget on the `marketdata` volume (spec target), warning at 80%, writers refuse to write over budget, depth snapshots kept 365 days.

### Macro calendar (D-53)
- *Verified fact (checked against bls.gov schedules and the federalreserve.gov FOMC calendar during build; sources in the build report).* CPI, NFP and FOMC releases from 2023, each with `known_at`: 94 dates for 2023 to 2025 (158 in the calendar, 2023 to 2027), none changed by the check. The owner still spot-checks the 2023 to 2025 dates (plan acceptance item 6; runbook section 9, step 8). Releases rescheduled at short notice (the 2025 shutdown) have `known_at` = release minus 24 h, later than the real announcement, so never look-ahead.

### Limitations
Past spreads are estimated, not observed; no monitoring-tag history before capture; a sleeping PC leaves capture gaps; the first 1h download takes hours (estimate).
- *Stated limitation (verified fact, code).* The live notice check reads only the latest 50 articles of Binance's delisting announcements (one page); in a busy period they may not reach back the full 180-day lookback, so an older notice can be missed.
- *Stated limitation (verified fact, code).* The notice match is "delist" or "monitoring tag" in the title, so a "Binance Will Remove the Monitoring Tag for ..." headline also excludes the pair for 180 days (errs toward exclusion).
- *Verified fact (code; owner decision D-98).* A candle that an exchange outage cut short is kept; one that closed late, closed before its open or is off the interval grid is left out. Both are named in `manifest.jsonl` (`detail`) and in the data report (`odd_candles`). More than 2 odd closes refuse the file.
- *Stated limitation (verified fact, code).* An archive file that is refused (missing or wrong checksum) is not recorded as done, so it is downloaded again and alerted (critical) on every 6-hourly pass until the archive fixes it.
- *Stated limitation.* A candidate whose Sunday file is refused or never published stays a straggler; if more than 5% of candidates are stragglers the live selection keeps waiting (warning every alert-repeat window) until the owner decides.

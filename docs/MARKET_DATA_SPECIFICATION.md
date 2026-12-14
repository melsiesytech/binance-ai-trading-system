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
- *Verified fact.* All research reads go through `ResearchStore.connect(as_of)`: DuckDB views filtered by `known_at <= as_of`. A dataset with no files has no view, so a query raises an error rather than returning zero rows.
- *Verified fact.* Archive files from 2025-01-01 carry microsecond timestamps, older ones milliseconds; both parse to the same candles.

### Archive scope
- *Recommendation (D-47).* 1h candles for every USDT spot symbol, delisted ones included, from each symbol's first month; 1m candles from 2023-01 only for symbols ever selected into a universe. Leveraged tokens and stablecoin or fiat bases are excluded (`config/research/data.yaml`). Zip files are not kept; the sha256 of each is in `manifest.jsonl`. Monthly files are authoritative over daily ones.
- *Verified fact (fail closed).* A missing or mismatching CHECKSUM file is never written and makes the command exit 1; every gap is reported per pair.

### Universe (spec sections 4 and 6.1; values provisional)
- *Owner-approved spec values.* 30-day median daily quote volume at least 20M USDT; listed at least 365 days; round-trip cost (2 x 0.1% fee, estimated spread, modelled slippage) at most 10% of the median 1R stop distance; at most 0.1% missing 1h candles over the last year and no gap longer than 6 h; then the top 30 by volume; refreshed weekly. Selection order: volume, listing, quality, cost.
- *Recommendation (D-48), details the spec leaves open.* 1R stop = median stop distance of the library strategies on entry candles only (entry signal true and the stop within the 4.5% tradeable cap), computed causally over each pair's whole stored history and sliced at `as_of`; no entries means insufficient data. Median volume needs 30 complete days. Slippage 0.05% per side. Spread = 30-day mean Corwin-Schultz on UTC daily candles; a pair's spread is replaced by the capture median only when that pair has at least 80% book-minute coverage in the last 7 days. Listing age restarts after a gap longer than 30 days (a relisted symbol counts from its relisting). Young pairs' quality window starts at their listing. Delisting or monitoring notices in the last 180 days exclude a pair. History runs weekly from 2023-01-02.
- *Verified fact.* Fewer than 30 eligible pairs gives a smaller universe, never padded; the weekly report lists each dropped pair with its reason and the number failing each rule. Stored weeks are immutable; backfill skips them and `backfill --verify` recomputes and reports mismatches.
- *Recommendation (D-52).* Week W is selected with data known by Monday 00:00 UTC, by a 04:00 UTC job that waits and retries until Sunday's archive file is in. A live selection whose inputs (exchangeInfo, notices) cannot be fetched is not published, and an empty universe is never published.
- *Verified fact (code).* Ledger events are written only for live (published) selections; re-selecting a stored week is a no-op (it only re-publishes `current.json` if that is stale); backfill stops before the current week, which is selected live only.
- *Stated limitation.* A live week's rows carry `known_at` = Monday 00:00 even though live inputs are fetched at run time (conservative). Monitoring-tag history before capture is not available.
- *Open question (D-54).* The cost rule may leave fewer than 30 pairs; owner to keep it (recommended) or loosen it.

### Live capture (D-50)
- *Recommendation.* `wss://data-stream.binance.vision` (public, no keys): `bookTicker` summarised per minute and one `depth20@1000ms` snapshot a minute, for the universe pairs, or the trading allowlist while no universe file exists. Missing minutes are never forward-filled after a disconnect.
- *Verified fact.* A pair with no bookTicker for 10 minutes while others stream is "silent": it leaves the expected set and is reported (warning). A minute is complete when every non-silent pair has book and depth and at least half the universe is non-silent. No data for 60 s forces a reconnect. Stale capture (no complete minute for 5 minutes) is critical; 30-day uptime below 99% is a warning.
- *Open question.* Message throughput at 30 pairs has not been measured on the owner's PC.

### Budget and retention (D-51)
- *Recommendation.* 50 GB budget on the `marketdata` volume (spec target), warning at 80%, writers refuse to write over budget, depth snapshots kept 365 days.

### Macro calendar (D-53)
- *Verified fact.* CPI, NFP and FOMC releases from 2023, each with `known_at`; all 177 dates for 2023 to 2025 were checked against bls.gov and federalreserve.gov schedules during the build and none changed. Releases rescheduled at short notice (the 2025 shutdown) have `known_at` = release minus 24 h, later than the real announcement, so never look-ahead.

### Limitations
Past spreads are estimated, not observed; no monitoring-tag history before capture; a sleeping PC leaves capture gaps; the first 1h download takes hours (estimate).

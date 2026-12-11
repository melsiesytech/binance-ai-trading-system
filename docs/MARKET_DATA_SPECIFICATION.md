# Market Data Specification

**Status:** Proposed.

## Sources

- OHLCV: Freqtrade's ccxt-based downloader and live refresh (public Binance Spot endpoints, no keys). Timeframes: 1h (decision), 4h and 1d (context), 5m (backtest detail for stop realism).
- Market metadata: precision, step size, min notional from ccxt `load_markets()`; snapshotted into the ledger daily.
- Spread/liquidity: ticker bid/ask and 24h quote volume in dry-run; not available historically, so backtests use conservative assumed spreads per pair.

## Universe

Static allowlist, quote currency USDT, about 8–12 large pairs (for example BTC, ETH, BNB, SOL, XRP, ADA, LINK, AVAX), chosen by 90-day median quote volume and spread. Changes need a config change and review. Static lists also keep FreqAI compatible. Survivorship bias is recorded: the list is chosen today, so backtests on earlier periods flatter it.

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

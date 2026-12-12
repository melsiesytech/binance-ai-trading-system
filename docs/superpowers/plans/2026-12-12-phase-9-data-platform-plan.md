# Phase 9 Data Platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the research data platform: a checksum-verified Binance archive download (1h and 1m klines, delisted pairs included), a Parquet + DuckDB store where every row has `known_at`, a point-in-time weekly universe selector with the spec's eligibility rules, a live book-capture sidecar with health checks, a macro calendar from 2023, and a disk budget that is enforced.

**Architecture:** A new package `trading_system.research` holds the archive client, the store and the universe selector. It may import trading code (strategies, features, fundamentals); nothing outside `research/` and `__main__.py` may import it (an AST test enforces this now, before Phase 10 splits the images). Live capture is an ops sidecar (`ops/capture.py`) that imports nothing from `research`: it reads the universe from a plain JSON file and writes Parquet. All network code takes an injected fetcher or message source; tests use local fixtures only. Two new compose services, `capture` and `research`, share a `marketdata` volume; the existing `ops` service mounts it read-only for its health checks. The trading loop, risk engine, Freqtrade config and allowlist do not change.

**Tech Stack:** Python 3.12–3.14, pandas, pyarrow (present), **duckdb** (new), **websockets** (new, sync client), pydantic, PyYAML, structlog, SQLAlchemy ledger (system events only), pytest + hypothesis. Add `duckdb>=1.4,<2` and `websockets>=13,<18` to `pyproject.toml` `dependencies` and `uv.lock`; add `duckdb` and `duckdb.*` to the mypy `ignore_missing_imports` override.

**Spec:** `docs/superpowers/specs/2026-12-12-autonomous-research-design.md` (sections 4 "Universe", 4a item 5, 6.1, 6.2a "known_at", 7, 8 row "9 Data platform"). Work packages 9.1–9.6: `/mnt/project-files/strategy/2026-12-12-phases-8-12-breakdown.md`, "Phase 9: Data platform".

## Global Constraints

- No change to `config/risk/*`, `config/freqtrade/*` (including `pairs.json`), `config/intelligence/gate.yaml`, the risk engine, `ConductorStrategy`, strategy statuses or `dry_run`. The universe is research data; it never edits the trading allowlist.
- No API keys, ever. Public market-data endpoints only: `https://data.binance.vision` (archive) and its S3 listing `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision`, `https://data-api.binance.vision/api/v3/exchangeInfo`, `wss://data-stream.binance.vision/stream`, and the existing Binance announcements URL in `intelligence/fundamentals/announcements.py`.
- No network in tests. Network functions are thin, injected (`Fetch`, `MessageSource`) and marked `# pragma: no cover - network`.
- Research code lives in `src/trading_system/research/`. Only `research/` itself and `__main__.py` (lazy, inside the command branch) may import `trading_system.research`. `research` never imports `freqtrade` or `ccxt`.
- Spec values, verbatim: 30-day median daily quote volume ≥ 20M USDT; listed ≥ 365 days; round-trip cost (2 × 0.1% fee + estimated spread + modelled slippage) ≤ 10% of the median 1R stop distance of the library's strategies on that pair; ≤ 0.1% missing 1h candles over the last year and no gap longer than 6 h; then top 30 by volume; refreshed weekly; values provisional and reported each week with the pairs dropped and why. Past universes use Corwin–Schultz for spread; monitoring-tag history before capture is a stated limitation. Capture uptime ≥ 99% over 30 days. Disk budget target ≤ 50 GB. Macro calendar from 2023 with `known_at`.
- Every stored row has `open_time`/`close_time` (candles) or its own event time, and `known_at` (candles: `close_time` = `open_time` + interval; capture: receipt or minute end; universe: the selection's `as_of`). Research reads go through `ResearchStore.connect(as_of)`.
- Fail closed: a missing or mismatching CHECKSUM is never written and makes the command exit 1; every gap is reported per pair; stale capture is critical; a live universe whose inputs cannot be fetched is not published; a writer over budget refuses to write.
- Commits: on `feat/phase-9-data-platform` only, under the owner's standing approval of 2026-12-12; no merge to `main` without the final review.

## Review Focus

- Archive files from 2025-01-01 carry **microsecond** timestamps (older ones milliseconds): both must parse to the same candles. → Task 1 `test_parse_ms_and_us_timestamps_agree`.
- A ticker that was delisted and later relisted: listing age must count from the relisting, not from its first-ever candle. → Task 5 `test_relisted_symbol_counts_from_relisting`.
- A websocket drop (or Binance's 24-hour forced disconnect): the minutes without data are missing, never forward-filled from the last book. → Task 7 `test_no_forward_fill_after_disconnect`.
- Fewer than 30 pairs eligible (likely with the cost rule): the universe is smaller, never padded with ineligible pairs, and the report counts failures per criterion. → Task 6 `test_fewer_than_30_eligible_not_padded`.
- The weekly job running before Sunday's daily archive file is published: it must wait and retry, never select on incomplete data. → Task 8 `test_universe_job_waits_for_archive`.

---

### Task 1: Archive client and the research import boundary

**Files:**
- Create: `src/trading_system/research/__init__.py` (docstring: research only; never imported by the trading path), `src/trading_system/research/data/__init__.py`, `src/trading_system/research/data/fetch.py`, `src/trading_system/research/data/archive.py`
- Create: `tests/unit/research/__init__.py`, `tests/unit/research/conftest.py`, `tests/fixtures/binance_vision/listing-page1.xml`, `tests/fixtures/binance_vision/listing-page2.xml`
- Modify: `tests/unit/test_package.py`
- Test: `tests/unit/research/test_archive.py`

**Interfaces:**
- Produces (`fetch.py`): `Fetch = Callable[[str], bytes]`; `class FetchError(RuntimeError)`; `class NotFound(FetchError)`; `http_fetch(url: str, *, timeout: float = 60.0, attempts: int = 3) -> bytes` (urllib, `User-Agent: trading-system/1.0`, HTTP 404 → `NotFound`, other errors retried with 2ⁿ s backoff then `FetchError`).
- Produces (`archive.py`): `BASE_URL`, `LISTING_URL`; `KLINE_COLUMNS = ("open_time", "close_time", "known_at", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote")`; `class ChecksumError(ValueError)`; `@dataclass(frozen=True) class ArchiveFile: symbol: str; interval: str; kind: Literal["monthly", "daily"]; period: str` (`"2024-01"` or `"2024-01-15"`) with properties `url` and `filename`; `list_prefixes(fetch: Fetch, prefix: str) -> list[str]`; `list_keys(fetch: Fetch, prefix: str) -> list[str]`; `usdt_symbols(fetch: Fetch, exclude_bases: Collection[str]) -> list[str]`; `archive_files(fetch: Fetch, symbol: str, interval: str) -> list[ArchiveFile]`; `parse_checksum(body: bytes, filename: str) -> str`; `download_verified(fetch: Fetch, f: ArchiveFile) -> tuple[bytes, str]` (zip bytes, sha256); `parse_klines(zip_bytes: bytes, interval: str) -> pd.DataFrame` (columns `KLINE_COLUMNS`, times tz-aware UTC).
- Produces (`tests/unit/research/conftest.py`): `kline_zip(symbol, interval, period, rows: int, *, unit: Literal["ms", "us"] = "ms", start: datetime | None = None, quote_volume: float = 1e6) -> bytes`; `checksum_body(zip_bytes: bytes, filename: str) -> bytes`; `class FakeFetch` (`dict[str, bytes]` of URL → body, raises `NotFound` for unknown URLs, records `.calls`).

- [ ] **Step 1: Write failing tests** — `test_listing_includes_delisted_symbols` (page lists `BTCUSDT/`, `ETHUSDT/`, `SRMUSDT/` (delisted), `BTCUPUSDT/`, `USDCUSDT/`, `ETHBTC/` → `usdt_symbols(fetch, {"USDC"}) == ["BTCUSDT", "ETHUSDT", "SRMUSDT"]`); `test_listing_follows_pagination` (page 1 `IsTruncated` true → second request URL contains `marker=`; prefixes of both pages returned); `test_checksum_mismatch_refused` (`ChecksumError`, message has both hashes); `test_missing_checksum_refused` (CHECKSUM URL → `NotFound` → `ChecksumError`); `test_checksum_for_other_file_refused`; `test_parse_ms_and_us_timestamps_agree`; `test_known_at_is_close_time` (`close_time == open_time + 1h`, `known_at == close_time`); `test_bad_close_time_refused` (archive close ≠ open + interval − 1 unit → `ValueError`); `test_header_row_tolerated`. In `test_package.py`: `test_trading_path_never_imports_research` (AST over every `.py` in `src/trading_system` except `research/` and `__main__.py`, and over `user_data/strategies/`: no `import`/`from` of `trading_system.research`) and `test_research_never_imports_freqtrade` (covered by the existing walk; assert `research/` is in the scanned set).
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_archive.py tests/unit/test_package.py -v` — FAIL (module missing).
- [ ] **Step 3: Implement.** S3 XML with `xml.etree.ElementTree` (namespace `http://s3.amazonaws.com/doc/2006-03-01/`; `# noqa: S314` with a comment: stdlib expat ≥ 2.4.1 rejects entity expansion attacks, no external entities). Monthly keys under `data/spot/monthly/klines/<SYM>/<iv>/`, daily under `data/spot/daily/klines/<SYM>/<iv>/`; `.zip` keys only. Leveraged tokens are dropped by `^[A-Z0-9]+(UP|DOWN|BULL|BEAR)USDT$`. Timestamp unit: a value ≥ 10¹⁵ is microseconds, else milliseconds. CHECKSUM format: `<64 hex>  <filename>`.
- [ ] **Step 4: Run** the same command — PASS.
- [ ] **Step 5: Commit** `git add src/trading_system/research tests/unit/research tests/fixtures/binance_vision tests/unit/test_package.py && git commit -m "feat(research): data.binance.vision archive client with checksum verification"`

### Task 2: Parquet + DuckDB research store with `known_at`

**Files:**
- Create: `src/trading_system/research/data/store.py`
- Modify: `pyproject.toml`, `uv.lock` (add `duckdb`)
- Test: `tests/unit/research/test_store.py`

**Interfaces:**
- Consumes: Task 1 `KLINE_COLUMNS`, `kline_zip`, `parse_klines`.
- Produces: `class ResearchStore(root: Path, macro_path: Path | None = None)`; `kline_path(interval: str, symbol: str, month: str) -> Path` (= `root/klines/interval=<iv>/symbol=<SYM>/month=<YYYY-MM>/data.parquet`); `write_klines(interval: str, symbol: str, month: str, df: pd.DataFrame) -> Path` (sorted, de-duplicated on `open_time`, written to a dot-prefixed temp file then `os.replace`; refuses rows outside `month` with `ValueError`); `read_month(interval, symbol, month) -> pd.DataFrame | None`; `symbols(interval: str) -> list[str]`; `months(interval: str, symbol: str) -> list[str]`; `connect(as_of: datetime) -> duckdb.DuckDBPyConnection`; `klines(interval: str, symbols: Sequence[str] | None, start: datetime, end: datetime, as_of: datetime) -> pd.DataFrame`. Dataset globs (Tasks 6 and 7 write these): `DATASETS = {"klines_1h": "klines/interval=1h/**/*.parquet", "klines_1m": "klines/interval=1m/**/*.parquet", "universe": "universe/**/*.parquet", "capture_book": "capture/book/**/*.parquet", "capture_depth": "capture/depth/**/*.parquet", "capture_minutes": "capture/minutes/**/*.parquet"}` plus `macro_events` from `macro_path` (`load_sources` → rows `known_at, starts_at, detail, source`).

- [ ] **Step 1: Write failing tests** — `test_write_and_read_round_trip`; `test_write_rejects_rows_outside_month`; `test_rewrite_is_idempotent` (same frame twice → one file, equal bytes); `test_temp_files_invisible_to_views` (a leftover `.tmp-*.parquet` is not read); `test_naive_as_of_refused` (`ValueError`); `test_candle_closing_after_as_of_is_hidden` (`as_of` 10:30 → the 10:00 candle is not visible, 09:00 is); `test_missing_dataset_has_no_view` (querying `capture_book` on an empty store raises `duckdb.CatalogException`, it does not return zero rows); `test_no_view_returns_rows_known_after_as_of` — hypothesis (`max_examples=50`): fixture store with every dataset (1h and 1m klines, a universe file, book/depth/minutes Parquet with `known_at`, a macro YAML); for a drawn `as_of`, every user view from `duckdb_views()` has `max(known_at) <= as_of`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_store.py -v` — FAIL.
- [ ] **Step 3: Implement.** Each view is `SELECT * FROM read_parquet('<root>/<glob>', hive_partitioning = true, union_by_name = true) WHERE known_at <= TIMESTAMPTZ '<as_of ISO>'`; the literal comes from the validated `datetime`, never from user text. A dataset with no files gets no view. `macro_events` is registered from a DataFrame with the same filter.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `git add pyproject.toml uv.lock src/trading_system/research/data/store.py tests/unit/research/test_store.py && git commit -m "feat(research): Parquet/DuckDB store; every view filtered by known_at"`

### Task 3: Market-data config, disk budget and retention

**Files:**
- Create: `src/trading_system/ops/disk.py`
- Modify: `config/ops/ops.yaml` (version `1.1.0`; new sections below), `src/trading_system/ops/config.py`, `src/trading_system/ops/monitor.py` (`health.disk`), `src/trading_system/ops/service.py` (`Layout.marketdata`), `src/trading_system/__main__.py` (`Layout(..., Path("user_data/marketdata"))`)
- Test: `tests/unit/ops/test_disk.py`, `tests/unit/ops/test_ops_config.py`, `tests/unit/ops/test_monitor.py`

```yaml
marketdata:                    # research store, archive and capture (Phase 9); provisional
  root: user_data/marketdata
  budget_gb: 50                # spec target ≤ 50 GB
  warn_fraction: "0.8"
  depth_retention_days: 365
capture:
  max_age_minutes: 5           # no complete minute for 5 min: capture is down
  uptime_target: "0.99"
  uptime_window_days: 30
  flush_minutes: 15
```

**Interfaces:**
- Produces: `class MarketDataConfig(_Strict): root: Path; budget_bytes: int; warn_fraction: Decimal; depth_retention: timedelta`; `class CaptureConfig(_Strict): max_age: timedelta; uptime_target: Decimal; uptime_window: timedelta; flush_every: timedelta`; `OpsConfig.marketdata`, `OpsConfig.capture`; `parse_schedule = _schedule` exported from `ops/config.py`. `OpsPaths.marketdata_dir: Path`. In `ops/disk.py`: `class BudgetExceeded(RuntimeError)`; `usage_bytes(root: Path) -> int` (regular files, symlinks not followed; missing root → 0); `require_room(root: Path, budget_bytes: int, incoming: int) -> None` (raises `BudgetExceeded`); `disk_state(usage: int, budget_bytes: int, warn_fraction: Decimal) -> CheckState`; `prune_dated(directory: Path, keep: timedelta, now: datetime) -> list[Path]` (removes `date=YYYY-MM-DD` subdirectories older than `now − keep`).

- [ ] **Step 1: Write failing tests** — `test_usage_counts_files_not_symlinks`; `test_require_room_refuses_over_budget` (budget 1000, usage 900, incoming 200 → `BudgetExceeded`; incoming 100 → ok); `test_disk_state_levels` (79% ok, 80% warning, 101% critical; detail names usage and budget in GB); `test_prune_only_old_dated_dirs` (366 days removed, 365 kept, other names untouched); `test_marketdata_and_capture_sections_load` (budget 50 GB = 50 × 10⁹ bytes); `test_budget_must_be_positive`; in `test_monitor.py` add `"health.disk"` to `test_all_ok`'s set and `test_disk_over_budget_is_critical`, `test_no_marketdata_yet_is_ok`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/ops -v` — FAIL.
- [ ] **Step 3: Implement**; `load_ops_config` pops the two new sections (`budget_gb` → bytes as 10⁹ × GB). The monitor's `health.disk` uses `usage_bytes(paths.marketdata_dir)`.
- [ ] **Step 4: Run** `uv run pytest tests/unit/ops tests/integration/test_ops_service.py tests/integration/test_app_role.py -q` — PASS.
- [ ] **Step 5: Commit** `git add config/ops/ops.yaml src/trading_system/ops src/trading_system/__main__.py tests/unit/ops && git commit -m "feat(ops): market-data disk budget, retention and health.disk"`

### Task 4: Archive sync, re-download verification and gap report

**Files:**
- Create: `src/trading_system/research/config.py`, `config/research/data.yaml`, `src/trading_system/research/data/sync.py`, `src/trading_system/research/data/quality.py`
- Modify: `src/trading_system/__main__.py` (`research data sync|verify|report`)
- Test: `tests/unit/research/test_sync.py`, `tests/unit/research/test_quality.py`, `tests/integration/test_research_cli.py`

```yaml
# config/research/data.yaml (Phase 9). Provisional; plan's calls recorded as D-47.
version: 1.0.0
archive:
  intervals:
    "1h": {from: "2017-08", symbols: all}          # every USDT symbol, delisted included
    "1m": {from: "2023-01", symbols: universe_members}
  exclude_bases: [USDC, FDUSD, TUSD, BUSD, DAI, USDP, PAX, USDS, EUR, GBP, TRY, BRL, AEUR, EURI]
```

**Interfaces:**
- Consumes: Task 1 (`Fetch`, `ArchiveFile`, `archive_files`, `usdt_symbols`, `download_verified`, `parse_klines`, `ChecksumError`); Task 2 `ResearchStore`; Task 3 `require_room`, `BudgetExceeded`.
- Produces (`config.py`): `class ArchiveConfig`, `class ResearchDataConfig(version: SemVer, archive: ArchiveConfig)` (strict; Tasks 5 and 8 add `universe` and `schedules`); `load_research_data_config(path: Path) -> ResearchDataConfig`.
- Produces (`sync.py`): `@dataclass(frozen=True) class ManifestEntry: url: str; symbol: str; interval: str; kind: str; period: str; status: Literal["ingested", "refused"]; zip_sha256: str | None; rows: int; first_open: datetime | None; last_open: datetime | None; detail: str; recorded_at: datetime`; `class Manifest(root: Path)` (append-only `manifest.jsonl`; `append(e)`, `entries() -> list[ManifestEntry]`, `ingested(url: str) -> ManifestEntry | None`); `@dataclass class SyncResult: downloaded: int; skipped: int; refused: list[str]`; `sync_symbol(fetch: Fetch, store: ResearchStore, manifest: Manifest, symbol: str, interval: str, since: str, now: datetime, room: Callable[[int], None]) -> SyncResult`; `@dataclass class VerifyResult: url: str; match: bool; detail: str`; `verify_period(fetch, store, manifest, symbol, interval, period) -> VerifyResult`.
- Produces (`quality.py`): `@dataclass class GapReport: expected: int; missing: int; missing_share: float; max_gap_hours: float; gaps: list[tuple[datetime, datetime]]; duplicates: int`; `gap_report(open_times: pd.Series, interval: str, start: datetime, end: datetime) -> GapReport` (a gap of k consecutive missing 1h candles is k hours); `data_report(store: ResearchStore, interval: str, now: datetime, symbols: Sequence[str] | None = None) -> list[dict[str, Any]]` (per symbol: first/last open, `delisted` = last open older than 7 days, the full gap list over the whole history and over the last 365 days).
- CLI: `research data sync --interval {1h,1m} [--symbols A,B] [--from YYYY-MM]`, `research data verify --interval I --period P --symbols A,B`, `research data report --interval I --out reports/data`; all take `--root` (default `user_data/marketdata`) and print one JSON line; exit 1 on any refusal, mismatch or budget stop.

- [ ] **Step 1: Write failing tests** — sync: `test_sync_downloads_listed_months_and_records_manifest`; `test_sync_is_idempotent` (second run: 0 downloads, only listing requests); `test_checksum_mismatch_month_not_written_and_reported` (no Parquet for that month, manifest `refused`, CLI exit 1); `test_current_month_from_daily_files_then_replaced_by_monthly`; `test_today_not_ingested` (today's daily file is listed but skipped); `test_delisted_symbol_synced` (SRMUSDT months ending 2022-11 stored; `data_report` → `delisted: true`); `test_verify_month_matches`; `test_verify_detects_changed_archive` (fake returns a different zip with a matching CHECKSUM → `match False`, detail names both sha256); `test_budget_refusal_stops_sync` (room raises → no partial file, exit 1). Quality: `test_six_hour_gap_passes_seven_fails` (`max_gap_hours` 6.0 vs 7.0); `test_missing_share_boundary` (8 of 8760 → 0.000913; 9 → 0.001027); `test_gaps_listed_with_bounds`; `test_duplicates_counted`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_sync.py tests/unit/research/test_quality.py tests/integration/test_research_cli.py -v` — FAIL.
- [ ] **Step 3: Implement.** Months before the current UTC month come from monthly zips; the current month (and the previous one while its monthly zip is not yet listed) from daily zips of complete UTC days, merged into the month file; a later monthly zip replaces it. Files already `ingested` in the manifest are skipped by URL (archives are immutable; `verify` re-checks). `room(len(zip_bytes) * 2)` is called before each write.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `git add config/research src/trading_system/research src/trading_system/__main__.py tests && git commit -m "feat(research): archive sync, re-download verification and gap report"`

### Task 5: Universe eligibility metrics

**Files:**
- Create: `src/trading_system/research/universe/__init__.py`, `src/trading_system/research/universe/metrics.py`
- Modify: `config/research/data.yaml`, `src/trading_system/research/config.py` (`universe` section)
- Test: `tests/unit/research/test_universe_metrics.py`

```yaml
universe:                       # spec 6.1 values; provisional
  size: 30
  min_median_daily_quote_volume_usdt: 20000000
  volume_window_days: 30
  min_listed_days: 365
  relist_gap_days: 30           # plan's call: listing age restarts after a gap this long
  fee_per_side: "0.001"
  slippage_per_side: "0.0005"   # = config/intelligence/research.yaml est_slippage
  max_cost_to_stop: "0.10"
  stop_window_days: 365
  spread_window_days: 30
  max_missing_share: "0.001"
  max_gap_hours: 6
  quality_window_days: 365
  notice_lookback_days: 180
  history_from: "2023-01-02"
```

**Interfaces:**
- Consumes: Task 4 `gap_report`, `ResearchDataConfig`; `trading_system.features.pipeline.build_features`, `trading_system.integrations.freqtrade.pipeline.resample_4h` (pure, no Freqtrade import), `trading_system.strategies.registry.load_registry` / `RegistryItem`.
- Produces: `class UniverseConfig` (fields above); `daily_from_hourly(k1h: pd.DataFrame) -> pd.DataFrame` (complete UTC days only: 24 candles); `corwin_schultz(daily: pd.DataFrame) -> pd.Series`; `median_daily_quote_volume(daily: pd.DataFrame, as_of: datetime, days: int) -> float | None`; `listed_since(open_times: pd.Series, relist_gap: timedelta) -> datetime`; `StopFn = Callable[[pd.DataFrame], pd.Series]`; `library_stop_distances(registry: Mapping[str, RegistryItem]) -> StopFn` (per candle and strategy, `(close − stop) / close` where `0 < stop < close`, pooled across strategies, indexed by `known_at`); `round_trip_cost(spread: float, cfg: UniverseConfig) -> float`; `@dataclass(frozen=True) class PairMetrics: symbol: str; median_quote_volume: float | None; listed_days: int | None; spread: float | None; spread_source: Literal["corwin_schultz", "capture"]; cost: float | None; stop_distance: float | None; cost_to_stop: float | None; missing_share: float | None; max_gap_hours: float | None`; `pair_metrics(symbol: str, k1h: pd.DataFrame, as_of: datetime, cfg: UniverseConfig, stops: StopFn, captured_spread: float | None = None) -> PairMetrics`; `eligibility(m: PairMetrics, cfg: UniverseConfig) -> list[str]` (reasons from `"volume"`, `"listing_age"`, `"cost"`, `"data_quality"`, `"insufficient_data"`; empty = eligible).

- [ ] **Step 1: Write failing tests** — `test_cs_known_value` (two days H 100.5 / L 99.5 → 0.0100 ± 1e-9); `test_cs_negative_clipped_to_zero` (101/99 then 102/100 → 0.0); `test_cs_flat_days_zero`; `test_daily_drops_incomplete_days`; `test_median_volume_uses_only_days_before_as_of` (a huge day after `as_of` changes nothing); `test_volume_threshold_exact` (median 20,000,000 → eligible; 19,999,999 → `["volume"]`); `test_listing_365_days_boundary` (365 ok, 364 → `listing_age`); `test_relisted_symbol_counts_from_relisting` (candles 2020, a 40-day gap, then from `as_of − 200 d` → `listing_age`); `test_cost_rule_exact` (spread 0.0002, fee 0.001, slippage 0.0005 → cost 0.0032; stop 0.032 → ok; 0.0319 → `cost`); `test_quality_limits` (8 missing of 8760 and a 6 h gap → ok; 9 missing → `data_quality`; a 7 h gap → `data_quality`); `test_library_stop_distances_from_registry` (the three shipped strategies on synthetic 1h data → finite, positive pooled median); `test_metrics_ignore_rows_after_as_of`; `test_captured_spread_replaces_estimate` (`spread_source == "capture"`).
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_universe_metrics.py -v` — FAIL.
- [ ] **Step 3: Implement.** Corwin–Schultz on consecutive UTC days t, t+1, assigned to t+1: β = ln(Hₜ/Lₜ)² + ln(Hₜ₊₁/Lₜ₊₁)²; γ = ln(max(Hₜ,Hₜ₊₁)/min(Lₜ,Lₜ₊₁))²; k = 3 − 2√2; α = (√(2β) − √β)/k − √(γ/k); S = 2(eᵅ − 1)/(1 + eᵅ), negative → 0. The pair's spread is the mean of S over the last `spread_window_days`. Stop distance is the median of the pooled series over the last `stop_window_days`; missing share and max gap use `gap_report` over the last `quality_window_days`. Only candles with `known_at <= as_of` are used.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `git add config/research src/trading_system/research tests/unit/research && git commit -m "feat(research): universe eligibility metrics (volume, listing, cost vs 1R, quality)"`

### Task 6: Weekly universe selection, point-in-time history and report

**Files:**
- Create: `src/trading_system/research/universe/select.py`, `src/trading_system/research/universe/report.py`
- Modify: `src/trading_system/__main__.py` (`research universe select|backfill`; `research data sync --universe-members`)
- Test: `tests/unit/research/test_universe_select.py`, `tests/integration/test_universe_ledger.py`

**Interfaces:**
- Consumes: Task 5 everything; Task 2 `ResearchStore`; `announcements.fetch_latest`, `announcements.parse_announcements`; `Ledger`, `SystemEvent`.
- Produces: `UNIVERSE_CODE_VERSION = "9.0"`; `class UniverseError(RuntimeError)`; `week_start(t: datetime) -> datetime` (Monday 00:00 UTC ≤ t); `@dataclass(frozen=True) class UniverseRow: week: date; as_of: datetime; known_at: datetime; symbol: str; selected: bool; rank: int | None; reasons: list[str]; metrics: PairMetrics; notice: str | None; monitoring_tag_known: bool`; `@dataclass(frozen=True) class UniverseSelection: week: date; as_of: datetime; rows: list[UniverseRow]; selected: list[str]; live: bool; code_version: str; sha256: str`; `@dataclass(frozen=True) class LiveInputs: trading: frozenset[str]; notices: Mapping[str, str]`; `fetch_live_inputs(fetch: Fetch, announcements_fetch: Callable[[], Mapping[str, Any]], candidates: Sequence[str], now: datetime, lookback: timedelta) -> LiveInputs` (raises `UniverseError` on any fetch or parse failure); `select_universe(store: ResearchStore, as_of: datetime, cfg: UniverseConfig, stops: StopFn, live: LiveInputs | None = None) -> UniverseSelection`; `save_selection(store: ResearchStore, sel: UniverseSelection) -> Path` (`universe/week=<YYYY-MM-DD>/data.parquet`; same sha → no-op; different sha → `UniverseError("past universe changed")`); `load_selection(store, week: date) -> UniverseSelection | None`; `publish_current(store, sel) -> Path` (`universe/current.json` = `{"week", "pairs": ["BTC/USDT", ...], "sha256"}`, atomic); `backfill(store, cfg, stops, start: date, end: date) -> list[UniverseSelection]`; `universe_members(store: ResearchStore) -> list[str]` (every symbol ever selected); `record_selection(ledger: Ledger, sel: UniverseSelection, now: datetime) -> None` (`SystemEvent(kind="research.universe.selected", payload={week, sha256, selected, live})`); `report(sel: UniverseSelection, previous: UniverseSelection | None) -> dict[str, Any]` and `render_markdown(r: dict[str, Any]) -> str` (in/out vs last week with reasons, failure count per criterion, the provisional-values notice, and the monitoring-tag limitation for non-live weeks).

- [ ] **Step 1: Write failing tests** — `test_top_30_by_volume` (40 eligible → 30 selected in volume order, ties by symbol; 10 with reason `rank`); `test_fewer_than_30_eligible_not_padded` (12 eligible → 12 selected; report counts per criterion); `test_candidates_need_recent_candles` (no 1h candle in the 7 days before `as_of` → not a candidate); `test_past_universe_reproducible` (backfill twice → identical sha and file bytes); `test_future_data_does_not_change_past_universe`; `test_delisted_pair_in_past_universe` (data ending 2024-06 → selected for 2024-01-01, absent 2024-07-01); `test_notice_excludes_pair` (reason `notice`); `test_not_trading_excluded` (reason `not_trading`); `test_live_fetch_failure_publishes_nothing` (`current.json` unchanged, `UniverseError`); `test_changed_past_universe_refused`; `test_weekly_report_lists_in_and_out_with_reasons`; `test_universe_members_union`; integration (`ledger_url`): `test_selection_recorded_in_ledger`. Tests inject a `StopFn` returning a constant distance so they stay fast.
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_universe_select.py tests/integration/test_universe_ledger.py -v` — FAIL.
- [ ] **Step 3: Implement.** Candidates are store symbols with a 1h candle known in the 7 days before `as_of`. Metrics in order volume → listing → quality → cost (cheap first; a pair failing volume is not evaluated further and its later metrics are null). `sha256` over the canonical JSON of rows + `UNIVERSE_CODE_VERSION`. Live weeks: exchangeInfo `status == "TRADING"` from `https://data-api.binance.vision/api/v3/exchangeInfo?permissions=SPOT`; delisting or monitoring-tag notices within `notice_lookback_days` exclude. Captured spread replaces Corwin–Schultz when `capture_minutes` covers ≥ 80% of the 7 days before `as_of` (median of `spread_bps_mean` / 10⁴). CLI: `research universe select [--as-of ISO]` (current week is live and publishes `current.json`, writes `reports/universe/<week>.md|.json`, records the ledger event); `research universe backfill --from 2023-01-02 [--to ISO]`.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `git add src/trading_system tests && git commit -m "feat(research): weekly point-in-time universe with report and ledger record"`

### Task 7: Live book capture sidecar

**Files:**
- Create: `src/trading_system/ops/capture.py`
- Modify: `pyproject.toml`, `uv.lock` (add `websockets`), `src/trading_system/ops/monitor.py` (`health.capture`), `src/trading_system/__main__.py` (`ops capture`, `ops capture-health`, `ops capture-report`, dispatched **before** `_ops` loads database settings), `docker-compose.yml` (`capture` service, `marketdata` volume, `ops` mounts it read-only)
- Test: `tests/unit/ops/test_capture.py`, `tests/unit/ops/test_monitor.py`, `tests/security/test_compose.py`

**Interfaces:**
- Consumes: Task 3 `OpsConfig.capture`, `OpsConfig.marketdata`, `require_room`, `BudgetExceeded`, `prune_dated`, `CheckState`. Does **not** import `trading_system.research`.
- Produces: `STREAM_URL = "wss://data-stream.binance.vision/stream?streams="`; `streams_for(pairs: Sequence[str]) -> list[str]` (`btcusdt@bookTicker`, `btcusdt@depth20@1000ms`, …); `MessageSource = Callable[[Sequence[str]], Iterator[Mapping[str, Any] | None]]` (`None` = idle tick at most every 5 s; the iterator ends or raises on disconnect); `websocket_source(streams: Sequence[str]) -> Iterator[Mapping[str, Any] | None]` (`websockets.sync.client.connect`, `recv(timeout=5)`); `@dataclass class CapturedMinute: minute: datetime; book: list[dict[str, Any]]; depth: list[dict[str, Any]]; expected: int; complete: bool`; `class MinuteAggregator(pairs: Sequence[str])` with `on_message(msg: Mapping[str, Any], received: datetime) -> None` and `close_until(now: datetime) -> list[CapturedMinute]`; `class CaptureWriter(root: Path, cfg: OpsConfig)` with `add(minutes: Sequence[CapturedMinute]) -> None`, `flush(now: datetime) -> list[Path]`, `write_status(now: datetime, pairs: Sequence[str], source: str) -> None`; `read_pairs(root: Path, allowlist: Path) -> tuple[list[str], Literal["universe", "fallback"]]`; `run_capture(root: Path, cfg: OpsConfig, source: MessageSource, clock: Callable[[], datetime], pairs: Callable[[], tuple[list[str], str]], should_stop: Callable[[], bool]) -> None`; `capture_uptime(root: Path, start: datetime, end: datetime) -> float`; `capture_state(status: Mapping[str, Any] | None, now: datetime, cfg: OpsConfig) -> CheckState`.
- Row shapes: book (`capture/book/date=YYYY-MM-DD/HHMM.parquet`): `minute, symbol, updates, bid, ask, bid_qty, ask_qty, spread_bps_last, spread_bps_mean, spread_bps_max, known_at` (= minute + 1 min); depth (`capture/depth/...`): `minute, symbol, received_at, last_update_id, bids, asks` (lists of `[price, qty]`), `bid_depth_0_5pct_usdt, ask_depth_0_5pct_usdt, known_at` (= `received_at`); minutes (`capture/minutes/...`): `minute, expected, book_pairs, depth_pairs, complete, known_at`. `capture/status.json`: `last_complete_minute, pairs, universe_source, daily_complete_minutes` (last 31 UTC days), `over_budget`.

- [ ] **Step 1: Write failing tests** — `test_streams_for_pairs`; `test_minute_complete_when_every_pair_has_book_and_depth`; `test_missing_pair_marks_minute_incomplete`; `test_no_forward_fill_after_disconnect` (messages in minute 0 and 4 only → minutes 1–3 incomplete with no book rows; minute 4 rows built only from minute-4 updates); `test_spread_bps_aggregates` (bid 100, ask 100.02 → 2.0 bps; mean and max over updates); `test_depth_within_half_percent`; `test_flush_writes_parquet_atomically_and_status`; `test_uptime_boundary` (30 days of minutes, 432 incomplete → 0.99 meets target; 433 → below); `test_universe_change_resubscribes` (fake source records each connection's streams); `test_fallback_to_allowlist_reported` (no `current.json` → `pairs.json`, source `fallback`, `capture_state` warning); `test_over_budget_stops_writing` (status `over_budget`, no new files, loop keeps running); `test_depth_pruned_after_retention`; `test_capture_state_levels` (no status → warning "capture not started"; last complete minute 6 min old → critical; window uptime < 0.99 → warning); `test_capture_commands_need_no_database` (`main(["ops", "capture-health", "--root", tmp])` with no `DATABASE_URL`). Monitor: add `"health.capture"` to `test_all_ok`. Compose: `test_capture_service` (`command == ["ops", "capture"]`, `restart: unless-stopped`, no ports, no `env_file`, no `DATABASE_URL`, healthcheck runs `python -m trading_system ops capture-health`, `marketdata:/freqtrade/user_data/marketdata` read-write) and `ops` has `marketdata:/freqtrade/user_data/marketdata:ro`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/ops tests/security/test_compose.py -v` — FAIL.
- [ ] **Step 3: Implement.** The loop reconnects with backoff 1 s doubling to 60 s, re-reads pairs once a minute and reconnects when they change, flushes every `flush_every`, calls `require_room` before each flush (on `BudgetExceeded`: drop the buffer, set `over_budget`, keep the status file current), and prunes `capture/depth` once per UTC day by `depth_retention`. Messages are parsed defensively: a malformed message is counted and skipped, never crashes the loop.
- [ ] **Step 4: Run** — PASS, then `uv run pytest -q`.
- [ ] **Step 5: Commit** `git add pyproject.toml uv.lock docker-compose.yml src/trading_system tests && git commit -m "feat(ops): bookTicker and depth-20 capture sidecar with health checks"`

### Task 8: Research service: weekly universe and archive update jobs

**Files:**
- Create: `src/trading_system/research/service.py`
- Modify: `config/research/data.yaml` (`schedules`), `src/trading_system/research/config.py`, `src/trading_system/__main__.py` (`research run`), `docker-compose.yml` (`research` service), `.github/workflows/ci.yml` (add `--cov=trading_system.research` to the 95% research-modules step), `scripts/docker_smoke.sh` (import `duckdb, websockets, trading_system.research`; run `research data report --interval 1h --root /tmp/md --out /tmp/r` on the empty store)
- Test: `tests/unit/research/test_service.py`, `tests/security/test_compose.py`, `tests/security/test_ci.py`

```yaml
schedules:
  archive_update: {every_minutes: 360}
  universe: {at: "04:00", tz: UTC}   # selection for the current week, once its data is in
```

**Interfaces:**
- Consumes: Tasks 4 and 6; `ops.config.parse_schedule`; `ops.scheduler.Scheduler`, `Job`, `JobResult`; `ops.alerts.Alerter`, `Alert`.
- Produces: `build_research_scheduler(cfg: ResearchDataConfig, ops_cfg: OpsConfig, store: ResearchStore, ledger: Ledger, fetch: Fetch, announcements_fetch: Callable[[], Mapping[str, Any]], stops: StopFn, reports_dir: Path, notify: Callable[[Alert], None]) -> Scheduler`; jobs `archive_update` (1h for all symbols, 1m for `universe_members`; any refusal → not ok with a critical alert naming the files) and `universe` (no-op "already selected" when the current week's selection exists; not ok "waiting for archive" while the reference `BTCUSDT` 1h data is not known up to the week start; else select live, save, publish, report, `record_selection`, info alert with in/out).

- [ ] **Step 1: Write failing tests** — `test_universe_job_waits_for_archive` (no Sunday candles → `JobResult.ok is False`, nothing published); `test_universe_job_selects_once_per_week` (second run same week: "already selected", one ledger event); `test_archive_update_reports_refusals_as_alert`; `test_schedules_section_loads`; compose `test_research_service` (`command == ["research", "run"]`, app-role `DATABASE_URL`, `POSTGRES_PASSWORD == ""`, same `depends_on` as `ops`, no ports, `marketdata` rw, `./reports:/freqtrade/reports`; extend the app-role and owner-password loops to include `research`); `test_smoke_script_imports_research_deps`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/research/test_service.py tests/security -v` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check . && uv run ruff format --check . && uv run mypy`; then, where Docker is available, `docker build -t trading-system:p9 . && scripts/docker_smoke.sh trading-system:p9` and the same for `linux/arm64` with buildx + QEMU — PASS on both, recording the image's duckdb and websockets versions. Without Docker, say so in the task report; the CI `docker` job (amd64 + arm64) is then the check and must be green before merge.
- [ ] **Step 5: Commit** `git add config src scripts .github docker-compose.yml tests && git commit -m "feat(research): research service with weekly universe and archive jobs"`

### Task 9: Macro calendar backfill to 2023

**Files:**
- Modify: `scripts/build_macro_calendar.py`, `config/fundamentals/macro.yaml` (regenerated, never hand-edited), `tests/unit/intelligence/test_macro_calendar.py`
- Test: `tests/unit/intelligence/test_macro_calendar.py`, `tests/unit/research/test_store.py` (macro view)

**Interfaces:**
- Consumes: Task 2 `ResearchStore(macro_path=...)`; `intelligence.fundamentals.coverage`.
- Produces: `macro.yaml` with `covers_from: '2023-01-01T00:00:00Z'`; script constant `RESCHEDULED: dict[tuple[str, date], datetime]` giving the explicit `known_at` of releases moved at short notice.

Dates to add (release day; CPI and NFP 08:30 ET, FOMC 14:00 ET). **Assumption: written from memory; the implementer cannot reach bls.gov or federalreserve.gov, so each year's list is checked by the owner against https://www.bls.gov/bls/archived_sched.htm and https://www.federalreserve.gov/monetarypolicy/fomchistorical<YEAR>.htm (acceptance item 6) before the calendar is trusted.**
- CPI 2023: Jan 12, Feb 14, Mar 14, Apr 12, May 10, Jun 13, Jul 12, Aug 10, Sep 13, Oct 12, Nov 14, Dec 12. 2024: Jan 11, Feb 13, Mar 12, Apr 10, May 15, Jun 12, Jul 11, Aug 14, Sep 11, Oct 10, Nov 13, Dec 11. 2025: Jan 15, Feb 12, Mar 12, Apr 10, May 13, Jun 11, Jul 15, Aug 12, Sep 11, Oct 24 (rescheduled), Dec 18 (rescheduled; October 2025 CPI was not published).
- NFP 2023: Jan 6, Feb 3, Mar 10, Apr 7, May 5, Jun 2, Jul 7, Aug 4, Sep 1, Oct 6, Nov 3, Dec 8. 2024: Jan 5, Feb 2, Mar 8, Apr 5, May 3, Jun 7, Jul 5, Aug 2, Sep 6, Oct 4, Nov 1, Dec 6. 2025: Jan 10, Feb 7, Mar 7, Apr 4, May 2, Jun 6, Jul 3, Aug 1, Sep 5, Nov 20 (rescheduled), Dec 16 (rescheduled).
- FOMC 2023: Feb 1, Mar 22, May 3, Jun 14, Jul 26, Sep 20, Nov 1, Dec 13. 2024: Jan 31, Mar 20, May 1, Jun 12, Jul 31, Sep 18, Nov 7, Dec 18. 2025: Jan 29, Mar 19, May 7, Jun 18, Jul 30, Sep 17, Oct 29, Dec 10.

- [ ] **Step 1: Write failing tests** — update `test_counts_per_kind` (CPI 59, NFP 59, FOMC 40); replace the 30-day rule with `test_known_at_rule` (`starts_at − known_at == 30 days`, except entries in `RESCHEDULED`, which equal `starts_at − 24 h`); `test_spot_checked_dates` add `("FOMC statement", 2023-03-22 18:00 UTC)` (EDT), `("US CPI release", 2024-01-11 13:30 UTC)`, `("US Employment Situation (NFP)", 2025-11-20 13:30 UTC)`; `test_backtests_from_2023_report_macro_covered` (`coverage([CAL], 2023-01-02, 2026-12-01)["macro"] == "covered"`); in `test_store.py` `test_macro_view_hides_unannounced_releases` (as_of 2023-01-20 sees the 2023-02-01 FOMC (known 2023-01-02) but not the 2023-03-22 one).
- [ ] **Step 2: Run** `uv run pytest tests/unit/intelligence/test_macro_calendar.py tests/unit/research/test_store.py -v` — FAIL.
- [ ] **Step 3: Implement**: extend the lists, `covers_from` 2023-01-01, `reviewed_at` the run date, header comment without the "2024–2025 not covered" line; run `uv run python scripts/build_macro_calendar.py`.
- [ ] **Step 4: Run** the same tests and `uv run pytest tests/unit/intelligence tests/unit/ops -q` — PASS.
- [ ] **Step 5: Commit** `git add scripts/build_macro_calendar.py config/fundamentals/macro.yaml tests && git commit -m "feat(fundamentals): macro calendar from 2023 with known_at"`

### Task 10: Documents, decisions and the owner runbook

**Files:**
- Modify: `docs/MARKET_DATA_SPECIFICATION.md` (research store and layout, archive scope, `known_at` rules, universe rules and history, capture, budget and retention, limitations; status of the static allowlist unchanged), `docs/OPERATIONS_RUNBOOK.md` (new §9 "Market data platform (Phase 9)"), `docs/OPEN_TECHNICAL_DECISIONS.md`, `docs/TECHNOLOGY_STACK.md` (duckdb, websockets), `docs/ARCHITECTURE.md` (research package and its import boundary), `docs/CHANGELOG.md`, `docs/PROJECT_STATUS.md`
- Test: `tests/security/test_runbook_commands.py`

Decisions to record (each labelled *recommendation (plan's call)* unless stated):
- D-46 Store: Parquet, hive partitions by interval/symbol/month under the `marketdata` volume (`user_data/marketdata`); candle `close_time` = `open_time` + interval and `known_at` = `close_time`; DuckDB views filtered by `as_of`; a dataset with no files has no view.
- D-47 Archive scope: 1h for every USDT spot symbol (delisted included) from its first month; 1m from 2023-01 for symbols ever selected; leveraged tokens and stablecoin/fiat bases excluded; zips not kept (sha256 in `manifest.jsonl`); monthly files authoritative over daily ones.
- D-48 Universe details the spec leaves open: 1R stop = median over 365 days of the library strategies' pooled per-candle stop distance at default parameters; spread = 30-day mean Corwin–Schultz on UTC daily candles, replaced by the capture median once capture covers ≥ 80% of the last 7 days; slippage 0.05% per side (`research.yaml`); listing age restarts after a 30-day gap; notices in the last 180 days exclude; a live selection whose inputs cannot be fetched is not published; history weekly from 2023-01-02.
- D-49 The universe is research data and does not change `config/freqtrade/pairs.json`; trading on it is a separate owner decision.
- D-50 Capture: `wss://data-stream.binance.vision`, `bookTicker` aggregated per minute plus `depth20@1000ms` sampled once a minute; a minute counts toward uptime only if every pair has both; stale > 5 min critical, 30-day uptime < 99% warning; falls back to the trading allowlist without a universe file.
- D-51 Disk: 50 GB budget on the `marketdata` volume, warning at 80%, writers refuse over budget, depth kept 365 days.
- D-52 Weekly timing: week W is selected with data known by Monday 00:00 UTC, by a 04:00 UTC job that retries until Sunday's archive is in.
- D-53 Macro: releases rescheduled at short notice (2025 shutdown) get `known_at` = release − 24 h (later than the real announcement, so never look-ahead); 2023–2025 dates await owner verification.
- D-54 **Open question, owner decision needed:** with the spec's cost rule, round-trip cost ≈ 0.32% needs a median 1R stop ≥ 3.2%; 1h ATR-based stops on large pairs are often nearer 1–2%, so far fewer than 30 pairs may pass. The plan reports the count and does not pad; Phase 9 acceptance "≥ 30 pairs" then depends on the owner keeping or changing the rule.

- [ ] **Step 1: Write failing test** — `test_research_commands_run_in_their_containers`: the runbook contains `docker compose exec research python -m trading_system research data sync --interval 1h`, `... research data verify --interval 1h --period`, `... research data report --interval 1h --out /freqtrade/reports/data`, `... research universe backfill --from 2023-01-02`, `... research universe select`, `... research data sync --interval 1m --universe-members`, and `docker compose exec ops python -m trading_system ops capture-report --days 30`; no `uv run python -m trading_system research` line.
- [ ] **Step 2: Run** `uv run pytest tests/security/test_runbook_commands.py -v` — FAIL.
- [ ] **Step 3: Update** the documents above (statements labelled as owner decision, verified fact, recommendation, assumption or open question; the runbook gives "Success looks like" for each command, the first full 1h download time as an estimate, and that the PC must stay awake for capture uptime).
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check . && uv run mypy` — PASS.
- [ ] **Step 5: Commit** `git add docs tests/security/test_runbook_commands.py && git commit -m "docs: Phase 9 data platform, runbook, decisions D-46 to D-54"`

## Phase 9 acceptance (owner runs on the PC after merge)

1. `docker compose up -d --build`: `capture`, `research` and `ops` run; `docker compose ps` shows `capture` healthy.
2. `research data sync --interval 1h` completes with no refusals; `research data verify --interval 1h --period 2024-01 --symbols BTCUSDT,ETHUSDT` reports `match: true`; `research data report --interval 1h` lists at least one delisted symbol and every gap for every symbol.
3. `research universe backfill --from 2023-01-02`, then `research universe select`: the weekly report lists pairs in and out with reasons; running the backfill again gives the same hashes. Count of selected pairs reported; if below 30, D-54 goes to the owner.
4. `research data sync --interval 1m --universe-members` completes with no refusals.
5. After 30 days, `ops capture-report --days 30` shows uptime ≥ 0.99, and `ops status` shows `health.capture` and `health.disk` ok with usage under 50 GB.
6. Owner checks the 2023–2025 macro dates (Task 9) against the BLS and Federal Reserve archives; a `validate` run starting in 2023 reports macro "covered".

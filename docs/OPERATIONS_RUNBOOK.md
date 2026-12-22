# Operations Runbook — paper trading on your own computer (Windows)

**Scope:** Phases 2 to 10. Freqtrade runs in **dry-run (paper) mode only**, through `ConductorStrategy`, which opens a paper trade only for a strategy you have promoted and only after the risk engine approves it; until then it makes zero trades. No exchange keys are used or needed. Commands are for **PowerShell**, run from the project folder.

If a step does not show the "Success looks like" result, stop and send the output back in the project thread.

## 1. One-time setup

1. Install **Docker Desktop** for Windows (it sets up WSL 2 if needed) and start it. Install **Git for Windows**.
2. Get the code (the repository is private, so sign in to GitHub when asked):
   ```powershell
   git clone https://github.com/melsiesytech/binance-ai-trading-system.git
   cd binance-ai-trading-system
   ```
3. Create your local settings file:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\init_env.ps1
   ```
   **Success looks like:** `created .env from .env.example`, then one `added ...` line per variable and no `WARNING`. It fills every password and secret with a random value of letters and digits and prints only the names, never the values. Your FreqUI username is `owner`; open `.env` in Notepad (`notepad .env`) to read the FreqUI password when you first log in. Never share or commit `.env`.

   **Already have a `.env`?** Run the same command after every `git pull`. It adds only the variables your `.env` is missing (for example `POSTGRES_APP_PASSWORD`, added in Phase 7) and never changes a value you already have. A `WARNING` names a value you must fix yourself.
4. Build the image:
   ```powershell
   docker compose build freqtrade
   ```
   **Success looks like:** the build ends without `ERROR`.

## 2. Download market data

```powershell
docker compose run --rm --no-deps freqtrade download-data --config /freqtrade/config/freqtrade/config.json --timeframes 1h --days 1100 --prepend
docker compose run --rm --no-deps freqtrade download-data --config /freqtrade/config/freqtrade/config.json --timeframes 1h --days 1100
```
**Success looks like:** one line per pair for each command, ending without errors. The data is kept in the Docker volume `ftdata`, not in the project folder. Only 1h candles are needed: the system builds 4h candles from them. 1100 days covers the 1000-candle warm-up, about two years of in-sample history and the six-month holdout.

- **Why two commands (verified fact, Freqtrade 2026.11):** when a pair already has data, `download-data` only adds candles **after** the last one it has; it does not fetch older history and only logs "Requested start date ... earlier than local data start date". `--prepend` fetches the history **before** your first candle (and adds nothing newer); the second command then adds the newest candles. Both merge with the existing file and drop duplicates, so no candle you already have is deleted. On a first download the first command simply downloads everything. Never use `--erase` (it deletes the existing data).
- `--no-deps` keeps the database and the other services from starting for a data command.

Check what you have (first and last candle per pair and timeframe; `list-data` has no timeframe filter and lists every timeframe it finds):
```powershell
docker compose run --rm --no-deps freqtrade list-data --config /freqtrade/config/freqtrade/config.json --show-timerange
```
**Success looks like:** every pair's `1h` row starts at least 1100 days before today.

Check the data quality:
```powershell
docker compose run --rm --no-deps --entrypoint python freqtrade -m trading_system data-quality --datadir /freqtrade/user_data/data/binance --timeframe 1h --allowlist /freqtrade/config/freqtrade/pairs.json
```
**Success looks like:** `"all_ok": true`, with all 8 pairs listed (a pair without data shows `UNAVAILABLE`). Send the output back either way.

## 3. Validate each strategy (research backtests)

**Order of the owner workflow (Phase 8).** Steps 1 to 3 need the stack running (§8), because they use the ledger. The commands are in this section and in §7.
1. Start the stack (`docker compose build`, `docker compose up -d`; §8) and wait until `migrate` shows `Exited (0)` and `db` is healthy.
2. `evidence import-legacy` once, **before the first `validate`** (§7), so that earlier runs and holdout looks count.
3. Run `validate` per strategy, without `--holdout` (this section).
4. Calibrate the gate, copy the `calibration_sha256` line to the host, rebuild, sign, copy the `approved_sha256` line to the host, rebuild (§7). Promotion stays closed until this is done (D-42).
5. Only then `validate --holdout` for the strategy you want to promote, and `strategy promote` (§7).

Run `validate` once per strategy. `--end` is the day **after** the last full day of your data: it means midnight UTC at the start of that date, and only candles before it are used. Example: data downloaded on 2026-12-11 ends mid-day on the 11th, so the last full day is the 10th and `--end` is `20261211`. The reports are written to the `reports\validation` folder in this project.

After every `git pull`, rebuild the image first so the commands below run the current code (this only builds; it starts nothing):
```powershell
docker compose build freqtrade
```

`validate` runs in a one-off `freqtrade` container (it needs the downloaded data in the `ftdata` volume and the ledger). Do **not** add `--no-deps`: without it Docker Compose starts `db` and waits for `migrate` to finish, which `validate` needs because it opens the ledger, requests the holdout and registers trials (with `--no-deps` it fails with `ledger unavailable`). The mount `reports:/freqtrade/reports` and `--out /freqtrade/reports/validation` matter: the daily-R file path is stored in the ledger, and the `ops` container, which runs `promote`, sees the same folder under the same path.

```powershell
mkdir reports\validation -Force
foreach ($s in "trend-pullback", "range-reversion", "vol-breakout") {
  docker compose run --rm -v "${PWD}\reports:/freqtrade/reports" --entrypoint python freqtrade -m trading_system validate --strategy $s --datadir /freqtrade/user_data/data/binance --end 20261211 --user-data-dir /freqtrade/user_data --config /freqtrade/config/freqtrade/config.json --out /freqtrade/reports/validation --jobs 4
}
```
`--jobs 4` runs four of a strategy's backtests at once, one CPU core each; the results are the same for any value. Use about one less than the cores Docker can use (`docker run --rm alpine nproc`), and lower it if Docker runs out of memory (each backtest needs roughly 1 GB).

**How long it takes (verified fact for the counts; the times are an assumption).** One validation runs 1 base + 1 stressed backtest + 2 per parameter + 4 per pair of parameters (+ 2 holdout backtests with `--holdout`):

| Strategy | Parameters | Backtests without `--holdout` | With `--holdout` |
|---|---|---|---|
| trend-pullback | 4 | 34 | 36 |
| range-reversion | 5 | 52 | 54 |
| vol-breakout | 6 | 74 | 76 |

One backtest took 30 to 50 seconds on 240 days of 8 pairs in a sandbox benchmark; on years of data it can take several minutes, so one validation can take **hours**, and the loop above runs all three. Recommendation: set `--jobs` as high as cores and memory allow (each worker needs roughly 1 GB, so `--jobs 4` needs about 4 GB free for Docker on top of the database), keep the PC awake and plugged in, and run it when you do not need the machine. If Docker runs out of memory the command stops with an error and no holdout look is spent (the holdout backtests start only after all in-sample ones succeed); lower `--jobs` and run it again.

**Success looks like:** for each strategy, one JSON line such as `{"paths": ["/freqtrade/reports/validation/trend-pullback-1.0.0-20261212T101500.json", "...md"], "holdout": null, "gate_passed": false, "verdict": "INSUFFICIENT", "in_sample_checks_passed": false, "in_sample_failed": ["in_sample_trades", "dsr"]}`. Without `--holdout` the verdict cannot be PASS (the holdout checks have no data); `in_sample_checks_passed` says whether every other check passed, and `in_sample_failed` lists those that did not. In `reports\validation` you also get `<strategy>-<version>-<spec8>-<time>-daily-r.csv` (the daily R series the gate reads back) and `evidence.json`. **Send all files in that folder back.** Each strategy runs the base and the stressed backtest plus every perturbation (2 per parameter, and 4 per pair of parameters); with `--jobs` several run side by side.

**What `verdict` means (gate v2; `gate_passed` is only the old point-estimate check and no longer decides anything):**
- `PASS`: every gate check passed. It is evidence under the provisional rules, not a forecast of profit, and nothing is promoted automatically.
- `FAIL`: at least one check failed; the report lists each check and its value.
- `INSUFFICIENT`: too little data to judge (fewer than 300 in-sample trades, fewer than 2 calendar weeks, or more than 5% of trades without R), or a strategy is already VALIDATED and the comparison with it is not built until Phase 11 (the report's `gate_v2.reason` says so; D-44). This is not a pass.
- `ERROR`: the gate could not be evaluated. It is written into the report's `gate_v2` (with the error text) and the report files are still written, but the command then stops with an error instead of the JSON line. Send the output back.

**Errors the command can print instead (one JSON line, exit code 1):**
- `ledger unavailable: ...`: the database is not reachable. Check `docker compose ps` (`db` healthy, `migrate` `Exited (0)`) and that you did not use `--no-deps`.
- `holdout refused: spec ... already used the holdout ...; one access per spec`, or `... already has N granted accesses (max 10)`: only with `--holdout`. The refusal is recorded in the ledger and no backtest runs.
- `system comparison with validated strategies: Phase 11`: only with `--holdout`, while a strategy is VALIDATED (D-44). Nothing runs and no holdout look is spent (fail closed). Without `--holdout` the command runs and reports `INSUFFICIENT` instead.
- `data ends before the holdout window ends` or `not enough history before the holdout`: download more or newer data (§2).

- These are research backtests: the strategies are still DRAFT, so they may trade only here, never in dry-run. A good result is not evidence of future profit, and nothing is promoted automatically.
- Do **not** add `--holdout` until the gate is signed (workflow step 5; recommendation, because a look cannot be repeated). The most recent six months are kept back. The holdout guard (D-32) allows one look per strategy spec and at most 10 granted looks per overlapping window; a refused look is recorded and no backtest runs. A granted look is requested only after the in-sample backtests have all finished, so a crash before then spends nothing. A look spends the holdout for that spec for good, so we decide together when to use it.
- Every backtest `validate` runs is recorded as a research trial in the ledger (table `research_trials`); only the base in-sample run counts as a selecting trial. Every holdout request, granted or refused, is a row in `holdout_accesses`.

## 4. Start paper trading (dry-run)

In dry-run only VALIDATED strategies may trade. All three are DRAFT, so the bot will make **no trades** until you approve a promotion.


```powershell
docker compose up -d
docker compose logs --tail 50 freqtrade
```
(From Phase 7 this starts the whole stack; see §8 for the one-time `.env` changes first.)
**Success looks like:** the log contains `Dry run is enabled` and `Using resolved strategy ConductorStrategy`, and no `Refusing to start` line. If you see `Refusing to start Freqtrade`, a safety check stopped it; send the line back.

Open **http://127.0.0.1:8080** in your browser and log in with the username and password from `.env`. It is reachable only from this computer. If the page says the UI is not installed, run `docker compose exec freqtrade freqtrade install-ui` and reload.

## 5. Stop

```powershell
docker compose down
```
Your downloaded data and the paper-trading database stay in Docker volumes. `docker compose down -v` deletes them.

## 6. Emergency stop and breaker (owner commands)

Today the bot never enters a trade, so these do not change what it does yet; from Phase 5 every entry checks them. They change the ledger the bot reads, so they run inside the `ops` container (from Phase 7 `DATABASE_URL` points at the `db` service, which only the containers can reach; start the stack first, §8).

```powershell
docker compose exec ops python -m trading_system risk status
docker compose exec ops python -m trading_system risk emergency-stop on --reason "why you stopped it"
docker compose exec ops python -m trading_system risk emergency-stop off --reason "why it is safe again"
docker compose exec ops python -m trading_system risk breaker-reset --reason "what you reviewed"
```
**Success looks like:** one line of JSON. A reason is required; a breaker reset is refused if the breaker is not tripped. To stop new entries in the running bot right now, use **Stop buying** (`/stopentry`) in FreqUI; open trades keep their exits.

## 7. Fundamentals, promotion and evaluation (Phase 6)

**Fundamentals refresh (daily).** In dry-run, entries are blocked when the announcements cache is older than 24 hours, so refresh it once a day:

```powershell
docker compose exec freqtrade python -m trading_system fundamentals refresh --out /freqtrade/user_data/fundamentals/announcements.json --allowlist /freqtrade/config/freqtrade/pairs.json
```
**Success looks like:** JSON with `reviewed_at` and any delisting or monitoring notices for your pairs. An `error` means the cache was not changed; entries stay blocked once it is a day old. Review `config/fundamentals/token-unlocks.yaml` weekly (add large unlocks for your coins and update `reviewed_at`); the bot reads that folder directly, no rebuild needed. Phase 7 will schedule the refresh. The macro calendar (`config/fundamentals/macro.yaml`) covers 2023-01-01 to 2027-12-31 (Phase 9 extended it back to 2023) and has no age limit; after 2027-12-31 every dry-run entry is blocked until you add 2028 dates to `scripts/build_macro_calendar.py` from the BLS and Federal Reserve schedules and run `uv run python scripts/build_macro_calendar.py`.

**Strategy status (owner only, a reason is always required).**

```powershell
docker compose exec ops python -m trading_system strategy status
docker compose exec ops python -m trading_system strategy mark-backtested trend-pullback --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDDTHHMMSS.json --reason "report reviewed"
docker compose exec ops python -m trading_system strategy promote trend-pullback --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDDTHHMMSS.json --reason "holdout passed"
docker compose exec ops python -m trading_system strategy suspend trend-pullback --reason "why"
```
These run inside the `ops` container, which reads the configuration built into the image. After you edit anything under `config\` other than `config\fundamentals\`, rebuild and restart first: `docker compose build` then `docker compose up -d`.
`promote` recomputes the evidence gate from the report's raw per-trade R and the trial registry (it does not trust the report's own verdict). It refuses when the gate (`config/intelligence/gate.yaml`) is not signed or not calibrated for the current risk settings, when the report is an old schema-1 report without per-trade R, when the report is for another version, config or code, or when any gate check fails. It prints every reason. `promotion.yaml` and `strategy thresholds-hash` no longer exist (D-31 is replaced by the gate, D-40).

**Evidence gate (owner only).** The gate must be calibrated and then signed by you before any strategy can be promoted (D-40, D-41). Status (verified fact, D-42): the calibration with the provisional values currently fails the power target, so the gate cannot be signed and promotion stays closed. The steps below are what you do once D-42 is decided and the gate values are changed to pass. Run them in this order; the stack must be up (§8).

1. **Import earlier runs, once, before the first `validate`** (needs the ledger):
   ```powershell
   docker compose exec ops python -m trading_system evidence import-legacy --reports /freqtrade/reports/validation
   ```
   It registers every pre-Phase-8 report in that folder as one trial, and `holdout-log.jsonl` in the same folder as granted holdout accesses. It prints `{"trials_added": n, "holdout_accesses_added": m}`; running it again adds nothing. Then run `validate` (§3) for each strategy.
2. **Calibrate** (does not need the ledger):
   ```powershell
   docker compose exec ops python -m trading_system evidence calibrate --out /freqtrade/reports/calibration
   ```
   It runs the null and power tests on the `gate.yaml` the container reads (100 runs by default; `--runs` and `--seed` are optional) and writes `calibration-YYYYMMDDTHHMMSSZ.json` and `.md` into `reports\calibration` on the host (also on a failure). It prints which targets failed; the exit code is 0 only on a pass. On a pass it also writes the `calibration_sha256` line into the container's copy of `gate.yaml`. The same value is in the `.json` report under `calibration_sha256`.
3. **Copy the calibration line to the host and rebuild** (D-45: `config/` is baked into the image, so a line written in the container is lost when the container is recreated). Open `config\intelligence\gate.yaml` on the host, replace `calibration_sha256: null` with `calibration_sha256: <value from the report>`, change nothing else, then run `docker compose build` and `docker compose up -d`.
4. **Sign** (owner only). Precondition: the `gate.yaml` the container reads already has the `calibration_sha256` line from step 3, for the current thresholds and risk values:
   ```powershell
   docker compose exec ops python -m trading_system evidence sign --result /freqtrade/reports/calibration/calibration-YYYYMMDDTHHMMSSZ.json
   ```
   It refuses, with every reason, unless that line matches the current thresholds and risk values and the result passed. On success it prints `{"approved_sha256": "<value>"}` and writes it into the container's `gate.yaml`. Signing authorises autonomous promotion under these thresholds.
5. **Copy the signature to the host and rebuild.** Put `approved_sha256: <the printed value>` into `config\intelligence\gate.yaml` on the host (keep the `calibration_sha256` line), then `docker compose build` and `docker compose up -d`. Editing any value in `gate.yaml` afterwards, however small, voids both the calibration and the signature (the two hash lines are not part of what is hashed).
6. **Holdout look, then promotion** (below): `validate --holdout` (§3 command with `--holdout` added; one look per spec), then `strategy promote`.

`evidence trials` prints the selecting trials in the registry as JSON; `--family NAME` (a family or a strategy key) narrows it:
```powershell
docker compose exec ops python -m trading_system evidence trials
```
- Assumption (not tested here): the hash-line behaviour in step 3 and 5 follows from `config/` being built into the image (open question D-45).
- The calibration is tied to the risk settings too: `calibration_sha256` is a hash over the gate thresholds plus `max_drawdown` and `risk_per_trade` from `config/risk/provisional.yaml`, so changing either risk value also voids it (the gate only reads those values; it never changes them).

**Evaluation reports (change nothing).**

```powershell
uv run python -m trading_system evaluate regime --datadir user_data\data\binance
uv run python -m trading_system evaluate trades --ledger sqlite:///user_data/research/RUN.sqlite
docker compose exec ops python -m trading_system evaluate capital
```
Each writes a JSON report under `reports\evaluation\`.

## 8. Continuous operation (Phase 7)

From Phase 7 the whole system runs as one Docker stack that starts by itself:

| Service | What it does |
|---|---|
| `db` | the ledger (PostgreSQL) |
| `migrate` | one-shot at every start: updates the ledger schema and the bot's database login, then exits |
| `freqtrade` | the dry-run bot; starts only after `migrate` succeeded |
| `ops` | health checks every 5 minutes, Telegram alerts, the daily delisting refresh (00:30 UTC), the Freqtrade database backup (01:00 UTC), the daily report (06:00 Cairo time) and the drift check (hourly) |
| `backup` | the ledger backup (01:00 UTC) into the `backups` folder |

**Database logins** (owner decision D-24: the bot can only add and read ledger rows):

| Variable in `.env` | Login | Used by |
|---|---|---|
| `POSTGRES_PASSWORD` | `trading`, the database owner | `db` (sets it when the database volume is first created) and `migrate` (schema changes, role and grants). Blanked in every other container. |
| `POSTGRES_APP_PASSWORD` | `trading_app`, SELECT and INSERT only | `migrate` sets the role to this password at every start; `freqtrade`, `ops` and `app` connect with it (compose builds their `DATABASE_URL` from it); `backup` dumps with it. |

1. Add the missing variable: `powershell -ExecutionPolicy Bypass -File scripts\init_env.ps1` (§1). It generates `POSTGRES_APP_PASSWORD` (32 letters and digits, different from `POSTGRES_PASSWORD`) and keeps everything else. `migrate` refuses to start the stack if this password is shorter than 20 characters, contains anything but letters and digits, or equals the owner password.
2. Nothing else to change: you do **not** need to edit `DATABASE_URL`. Inside Docker it is always built from `POSTGRES_APP_PASSWORD`; the value in `.env` is only used when you run the code outside Docker.
3. Check: `docker compose config --quiet` prints nothing.
4. `POSTGRES_PASSWORD` is read only when the `pgdata` volume is first created. If you change it after that, the database keeps the old one and `migrate` fails to log in: put the old value back (or change it inside the database first). `POSTGRES_APP_PASSWORD` can be changed at any time; the next start of `migrate` applies it.
5. Optional, for phone alerts: in Telegram, message **@BotFather**, send `/newbot`, follow the steps and copy the token. Then send any message to your new bot and open `https://api.telegram.org/bot<token>/getUpdates` in your browser; the number after `"chat":{"id":` is your chat id. In `.env`, remove the `# ` in front of these two lines (the setup script leaves them commented out; add them yourself if your `.env` is older) and fill them in:
   ```
   TELEGRAM_BOT_TOKEN=<token>
   TELEGRAM_CHAT_ID=<chat id>
   ```
   The bot only **sends** to you; it never reads commands, so nobody can control the system through Telegram. Never share the token.

**Start everything:**
```powershell
docker compose build
docker compose up -d
docker compose ps
docker compose exec ops python -m trading_system ops status
```
**Success looks like:** `migrate` shows `Exited (0)`; `db`, `freqtrade`, `ops` and `backup` show `running`; `ops status` prints JSON with `"alerts": "telegram"` (or `off` without Telegram). Checks marked `critical` explain what is blocking entries (for example no delisting cache until the first refresh, which runs at once on the first start).

**Keep it running on this PC (owner decision D-03: PC now, server later):**
- Docker Desktop → Settings → General → tick **Start Docker Desktop when you sign in to your computer**. All services have `restart: unless-stopped`, so they come back after a reboot or crash.
- Windows Settings → System → Power → **Screen and sleep**: set "When plugged in, put my device to sleep after" to **Never**. While the PC sleeps nothing runs: after waking you get one "resumed after N h" alert, overdue jobs run once, and entries stay blocked until market data is fresh again.
- Windows Update can restart the PC at night; set active hours, or accept that the stack comes back on its own after you sign in.

**Daily:** read the Telegram summary (or `reports\daily\YYYY-MM-DD.md`). Alerts arrive once when something fails, once when it recovers, and again every 6 hours while it stays failing.

**Drift pause (owner decision 2026-12-11).** After at least 10 dry-run trades, a VALIDATED strategy whose results are clearly below its backtest is **paused**: it opens no new trades, open trades keep their exits, and its status does not change. You get a critical alert. After you have looked at its trades, either clear the pause or suspend the strategy:
```powershell
docker compose exec ops python -m trading_system strategy clear-pause trend-pullback --reason "reviewed: losses explained by ..."
docker compose exec ops python -m trading_system strategy suspend trend-pullback --reason "drifted from backtest"
```
After a clear, the check starts over on trades closed after it: the strategy trades again and is paused again only if its next 10 trades are also clearly below the backtest. The 8-week dry-run clock (BACKTESTING_AND_VALIDATION.md) starts at a strategy's promotion and is shown in every daily report.

**Backups and restore.** `backups\` on this PC holds the newest 14 daily copies of each database: `ledger-*.dump` (PostgreSQL) and `freqtrade-*.sqlite`. Copy the folder to another disk or cloud drive now and then. To restore the ledger into an empty database (stop the bot first):
```powershell
docker compose stop freqtrade ops backup
docker compose exec db dropdb -U trading trading
docker compose exec db createdb -U trading trading
docker compose cp backups\ledger-YYYYMMDDTHHMMSSZ.dump db:/tmp/restore.dump
docker compose exec db pg_restore -U trading -d trading --no-owner /tmp/restore.dump
docker compose up -d
```
To restore Freqtrade's database: `docker compose stop freqtrade`, then `docker compose cp backups\freqtrade-YYYYMMDDTHHMMSSZ.sqlite freqtrade:/freqtrade/user_data/db/tradesv3.dryrun.sqlite`, then `docker compose up -d`.

**Moving to a server later.** Copy the repository, `.env` and the `backups` folder, restore as above and run `docker compose up -d`; nothing in the code changes. Before that, check that Binance's public data is reachable and allowed from the server's country (D-03).

## 9. Market data platform (Phase 9)

Phase 9 adds a research data store, a weekly point-in-time universe and live book capture. All of it is **research data**: it never changes the trading allowlist (`config/freqtrade/pairs.json`), the risk limits, a strategy status or `dry_run`. Nothing here uses an exchange key; it reads public data only (`data.binance.vision`, `data-api.binance.vision`, `wss://data-stream.binance.vision`).

| Service | What it does |
|---|---|
| `research` | every 6 hours: updates the checksum-verified archive (1h candles for every USDT symbol, 1m for pairs ever selected); every Monday at 04:00 UTC: selects that week's universe (it waits and retries until Sunday's archive file is in) and publishes `universe/current.json`. Alerts by Telegram if configured. |
| `capture` | the live book capture: per-minute `bookTicker` summaries and one 20-level depth snapshot a minute for the universe pairs (or the trading allowlist until a universe exists). |
| `ops` | mounts the `marketdata` volume read-only; its health checks report capture age, capture uptime and disk use. |

Everything is stored in the Docker volume `marketdata` (inside the containers: `/freqtrade/user_data/marketdata`), under a **50 GB budget** (owner-approved target in the spec; warning at 80%; writers refuse to write over budget). Reports go to `reports\` on this PC.

**Start (after a pull):**
```powershell
docker compose build
docker compose up -d
docker compose ps
```
**Success looks like:** `research` and `capture` show `running` (`capture` turns `healthy` after about 3 minutes).

**Keep the PC awake.** Capture only counts minutes while the PC is awake and Docker runs. A sleeping PC leaves holes: those minutes are missing (never filled in), and the 30-day uptime target of 99% (about 7 hours of gaps in 30 days) is missed. Use the sleep setting from section 8.

**1. First archive download (1h candles, all USDT symbols).** The `research` service does this by itself: its archive job runs as soon as the service starts and then every 6 hours. **Do not start a manual full sync while the `research` service is running**; just watch it:
```powershell
docker compose logs -f research
```
**Success looks like:** after the first pass (estimate, not measured: several hours for about 2,000 symbols, monthly files, a checksum for each) the log shows the archive job's summary, e.g. `... files ingested, 0 refused, 0 errors`. It is safe to stop and restart the service; files already stored are skipped. A file whose checksum is missing or wrong is never stored and raises a critical alert naming it; if it persists over several passes, send the alert. A "budget" alert means the 50 GB budget is reached: stop and tell Claude Code.

Only if you want a pass right now (the service between passes), run it by hand:
```powershell
docker compose exec research python -m trading_system research data sync --interval 1h
```
**Success looks like:** a JSON summary with `downloaded` (0 if everything is already stored), `skipped`, an empty `refused` list and empty `errors`. Only one research command may write to the store at a time: the store has a lock file (`.lock` in the market-data folder). If the service is syncing or selecting, the manual command prints `{"error": "busy: another research command holds ..."}`, exits 1 and changes nothing: wait for the service's pass and do not retry in a loop. While a manual command holds the lock, the service's jobs log "busy" and run again a minute later. For a long manual run, stop the service first (`docker compose stop research`, then `docker compose start research` afterwards; the `exec` command needs the container running, so use `docker compose run --rm research research data sync --interval 1h` while it is stopped).

**2. Check one stored month against the archive:**
```powershell
docker compose exec research python -m trading_system research data verify --interval 1h --period 2025-11 --symbols BTCUSDT
```
**Success looks like:** `"match": true` for every result (the file is downloaded again and compared with the stored sha256 in `manifest.jsonl`).

**3. Gap and quality report:**
```powershell
docker compose exec research python -m trading_system research data report --interval 1h --out /freqtrade/reports/data
```
**Success looks like:** `reports\data\data-report-1h.json` exists, with one entry per symbol listing its gaps (every gap is reported per pair, none hidden).

**4. Past universes (weekly, from 2023-01-02).** Needs step 1 finished first. Stored weeks are never changed; running it again skips them.
```powershell
docker compose exec research python -m trading_system research universe backfill --from 2023-01-02
docker compose exec research python -m trading_system research universe backfill --from 2023-01-02 --verify
```
**Success looks like:** the first prints ONE JSON summary and exits 0: `{"weeks": n, "first": "<week>", "last": "<week>", "sizes": {"<week>": <pairs>, ...}}`, with a `warning` ("no weeks in range") if nothing was in range; weeks already stored are kept and counted in the summary but not recomputed, and it stops before the current week (that one is selected live, step 5). `--verify` recomputes the stored weeks, rewrites nothing and prints `{"verified": n, "mismatches": []}`; it exits 0 when `mismatches` is empty and 1 if any week differs. A week for a pair whose data is not stored yet is reported, not guessed.

**5. This week's universe (live).** The `research` service does this by itself on Mondays; run it by hand to see the result now:
```powershell
docker compose exec research python -m trading_system research universe select
```
**Success looks like:** one JSON line and exit 0: `{"week": "<Monday>", "live": true, "selected": <number of pairs>, "sha256": "<64 hex>", "published": true, "report": ["reports/universe/<week>.md", "reports/universe/<week>.json"], "archive_stragglers": []}`. The two report files are `reports\universe\<week>.md` and `.json` on this PC: they list the pairs, the pairs in and out against last week, why each dropped pair failed and how many pairs failed each rule. `universe\current.json` in the market-data volume is published (capture picks it up). If the week is already stored it prints `{"week": ..., "sha256": ..., "status": "already selected"}` and exits 0 (a no-op; it only re-publishes `current.json` if that is stale). If Sunday's archive file is not ingested yet (or has no candle) for every candidate pair (pairs with candles in the last 7 days), it prints `{"error": "archive not ready: <n> of <m> candidate pairs have no ingested archive file for <Sunday>; run research data sync and retry", "missing": [...], "published": false}`, exits 1 and publishes nothing; wait for the service's next archive pass (or step 1), then run it again. More than 24 hours into the week, 95% of the candidates is enough: the missing ones are listed in `archive_stragglers` and in the report's notes. `busy` means the service is working on the store: wait and retry. `--as-of` (a past week) must be a Monday 00:00 UTC, e.g. `--as-of 2024-01-08T00:00:00+00:00`; anything else is refused before anything runs. It never publishes an empty universe.

**Fewer than 30 pairs is possible and is not an error (owner decision D-54: keep the cost rule, accept fewer pairs).** With the spec's cost rule (round trip at most 10% of the median stop distance) many pairs may fail, so the universe is smaller; it is never padded. The weekly report shows the per-rule counts.

**6. 1m candles for pairs ever selected** (after step 4; large, so it comes last):
```powershell
docker compose exec research python -m trading_system research data sync --interval 1m --universe-members
```
**Success looks like:** the same JSON summary as step 1. It refuses with "no universe members yet" if no universe is stored.

**7. Capture uptime** (30 days, the target is 99%):
```powershell
docker compose exec ops python -m trading_system ops capture-report --days 30
```
**Success looks like:** JSON with `"meets_target": true`. In the first weeks it is below target simply because capture has not run 30 days yet. `silent_pairs` lists pairs that sent no data for 10 minutes while others did (halted or delisted); they are left out of the minute check and flagged as a warning. A capture that has had no complete minute for 5 minutes is **critical** in `ops status`.

**Disk.** `docker compose exec ops python -m trading_system ops status` shows the `disk` check: a warning at 80% of the budget, critical at 100%. Depth snapshots older than 365 days are pruned.

**8. Check the macro calendar (once, acceptance item 6).** The 2023 to 2025 CPI, NFP and FOMC dates in `config/fundamentals/macro.yaml` (94 dates; 158 from 2023 to 2027) were checked against the official schedules during the build. Spot-check a few of them yourself against https://www.bls.gov/bls/archived_sched.htm and https://www.federalreserve.gov/monetarypolicy/fomchistorical2024.htm (change the year for 2023 and 2025); `starts_at` is the release time in UTC (08:30 ET for CPI and NFP, 14:00 ET for FOMC).
**Success looks like:** the dates you check match. If one does not, tell Claude Code (the file is generated by `scripts/build_macro_calendar.py`; do not edit it by hand).

**Limits to know.** Past universes use an estimated spread (Corwin-Schultz from daily candles), because real order-book history before capture does not exist; trading-halt and monitoring-tag history before capture is not available; capture speed at 30 pairs has not been measured on this PC (open question, check `docker stats capture` after a day).

## 10. Research engine (Phase 10)

Phase 10 adds the screener, a trial registry for every screened variant, the screener-vs-Freqtrade parity check (gate item 6) and a data-only hypothesis inbox. All of it is research: it places no order, uses no exchange key, and changes no risk limit, allowlist, strategy status, gate signature or `dry_run`. Screener and parity results are **not** evidence of profit. The gate is still unsigned (D-42), so nothing can be promoted.

`research` commands run only in the `research` container (its own image). These are the owner's acceptance steps; run them in order.

**Before you start** (all from earlier sections): the 1h archive is downloaded and the universe backfilled (§9 steps 1 and 4), the strategies' data is downloaded (§2), and `validate` has run at least once since Phase 8 (§3; it records the holdout anchor, without which the screener and parity refuse).

**1. Build both images and check the split.**
```powershell
docker compose build
docker compose up -d db migrate ops
docker compose run --rm --no-deps app research data report --interval 1h
```
**Success looks like:** the build ends without `ERROR`; the last command prints `{"error": "research commands run in the research image: ..."}` and exits with code 2 (`echo $LASTEXITCODE` shows `2`): the trading image holds no research code. CI's docker job should also be green for both images on amd64 and arm64 (not yet: GitHub Actions is blocked by billing as of 2026-12-21).

**2. Check the strategy statuses before the first start (D-59).**
```powershell
docker compose exec ops python -m trading_system strategy status
```
**Success looks like:** no strategy is `VALIDATED`. If any status is not `DRAFT`, stop and report it. Then start everything:
```powershell
docker compose up -d
docker compose ps
```
**Success looks like:** `research` shows `running` with an image whose name ends in `research`. Phase 10 changed the strategy code identity, so each strategy gets a new `DRAFT` row when the bot starts, and earlier `validate` reports no longer match: run §3 again before relying on a report.

**3. Screener speed.**
```powershell
docker compose exec research python -m trading_system research screen bench --variants 200 --jobs 4
```
**Success looks like:** one JSON line with `"variants_per_hour"` of at least 1000, `"variants": 81` (the default spec has 4 parameters, so 81 is its whole grid) and `"in_sample_end"` (note this date: it is the holdout start). Send the line back; the number goes into D-61 and `PROJECT_STATUS.md`. Below 1000: report it; the target is not changed. A benchmark records no trials.

**4. Parity for each strategy.** Replace `YYYYMMDD` with the `in_sample_end` date from step 3; `20230102` is the universe `history_from`.
```powershell
docker compose exec research python -m trading_system research parity --strategy trend-pullback --from 20230102 --to YYYYMMDD
docker compose exec research python -m trading_system research parity --strategy range-reversion --from 20230102 --to YYYYMMDD
docker compose exec research python -m trading_system research parity --strategy vol-breakout --from 20230102 --to YYYYMMDD
```
**Success looks like:** each prints one JSON line with `"passed": true` (at least 95% of trades match, expectancy difference below 0.05 R, at least 30 Freqtrade trades) and exits 0; the report is in `reports\parity\`. A failure (`"passed": false`, exit 1) is a result, not a fault to fix yourself: send the report file back. Refused entries of the risk engine count as mismatches (open question D-68). Duration and memory on real data have not been measured.

**5. Screen one library spec.**
```powershell
docker compose exec research python -m trading_system research screen run --spec /freqtrade/config/strategies/grammar/trend-pullback.json
```
**Success looks like:** one JSON line with `"family": "trigger=rsi_cross_up|filters=h4_uptrend"`, `"variants": 81`, `"reused": 0` and 81 `trial_ids`. Run it again: `"reused": 81` (no new trials). These trials count in the family's multiple-testing correction, which makes the gate stricter.

**6. The parity row in a validation report.** Run `validate` for one strategy as in §3 (without `--holdout`):
```powershell
docker compose run --rm -v "${PWD}\reports:/freqtrade/reports" --entrypoint python freqtrade -m trading_system validate --strategy trend-pullback --datadir /freqtrade/user_data/data/binance --end 20261211 --user-data-dir /freqtrade/user_data --config /freqtrade/config/freqtrade/config.json --out /freqtrade/reports/validation --jobs 4
```
(Use your own `--end`.) **Success looks like:** the report's gate table has a `parity` row with measured values from step 4 (not "not run"). Then try promotion:
```powershell
docker compose exec ops python -m trading_system strategy promote trend-pullback --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDDTHHMMSS.json --reason "phase 10 acceptance: expect refusal"
```
**Success looks like:** `"refused": [...]` including `gate not signed or not calibrated for the current risk settings` (D-42), with other reasons such as the `DRAFT` status and no holdout run. Nothing is promoted.

**7. The hypothesis inbox (owner steps).**
1. Create a new, separate repository for hypotheses that holds data only. Copy the content of `docs\research\inbox-template` into it. Only `.md` and `.json` files are allowed: no `.gitignore`, no licence file, no code. The template's example folder is screened like a real hypothesis and counted as trials; delete it if you do not want that.
2. Set `url` in `config\research\inbox.yaml` to the repository's `https://` address (without credentials), then rebuild, because `config\` is built into the image: `docker compose build` and `docker compose up -d`. Use only an `https://` address until D-66 is decided: the `research` service mounts no folder of your computer, so a local path would not exist inside the container. **Open question D-66:** a private repository cannot be pulled yet. Making it public, or how to give access, is your decision.
3. Create the weekly scheduled Claude Code session with the text of `docs\research\WEEKLY_RESEARCH_SESSION.md`. Results are not yet returned to it automatically (D-66).
4. Approve the inbox once, when you create it: the design (`docs\superpowers\specs\2026-12-12-autonomous-research-design.md`, section 7) exempts the inbox repository, and only it, from your per-commit approval because it can hold only `.md` and `.json` files. Tell Claude Code so it is recorded as your decision.

Then pull now (otherwise the service does it daily at 06:00 UTC) and check the checkout:
```powershell
docker compose exec research python -m trading_system research inbox pull
docker compose exec research python -m trading_system research inbox check /freqtrade/user_data/marketdata/inbox
```
**Success looks like:** `pull` prints JSON with `commit`, `accepted`, `rejected`, `duplicates`, the trial ids under `screened`, `"problems": []`, `"refused": null` and the result files, `reports\research\inbox-<date>.md` and `.json`; every accepted hypothesis there shows its sources and evidence label. `check` prints `"problems": []` and `"rejected": []`. With `url` still `null`, `pull` prints `{"status": "inbox not configured"}`. An `error` or a `refused` value names what is missing; nothing is screened, and the next pull retries.

**Test the rejection once:** commit a file ending in `.py` to the inbox repository and pull again. **Success looks like:** `pull` lists it under `problems`, exits 1, and nothing in that commit is screened. Then delete the file, commit, and pull once more.

## Safety notes

- The bot refuses to start if anything would allow real trading: `dry_run` off, exchange keys present, futures or margin, manual force-entry, more than one open trade, pairs outside the reviewed list, or the API open beyond this computer. This includes settings passed through `FREQTRADE__…` environment variables.
- Never put Binance API keys in `.env` or anywhere in this project.

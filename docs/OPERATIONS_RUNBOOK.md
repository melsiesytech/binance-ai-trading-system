# Operations Runbook — paper trading on your own computer (Windows)

**Scope:** Phases 2 to 8. Freqtrade runs in **dry-run (paper) mode only**, through `ConductorStrategy`, which opens a paper trade only for a strategy you have promoted and only after the risk engine approves it; until then it makes zero trades. No exchange keys are used or needed. Commands are for **PowerShell**, run from the project folder.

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

Run once per strategy. `--end` is the day **after** the last full day of your data: it means midnight UTC at the start of that date, and only candles before it are used. Example: data downloaded on 2026-12-11 ends mid-day on the 11th, so the last full day is the 10th and `--end` is `20261211`. The reports are written to the `reports\validation` folder in this project.

After every `git pull`, rebuild the image first so the commands below run the current code (this only builds; it starts nothing):
```powershell
docker compose build freqtrade
```

```powershell
mkdir reports\validation -Force
foreach ($s in "trend-pullback", "range-reversion", "vol-breakout") {
  docker compose run --rm --no-deps -v "${PWD}\reports:/freqtrade/user_data/reports" --entrypoint python freqtrade -m trading_system validate --strategy $s --datadir /freqtrade/user_data/data/binance --end 20261211 --user-data-dir /freqtrade/user_data --config /freqtrade/config/freqtrade/config.json --out /freqtrade/user_data/reports/validation --jobs 4
}
```
`--jobs 4` runs four of a strategy's backtests at once, one CPU core each; the results are the same for any value. Use about one less than the cores Docker can use (`docker run --rm alpine nproc`), and lower it if Docker runs out of memory (each backtest needs roughly 1 GB).
**Success looks like:** for each strategy, a line such as `{"paths": [...], "holdout": null, "gate_passed": false}`, and files `<strategy>-1.0.0-<date>.md` and `.json` plus `evidence.json` in `reports\validation`. **Send all files in that folder back.** Each strategy runs 10 to 14 backtests; with `--jobs` several run side by side.

- These are research backtests: the strategies are still DRAFT, so they may trade only here, never in dry-run. A good result is not evidence of future profit, and nothing is promoted automatically.
- Do **not** add `--holdout` yet. The most recent six months are kept back. The holdout guard (D-32) allows one look per strategy spec and at most 10 granted looks per overlapping window; a refused look is recorded and no backtest runs. We will decide together when to use it.
- Every backtest `validate` runs is recorded as a research trial in the ledger (needs the ledger reachable; section 7 shows the container form).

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
**Success looks like:** JSON with `reviewed_at` and any delisting or monitoring notices for your pairs. An `error` means the cache was not changed; entries stay blocked once it is a day old. Review `config/fundamentals/token-unlocks.yaml` weekly (add large unlocks for your coins and update `reviewed_at`); the bot reads that folder directly, no rebuild needed. Phase 7 will schedule the refresh. The macro calendar (`config/fundamentals/macro.yaml`) covers 2026-01-01 to 2027-12-31 and has no age limit; after 2027-12-31 every dry-run entry is blocked until you add 2028 dates to `scripts/build_macro_calendar.py` from the BLS and Federal Reserve schedules and run `uv run python scripts/build_macro_calendar.py`.

**Strategy status (owner only, a reason is always required).**

```powershell
docker compose exec ops python -m trading_system strategy status
docker compose exec ops python -m trading_system strategy mark-backtested trend-pullback --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDD.json --reason "report reviewed"
docker compose exec ops python -m trading_system strategy promote trend-pullback --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDD.json --reason "holdout passed"
docker compose exec ops python -m trading_system strategy suspend trend-pullback --reason "why"
```
These run inside the `ops` container, which reads the configuration built into the image. After you edit anything under `config\` other than `config\fundamentals\`, rebuild and restart first: `docker compose build` then `docker compose up -d`.
`promote` recomputes the evidence gate from the report's raw per-trade R and the trial registry (it does not trust the report's own verdict). It refuses when the gate (`config/intelligence/gate.yaml`) is not signed or not calibrated for the current risk settings, when the report is an old schema-1 report without per-trade R, when the report is for another version, config or code, or when any gate check fails. It prints every reason. `promotion.yaml` and `strategy thresholds-hash` no longer exist (D-31 is replaced by the gate, D-40).

**Evidence gate (owner only).** The gate must be calibrated and then signed by you before any strategy can be promoted (D-40, D-41). Status (verified fact, D-42): the calibration with the provisional values currently fails the power target, so the gate cannot be signed and promotion stays closed.

```powershell
docker compose exec ops python -m trading_system evidence import-legacy --reports /freqtrade/reports/validation
docker compose exec ops python -m trading_system evidence calibrate --out /freqtrade/reports/calibration
docker compose exec ops python -m trading_system evidence sign --result /freqtrade/reports/calibration/calibration-YYYYMMDDTHHMMSSZ.json
docker compose exec ops python -m trading_system evidence trials
```
- `import-legacy` registers reports made before Phase 8 as one trial each, and `holdout-log.jsonl` as holdout accesses. It prints `{"trials_added": n, "holdout_accesses_added": m}`.
- `calibrate` runs the null and power tests on the current `gate.yaml` (100 runs by default; `--runs` and `--seed` are optional). On a pass it writes `calibration_sha256`; the exit code is 0 only on a pass. It prints which targets failed.
- `sign` writes `approved_sha256`, only after a passing calibration for exactly the current thresholds and risk values. Signing authorises autonomous promotion under those thresholds. Editing any value in `gate.yaml` afterwards voids both the calibration and the signature.
- `trials` prints the selecting trials in the registry as JSON; `--family NAME` narrows it.
- Assumption (not tested here): `config/` is built into the image, so a hash line written inside the container is lost on rebuild. After `calibrate` or `sign`, copy the new hash line (`calibration_sha256` from the calibration report, `approved_sha256` as printed by `sign`) into `config\intelligence\gate.yaml` on the host and rebuild. Recorded as open question D-45.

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

## Safety notes

- The bot refuses to start if anything would allow real trading: `dry_run` off, exchange keys present, futures or margin, manual force-entry, more than one open trade, pairs outside the reviewed list, or the API open beyond this computer. This includes settings passed through `FREQTRADE__…` environment variables.
- Never put Binance API keys in `.env` or anywhere in this project.

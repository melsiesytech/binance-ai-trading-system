# Operations Runbook — paper trading on your own computer (Windows)

**Scope:** Phases 2 to 12. Freqtrade runs in **dry-run (paper) mode only**, through `ConductorStrategy`, which opens a paper trade only for a strategy in status `PAPER` (promoted by you or by the governance job, §11) and only after the risk engine approves it; until then it makes zero trades. No exchange keys are used or needed. Commands are for **PowerShell**, run from the project folder.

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
docker compose run --rm --no-deps freqtrade download-data --config /freqtrade/config/freqtrade/config.json --timeframes 1h --days 2200 --prepend
docker compose run --rm --no-deps freqtrade download-data --config /freqtrade/config/freqtrade/config.json --timeframes 1h --days 2200
```
**Success looks like:** one line per pair for each command, ending without errors. The data is kept in the Docker volume `ftdata`, not in the project folder. Only 1h candles are needed: the system builds 4h candles from them. 2200 days covers the 1000-candle warm-up, about 4.5 years of in-sample history and the 12-month holdout, which can end up to a quarter ago. That is what 600 in-sample trades need at about 133 trades a year (assumption, D-42); with less history the gate says `INSUFFICIENT`.

- **Why two commands (verified fact, Freqtrade 2026.11):** when a pair already has data, `download-data` only adds candles **after** the last one it has; it does not fetch older history and only logs "Requested start date ... earlier than local data start date". `--prepend` fetches the history **before** your first candle (and adds nothing newer); the second command then adds the newest candles. Both merge with the existing file and drop duplicates, so no candle you already have is deleted. On a first download the first command simply downloads everything. Never use `--erase` (it deletes the existing data).
- `--no-deps` keeps the database and the other services from starting for a data command.

Check what you have (first and last candle per pair and timeframe; `list-data` has no timeframe filter and lists every timeframe it finds):
```powershell
docker compose run --rm --no-deps freqtrade list-data --config /freqtrade/config/freqtrade/config.json --show-timerange
```
**Success looks like:** every pair's `1h` row starts at least 2200 days before today (a pair listed later starts at its listing).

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
4. Calibrate the gate, then sign it (§7). Promotion stays closed until this is done (D-42). The governance rules need their own signature (§11).
5. Only then `validate --holdout` for the strategy you want to promote. Promotion is by the governance job (§11), or by `strategy promote` once the strategy is `CONFIRMED` (§7).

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
- `INSUFFICIENT`: too little data to judge (fewer than 600 in-sample trades, fewer than 2 calendar weeks, or more than 5% of trades without R), or a strategy is already `PAPER` (or legacy `VALIDATED`) and the comparison with it is not built (the report's `gate_v2.reason` says so; D-44). This is not a pass.
- `ERROR`: the gate could not be evaluated. It is written into the report's `gate_v2` (with the error text) and the report files are still written, but the command then stops with an error instead of the JSON line. Send the output back.

**Errors the command can print instead (one JSON line, exit code 1):**
- `ledger unavailable: ...`: the database is not reachable. Check `docker compose ps` (`db` healthy, `migrate` `Exited (0)`) and that you did not use `--no-deps`.
- `holdout refused: spec ... already used the holdout ...; one access per spec`, `... already used data inside the holdout window`, `another version of ... already looked at this holdout window` (one look per strategy, D-97), or `... already has N granted accesses (max 10)`: only with `--holdout`. The refusal is recorded in the ledger and no backtest runs.
- `system comparison with PAPER strategies is not built (D-44)`: only with `--holdout`, while a strategy is `PAPER` or legacy `VALIDATED`. Nothing runs and no holdout look is spent (fail closed). Without `--holdout` the command runs and reports `INSUFFICIENT` instead.
- `data ends before the holdout window ends` or `not enough history before the holdout`: download more or newer data (§2).

- These are research backtests: the strategies are still DRAFT, so they may trade only here, never in dry-run. A good result is not evidence of future profit, and nothing is promoted automatically.
- Do **not** add `--holdout` until the gate is signed (workflow step 5; recommendation, because a look cannot be repeated). The most recent 12 months are kept back. The three baseline strategies already used part of that window, so the guard refuses their look for about six months (`already used data inside the holdout window`; D-42). The holdout guard (D-32) allows one look per strategy, whatever its version (D-97), and at most 10 granted looks per overlapping window; a refused look is recorded and no backtest runs. A granted look is requested only after the in-sample backtests have all finished, so a crash before then spends nothing. A look spends the holdout for that spec for good, and for its later versions until the window has rolled past it, so we decide together when to use it.
- Every backtest `validate` runs is recorded as a research trial in the ledger (table `research_trials`); only the base in-sample run counts as a selecting trial. Every holdout request, granted or refused, is a row in `holdout_accesses`.

## 4. Start paper trading (dry-run)

In dry-run only `PAPER` strategies may trade (and a legacy `VALIDATED` row, which counts as `PAPER`). All three are `DRAFT`, so the bot will make **no trades** until one is promoted, and today nothing can be (§11).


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
**Success looks like:** one line of JSON. A reason is required; a breaker reset is refused if the breaker is not tripped. The emergency stop is also the governance **kill switch** (`governance kill-switch`, §11): while it is on, nothing is promoted either. To stop new entries in the running bot right now, use **Stop buying** (`/stopentry`) in FreqUI; open trades keep their exits.

## 7. Fundamentals, promotion and evaluation (Phase 6)

**Fundamentals refresh (daily).** In dry-run, entries are blocked when the announcements cache is older than 24 hours, so refresh it once a day:

```powershell
docker compose exec freqtrade python -m trading_system fundamentals refresh --out /freqtrade/user_data/fundamentals/announcements.json --allowlist /freqtrade/config/freqtrade/pairs.json
```
**Success looks like:** JSON with `reviewed_at` and any delisting or monitoring notices for your pairs. An `error` means the cache was not changed; entries stay blocked once it is a day old. Review `config/fundamentals/token-unlocks.yaml` weekly (add large unlocks for your coins and update `reviewed_at`); the bot reads that folder directly, no rebuild needed. Phase 7 will schedule the refresh. The macro calendar (`config/fundamentals/macro.yaml`) covers 2023-01-01 to 2027-12-31 (Phase 9 extended it back to 2023) and has no age limit; after 2027-12-31 every dry-run entry is blocked until you add 2028 dates to `scripts/build_macro_calendar.py` from the BLS and Federal Reserve schedules and run `uv run python scripts/build_macro_calendar.py`.

**Strategy status (owner only, a reason is always required to change one).**

```powershell
docker compose exec ops python -m trading_system strategy status
docker compose exec ops python -m trading_system strategy promote trend-pullback --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDDTHHMMSS.json --reason "holdout passed"
docker compose exec ops python -m trading_system strategy suspend trend-pullback --reason "why"
docker compose exec ops python -m trading_system strategy retire trend-pullback --reason "why"
```
**Success looks like:** `status` prints each strategy with its `status`, `version` and `enabled`; the others print `{"strategy": ..., "version": ..., "status": ...}`, or `{"refused": [...]}` with every reason (exit 1).

- **Verified fact.** These run inside the `ops` container. It reads `config\intelligence\` from this computer (mounted read-only) and everything else from the configuration built into the image. After you edit anything under `config\` other than `config\fundamentals\`, rebuild and restart first: `docker compose build` then `docker compose up -d` (the `research` and `freqtrade` images still hold their own copy of `config\intelligence\`).
- **Verified fact.** `promote` works only on a `CONFIRMED` strategy. No command sets `SCREENED` or `CONFIRMED`: only the governance job does, and only while promotion is open (§11). It recomputes the evidence gate from the report's raw per-trade R, the trial registry and the newest parity check over the full pair allowlist (it does not trust the report's own verdict). It refuses when the gate (`config/intelligence/gate.yaml`) is not signed or not calibrated for the current risk settings, when the governance rules are not signed ("governance rules are not signed (governance sign)", §11), when the report was made for an earlier gate (before schema 3: run `validate` again), when the report is for another version, config or code, when there is no granted holdout look or no usable one-slot reference (computed by the current research engine over the current allowlist, §11), when another strategy is already `PAPER`, when the kill switch is on, or when any gate check fails. It prints every reason.
- **Verified fact (D-75, changed in the final review).** `promote` needs the governance signature too, like every move into `PAPER`: without signed rules an unsigned edit could loosen the suspension rules for the strategy you promote.
- **Verified fact.** `suspend` and `retire` are the same forced demotion as `governance demote` (§11); an error prints `{"error": "not written: <type>"}` (exit 1). `retire` is permanent for that spec. The manual step to `BACKTESTED` of earlier versions no longer exists, and `promotion.yaml` and `strategy thresholds-hash` were removed in Phase 8 (D-31 is replaced by the gate, D-40).

**Evidence gate (owner only).** The gate must be calibrated and then signed by you before any strategy can be promoted (D-40, D-41). Status (verified fact): calibrated and signed by the owner on 2026-12-23 (seed 0, 1,000 runs: 10 / 0 / 14 false passes, 850 real edges passed). Do these steps again only after a threshold or a risk value changes. To sign everything, follow §11, which includes steps 2 to 4 in the order the rulebook needs. Run them in this order; the stack must be up (§8). Steps 2 to 4 write `gate.yaml`, so they run in a one-off `app` container with `config\intelligence\`, `docs\` and `reports\` mounted read-write (D-84). Do not use `ops` for them, also not one-off with `-v`: its own read-only mount of the rules wins on Docker Desktop for Windows, and `evidence calibrate` then fails with a read-only error after its 7-minute run.

1. **Import earlier runs, once, before the first `validate`** (needs the ledger):
   ```powershell
   docker compose exec ops python -m trading_system evidence import-legacy --reports /freqtrade/reports/validation
   ```
   It registers every pre-Phase-8 report in that folder as one trial, and `holdout-log.jsonl` in the same folder as granted holdout accesses. It prints `{"trials_added": n, "holdout_accesses_added": m}`; running it again adds nothing. Then run `validate` (§3) for each strategy.
2. **Calibrate** (does not need the ledger):
   ```powershell
   docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" -v "${PWD}\reports:/freqtrade/reports" app evidence calibrate --out /freqtrade/reports/evidence
   ```
   It runs the null and power tests on your `config\intelligence\gate.yaml` (1,000 runs per scenario by default, about 7 minutes in the build environment; `--seed` is optional, and fewer `--runs` never pass) and writes `calibration-YYYYMMDDTHHMMSSZ.json` and `.md` into `reports\evidence` (also on a failure). It prints which targets failed; the exit code is 0 only on a pass.
3. **Check the calibration line.** **Success looks like:** `"passed": true`, and `config\intelligence\gate.yaml` on this computer now has `calibration_sha256: <value from the report>`. If it prints `"passed": false`, no line is written: do not try other seeds until one passes; send the report to Claude Code.
4. **Sign** (owner only). Precondition: the `calibration_sha256` line from step 2 is in place, for the current thresholds and risk values:
   ```powershell
   docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" -v "${PWD}\reports:/freqtrade/reports" app evidence sign --result /freqtrade/reports/evidence/calibration-YYYYMMDDTHHMMSSZ.json
   ```
   It refuses, with every reason, unless that line matches the current thresholds and risk values and the result passed. **Success looks like:** `{"approved_sha256": "<value>"}`, and the same value in `gate.yaml`. Signing authorises autonomous promotion under these thresholds.
5. **Rebuild**, so that the `research` and `freqtrade` images see the signed file: `docker compose build` and `docker compose up -d`. Then tell Claude Code so that the change to `gate.yaml` is committed. Editing any value in `gate.yaml` afterwards, however small, voids both the calibration and the signature (the two hash lines are not part of what is hashed).
6. **Holdout look, then promotion** (below): `validate --holdout` (§3 command with `--holdout` added; one look per strategy), then promotion (§11, or `strategy promote` once `CONFIRMED`).

`evidence trials` prints the selecting trials in the registry as JSON; `--family NAME` (a family or a strategy key) narrows it:
```powershell
docker compose exec ops python -m trading_system evidence trials
```
- **Verified fact (owner's PC, 2026-12-23):** with the same `-v` mount, `config\intelligence` was read-only in a one-off `ops` container and writable in a one-off `app` container, which has no mounts of its own. The hash lines and the rulebook were written to the files on this computer through `app` (D-84, which answers D-45 for `gate.yaml` and `governance.yaml`).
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
| `ops` | health checks every 5 minutes, Telegram alerts, the daily delisting refresh (00:30 UTC), the Freqtrade database backup (01:00 UTC), the daily report (06:00 Cairo time) and the governance job (hourly, §11) |
| `backup` | the ledger backup (01:00 UTC) into the `backups` folder |
| `dashboard` | the page with trades, profit and loss: http://127.0.0.1:8090 (§13) |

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

**Governance replaced the drift pause (verified fact).** The Phase 7 drift pause (D-39) and its clear command no longer exist. The hourly governance job suspends a `PAPER` strategy whose dry-run results are clearly below its one-slot simulation (§11): it opens no new trades, open trades keep their exits, and you get a critical alert. To stop a strategy yourself, use `governance demote` (§11). The 8-week dry-run clock (BACKTESTING_AND_VALIDATION.md) starts at a strategy's promotion and is shown in every daily report.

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
**Success looks like:** an `archive_listing_started` line at once, then an `archive_sync_started` line (it can take a few minutes on a slow connection; after `archive_listing_failed` the service tries again by itself after 30 minutes), then an `archive_sync_progress` line about once a minute while files arrive, with `symbols_done` of `symbols`, `downloaded` and `files_per_minute`, and `archive_sync_finished` at the end of the pass. The first pass is 732 symbols and about 39,300 files (listed on 2026-12-23), up to 8 at once; divide what is left by `files_per_minute` for the time it needs. It is safe to stop and restart the service; files already stored are skipped. A file whose checksum is missing or wrong is never stored and raises a critical alert naming it; if it persists over several passes, send the alert. A "budget" alert means the 50 GB budget is reached: stop and tell Claude Code.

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
**Success looks like:** `reports\data\data-report-1h.json` exists, with one entry per symbol listing its gaps (every gap is reported per pair, none hidden) and its `odd_candles` (candles an exchange outage left odd, and whether each was kept or left out).

**4. Past universes (weekly, from 2023-01-02).** Needs step 1 finished first. Check first that the newest `archive_sync_finished` line shows `symbols_done` equal to `symbols`, `errors` 0 and `refused` 0: a coin that is missing now would be missing from the stored weeks for good. Refused files of a coin listed less than a year before the last week do not matter, because the listing-age rule leaves it out anyway (on 2026-12-24: 60 refused files of two coins with Chinese names, listed in 2026). Stored weeks are never changed; running it again skips them.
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

**Fewer than 30 pairs is possible and is not an error.** A week has fewer when fewer pairs pass the volume, age and data-quality rules; it is never padded. There is no cost rule since D-99 (owner decision 2026-12-24); the weekly report still shows each pair's cost. If every week in the `backfill` summary shows 0 pairs, something is wrong: stop and tell Claude Code.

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
**Success looks like:** no strategy is `PAPER` or `VALIDATED`. If any status is not `DRAFT`, stop and report it. Then start everything:
```powershell
docker compose up -d
docker compose ps
```
**Success looks like:** `research` shows `running` with an image whose name ends in `research`. Phase 10 changed the strategy code identity, so each strategy gets a new `DRAFT` row when the bot starts, and earlier `validate` reports no longer match: run §3 again before relying on a report.

**3. Screener speed.**
```powershell
docker compose exec research python -m trading_system research screen bench --variants 200 --jobs 4
```
With about 4 GB of memory for Docker use `--jobs 1`: every extra job holds its own copy of the candles (measured on synthetic data: 0.7 GB for 30 coins and 1.5 GB for 90 with one job).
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
**Success looks like:** `"refused": [...]` with reasons such as `status is DRAFT; only CONFIRMED can be promoted`, no holdout run and no one-slot reference. Nothing is promoted.

**7. The hypothesis inbox (owner steps).**
1. If it does not exist yet, create the **private** repository `melsiesytech/trading-research-inbox` on GitHub, ticking "Add a README file" (the runner needs a `main` branch to exist). Copy the content of `docs\research\inbox-template` into it. Only `.md` and `.json` files are allowed: no `.gitignore`, no licence file, no code. The template's example folder is screened like a real hypothesis and counted as trials; delete it if you do not want that.
2. Create the token (owner decision D-66): GitHub > Settings > Developer settings > Personal access tokens > **Fine-grained tokens** > Generate new token. Repository access: **Only select repositories** > `melsiesytech/trading-research-inbox`. Repository permissions: **Contents: Read and write**, nothing else (Metadata: read-only is added by GitHub on its own). Pick an expiry you will remember to renew. Copy the token once.
3. Open `.env` in the project folder (run `scripts\init_env.ps1` first if `INBOX_GITHUB_TOKEN=` is missing; it adds the line empty and never fills it) and paste the token after `INBOX_GITHUB_TOKEN=`, with no quotes or spaces. Never paste it anywhere else: not in `inbox.yaml`, not in the URL, not into a chat. Only the `research` container gets it.
4. `config\research\inbox.yaml` already holds the URL and `token_env: INBOX_GITHUB_TOKEN`. Rebuild (config is built into the image) and restart research: `docker compose build research` then `docker compose up -d research`.
5. Check the inbox job: `docker compose logs --tail 200 research | Select-String inbox`. **Success looks like:** a line with the inbox job and `commit <12 hex>: N accepted, ...`. `INBOX_GITHUB_TOKEN is empty or not set` means step 3 did not reach the container (save `.env`, then `docker compose up -d research` again); `git clone failed (exit 128)` usually means the token lacks access to the repository or has expired. After a pass, the repository has a `results/` folder with `library.md`, `library.json` and `inbox-<date>.md|json`, committed by `trading-system research runner`.
6. Create the weekly scheduled Claude Code session with the text of `docs\research\WEEKLY_RESEARCH_SESSION.md`. It reads `results/library.json` and the per-pass reports from the inbox repository.
7. Approve the inbox once, when you create it: the design (`docs\superpowers\specs\2026-12-12-autonomous-research-design.md`, section 7) exempts the inbox repository, and only it, from your per-commit approval because it can hold only `.md` and `.json` files. Tell Claude Code so it is recorded as your decision.

Then pull now (otherwise the service does it daily at 06:00 UTC) and check the checkout:
```powershell
docker compose exec research python -m trading_system research inbox pull
docker compose exec research python -m trading_system research inbox check /freqtrade/user_data/marketdata/inbox
```
**Success looks like:** `pull` prints JSON with `commit`, `accepted`, `rejected`, `duplicates`, the trial ids under `screened`, `"problems": []`, `"refused": null`, the result files, `reports\research\inbox-<date>.md` and `.json`, `"results_pushed"` (the commit that put them under `results/`, or `null` when the repository already held them) and `"push_error": null`; every accepted hypothesis there shows its sources and evidence label. `check` prints `"problems": []` and `"rejected": []`. With `url` set to `null`, `pull` prints `{"status": "inbox not configured"}`; with the token not set it prints an `error` naming `INBOX_GITHUB_TOKEN` and exits 1. A `push_error` (exit 1) leaves everything screened and recorded; the next run pushes again. An `error` or a `refused` value names what is missing; nothing is screened, and the next pull retries.

**Test the rejection once:** commit a file ending in `.py` to the inbox repository and pull again. **Success looks like:** `pull` lists it under `problems`, exits 1, and nothing in that commit is screened. Then delete the file, commit, and pull once more.

## 11. Governance (Phase 11)

Governance changes strategy statuses by written rules: `DRAFT` → `SCREENED` → `CONFIRMED` → `PAPER`, plus `SUSPENDED` and `RETIRED`. There is no live status. The rules are in `config\intelligence\governance.yaml` and explained in `docs\GOVERNANCE_RULEBOOK.md`. It never creates, sizes or approves a trade and never changes a risk limit, the allowlist or `dry_run`.

**Signed by the owner on 2026-12-23 (verified fact).** Both the gate and the governance rules are signed, and `governance status` showed `"frozen": []`: the hourly job may now move strategies forward by the rules, up to `PAPER` (paper trading only). `strategy status` shows where each strategy stands. The suspension rule was redesigned (owner decision 2026-12-22, D-82: a CUSUM shortfall tally, see below) and its replay passes as the owner decided it is judged: on the mean over 100 replays (D-82). The bot makes no trades until a strategy reaches `PAPER`.

**Before the upgrade (owner decision 2026-12-22, D-85: suspension and retirement may run while the rules are unsigned; promotion stays frozen).** Run `strategy status` first. Because they run unsigned, a legacy `VALIDATED` row (treated as `PAPER`) would be suspended, and a legacy `SUSPENDED` row could be retired, by the first hourly run after the upgrade. With every strategy `DRAFT` (as shipped) nothing changes. If any other status shows, tell Claude Code before you start the new `ops` service.

**The hourly job (verified fact, code and tests).** The `ops` service runs it every 60 minutes, for each registry strategy and for every strategy whose newest ledger row is `PAPER`, legacy `VALIDATED` or `SUSPENDED` (also when it left the registry, or when the registry cannot be read: then the alert `governance.registry`):
1. A `PAPER` strategy is suspended if a suspension rule fires. This works signed or unsigned, and with the kill switch on. A strategy with no evidence (for example one no longer in the registry) is suspended. The expectancy rule (owner decision 2026-12-22, D-82; values provisional) keeps a running tally of how far the dry-run trades since the strategy entered `PAPER` fall short of break-even (a loss adds to it, a win takes off, it never goes below zero) and suspends from 20 trades once the tally is above 15.5 times the standard deviation of the strategy's one-slot reference trades (about 23 R for a typical reference). The highest tally since trade 20 counts: if the tally crossed the line and later wins brought it back down before the hourly job ran, the strategy is still suspended. A plain losing streak is stopped first by the risk engine's 5% drawdown breaker (about 21 losses of 1 R at 0.25% risk per trade; assumption, D-82); this rule is the slower guard against an edge that has faded. A reference with fewer than 30 trades, or with no spread, suspends (`suspend.no_reference`).
2. A `SUSPENDED` strategy is retired after 2 suspensions or 90 days, also when you forced the suspension.
3. Only when nothing freezes promotion, and only for registry strategies, at most one forward step per strategy: `DRAFT` → `SCREENED` (from its `validate` trial: at least 30 trades and expectancy above 0 R), `SCREENED` → `CONFIRMED` (a passing parity check over the full allowlist, §10 step 4), `CONFIRMED` → `PAPER` (the evidence gate on the newest first-use holdout report in `reports\validation`), or `SUSPENDED` → `PAPER` (a forward test at the gate's current stress multipliers, and a one-slot reference of the current research engine over the current allowlist).

Promotion is frozen unless: the governance rules are readable and signed (file and ledger), the gate thresholds are unchanged since that signature, the gate is signed and calibrated for the current risk values, and the kill switch is off. Your own `strategy promote` needs the same (§7). At most one strategy is `PAPER` at a time (D-44, D-75).

**Evidence from the `research` service (verified fact).** Its daily job (07:00 UTC) records the one-slot reference for a `CONFIRMED`, `PAPER` or `SUSPENDED` strategy that has none of the current engine over the current allowlist, records a parity check over the full allowlist for a `SCREENED` strategy that has none, re-runs parity for a `PAPER` strategy when the in-sample period has moved (about once a quarter), and runs the forward test of a `SUSPENDED` strategy every 7 days. To record a reference by hand (needs the archive, §9, and the holdout anchor from `validate`):
```powershell
docker compose exec research python -m trading_system research governance reference --strategy trend-pullback
```
**Success looks like:** `{"kind": "one_slot_reference", "spec_hash": ..., "trades": n, "evidence_id": ...}` with at least 30 trades (governance.yaml `suspension.min_reference_trades`; without usable governance rules the command refuses). `{"refused": ...}` names the reason, for example missing or stale data (BTC/USDT with no gap over a day, and every allowlisted pair, are required); nothing is recorded. `research governance forward --strategy NAME` does the same for the forward test of a `SUSPENDED` strategy.

**Look (changes nothing).**
```powershell
docker compose exec ops python -m trading_system governance status
docker compose exec ops python -m trading_system governance library
docker compose exec ops python -m trading_system governance replay --out /freqtrade/reports/governance
```
**Success looks like:**
- `status`: one JSON line with `rules_sha256`, `signed`, `snapshot_unusable`, `frozen` (every reason promotion is closed; empty means open), `kill_switch` and `gate_signed`. Since 2026-12-23 `signed` and `gate_signed` are `true` and `frozen` is empty.
- `library`: a JSON list with one entry per strategy that has a ledger row: status, latest trial, parity, gate verdict, reference, dry-run results and notes. The daily report shows the same library, whether promotion is frozen and the day's status changes.
- `replay`: `"passed": true` and exit 0, with `reports\governance\replay-*.json` and `.md`. It runs the averaged replay the rules are judged on (owner decision D-82): 100 replays, seeds 0 to 99. Today (verified fact, CUSUM rule) it prints `"passed": true` with `"mean_detections": 81.46`, `"mean_false_suspensions": 9.42` and `"seeds_passing": 43`, and exits 0. `--seed N` runs one replay of that seed only, for diagnosis (seed 0: 82 detections, 10 false suspensions); it is not what signing uses.

**One pass now (may change statuses, exactly as the hourly job does).**
```powershell
docker compose exec ops python -m trading_system governance run-once
```
**Success looks like:** JSON with `transitions` (today empty), `frozen`, `notes` and `alerts`; exit 0.

**Owner stop commands (work signed or unsigned; a reason is required).**
```powershell
docker compose exec ops python -m trading_system governance kill-switch on --reason "why you stopped it"
docker compose exec ops python -m trading_system governance kill-switch off --reason "why it is safe again"
docker compose exec ops python -m trading_system governance demote trend-pullback --to SUSPENDED --reason "why"
docker compose exec ops python -m trading_system governance demote trend-pullback --to RETIRED --reason "why"
docker compose exec ops python -m trading_system governance release trend-pullback --reason "why the rules may take it back"
```
**Success looks like:**
- `kill-switch`: `{"event": "risk.emergency_stop.set" (or "...cleared"), "at": ...}`. It is the same emergency stop as §6: no new entries within one candle, and no promotion.
- `demote`: `{"strategy": ..., "version": ..., "status": "SUSPENDED" or "RETIRED"}`. A strategy you suspended is **never reinstated automatically** until you `release` it, also if the job was about to reinstate it (the write checks your hold again). On a strategy the rules already suspended, `demote --to SUSPENDED` records your hold without a new status row, and the output adds `"held": "governance.forced"`. Your suspension counts toward retirement. `RETIRED` is permanent for that spec, even if the same code returns.
- `release`: `{"event": "governance.released", "at": ...}`. Reinstatement then still needs the forward test and open promotion. It is refused unless the strategy is held by you.

**Alerts (verified fact).** A suspension or retirement is a critical alert; a promotion or reinstatement is an info alert. Lasting problems are alerted once, repeated every 6 hours and followed by a "resolved" note: `governance.rules` (rules unusable), `governance.registry` (the strategy files cannot be read: only `PAPER` and `SUSPENDED` strategies are judged, nothing moves forward) and `governance.check.<strategy>` (a suspension or retirement could not be written or checked).
- `suspend.no_reference`: record the reference (command above). Reinstatement also needs a usable reference.
- `suspend.rules_unusable`: `governance.yaml` cannot be read and there are no signed rules to fall back on, or the last signed rules are unusable and the file is not signed (for example rules signed before 12.1, the D-82 redesign: under governance code 11.0 or 12.0). Every `PAPER` strategy is suspended, and none is retired or reinstated until the rules are fixed (and, after a signature, signed again).

### The signing path (owner only, in this order)

**It can be completed since the decisions D-42, D-82 and D-92:** steps 1 and 2 and the adoption calibration (§12 step 3) pass in the build environment. Do not work around a failing step. The stack must be up (§8). Commands that write rule files or the rulebook run one-off in the `app` service with `config\intelligence\`, `docs\` and `reports\` mounted read-write (D-84; not `ops`, see §7).

1. **Calibrate the gate** (§7 step 2):
   ```powershell
   docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" -v "${PWD}\reports:/freqtrade/reports" app evidence calibrate --out /freqtrade/reports/evidence
   ```
   **Success looks like:** `"passed": true` and a `calibration-...json` in `reports\evidence`. It takes about 7 minutes or more.
2. **Replay the suspension and retirement rules:** the `governance replay` command above. **Success looks like:** `"passed": true`, exit 0. Today: `"passed": true` (D-82, mean over 100 replays).
3. **Generate the rulebook** (replace `<file>` with the calibration file name from step 1):
   ```powershell
   docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" -v "${PWD}\reports:/freqtrade/reports" app governance rulebook --out /freqtrade/docs/GOVERNANCE_RULEBOOK.md --calibration /freqtrade/reports/evidence/<file>.json
   ```
   **Success looks like:** JSON with `"evidence_complete": true` and `gate_calibration`, `governance_replay` and `model_adoption_calibration` all `"passing"`. The command also succeeds with incomplete evidence, so check these values.
4. **Read `docs\GOVERNANCE_RULEBOOK.md`.** **Success looks like:** you agree with every rule and value, and the Evidence section shows no missing or failing item.
5. **Sign the governance rules:**
   ```powershell
   docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" -v "${PWD}\reports:/freqtrade/reports" app governance sign --rulebook /freqtrade/docs/GOVERNANCE_RULEBOOK.md --calibration /freqtrade/reports/evidence/<file>.json
   ```
   **Success looks like:** `{"approved_sha256": "<value>"}`; `governance.yaml` holds that value and a `governance.signed` event is in the ledger. `{"refused": [...]}` (rulebook not current, or evidence incomplete or failing) leaves the file unchanged.
6. **Sign the gate, if not done** (§7 step 4):
   ```powershell
   docker compose run --rm -v "${PWD}\config\intelligence:/freqtrade/config/intelligence" -v "${PWD}\docs:/freqtrade/docs" -v "${PWD}\reports:/freqtrade/reports" app evidence sign --result /freqtrade/reports/evidence/<file>.json
   ```
   **Success looks like:** `{"approved_sha256": "<value>"}`, and `governance status` shows `"frozen": []`.

Afterwards: copy the calibration file to `docs\evidence\` (`reports\` is not in the repository, and the rulebook check needs the file), then `docker compose build` and `docker compose up -d`, and tell Claude Code so that the signed files and the rulebook are committed. Changing any value in `governance.yaml` or any gate threshold freezes promotion until you sign again (suspension and retirement keep running).

To check at any time that the committed rulebook matches the rule files (without `--calibration` it matches only a rulebook generated without it):
```powershell
docker compose run --rm -v "${PWD}\docs:/freqtrade/docs:ro" ops governance rulebook --out /freqtrade/docs/GOVERNANCE_RULEBOOK.md --check
```
After signing, the committed rulebook was generated with the calibration file, so check it with the same file, kept in `docs\evidence\` (now `calibration-20261223T100549Z.json`):
```powershell
docker compose run --rm -v "${PWD}\docs:/freqtrade/docs:ro" ops governance rulebook --out /freqtrade/docs/GOVERNANCE_RULEBOOK.md --check --calibration /freqtrade/docs/evidence/<file>.json
```
**Success looks like:** `"current": true`, exit 0.

## 12. Regime and models (Phase 12)

Phase 12 adds a volatility label beside the trend label (`LOW_VOLATILITY` / `HIGH_VOLATILITY`), per-cell evidence for ranking, and a model track whose only use is to **veto** a candidate trade in dry-run. Nothing here places or sizes an order, changes a risk limit, the allowlist or `dry_run`, or shows that anything is profitable.

**Dormant today (verified fact, code and tests).** The rules (§11) and the gate are signed since 2026-12-23, but until a strategy is `PAPER` nothing trades, so the filter and the regime cells do nothing. Retiring is the exception: it runs signed or unsigned.

**Upgrade first.** Do the `strategy status` check of §11, then:
```powershell
docker compose build
docker compose up -d
docker compose ps
```
**Success looks like:** `migrate` shows `Exited (0)` (it applies migration 0009); `freqtrade`, `ops` and `research` show `running`. Compose creates a new volume, `models`: only `research` writes it; `freqtrade` and `ops` mount it read-only (assumption: not run here, no Docker daemon). Governance code 12.1 voids any signature made before it, under 11.0 or 12.0 (verified fact: none exists).

**1. Do the regime labels separate anything?** Run it in the `research` container. That container has no downloaded Freqtrade data of its own (verified fact from `docker-compose.yml`: it mounts no `ftdata`), so download it there first; public data, no keys. The files are lost when the container is recreated.
```powershell
docker compose exec research freqtrade download-data --config /freqtrade/config/freqtrade/config.json --userdir /freqtrade/user_data --timeframes 1h --days 2200
docker compose exec research python -m trading_system evaluate regime --datadir /freqtrade/user_data/data/binance
```
**Success looks like:** the download ends without errors, and the second command prints `{"report": "reports/evaluation/regime-....json"}`. The file holds `by_label` and `separation` for the trend labels and the same under `volatility`. It changes nothing. (Assumption: not run here.)

**2. See the regime cells a promotion would store.** Use a `validate` report written since Phase 12 (§3):
```powershell
docker compose exec ops python -m trading_system evidence cells --report /freqtrade/reports/validation/trend-pullback-1.0.0-YYYYMMDDTHHMMSS.json
```
**Success looks like:** one JSON line with `cells` (trend, volatility, trades, mean R, p-values, `group` and `lower_bound_r`), `alpha` and `tested`. It reads no ledger and changes nothing. A report from before Phase 12 prints `{"error": "report has no regime cells ..."}` (exit 1): run `validate` again. Promotion refuses such a report.

**3. Calibrate the model adoption test** (synthetic trades; changes nothing):
```powershell
docker compose exec ops python -m trading_system governance adoption-calibration --out /freqtrade/reports/governance
```
**Success looks like:** `"passed": true` and exit 0, with a report in `reports\governance\`. Expected (verified fact, measured): `"null_adoptions": 1` (target at most 5) and `"power_adoptions": 93` (target at least 80); D-92.

**4. Train one model ladder** (needs the archive and universe of §9, and the holdout anchor from `validate`, §3):
```powershell
docker compose exec research python -m trading_system research models train --strategy trend-pullback
```
**Success looks like:** `{"ladder_id": ..., "trades": n, "folds": 4, "models": {"linear": "linear-filter-trend-pullback@1.0.0", "gbt": "gbt-filter-trend-pullback@1.0.0"}}`, exit 0. The models are `RESEARCH`; training changes no status. `{"refused": ...}` (exit 1) names the reason, for example fewer than 100 trades with model inputs, or a ladder already recorded for this in-sample window (one per window; do not look for a way round it). The range always ends at the current in-sample end, so the holdout is never read.

The `research` service also does this by itself every day at 08:00 UTC, but only for `CONFIRMED`, `PAPER` or `VALIDATED` strategies without a ladder for the current window: today none, so it records nothing. The settings it uses (`config\research\models.yaml`, `governance.yaml`) are those built into the image.

**5. Look, and retire (owner).**
```powershell
docker compose exec ops python -m trading_system governance models
docker compose exec ops python -m trading_system governance model-retire --name gbt-filter-trend-pullback --version 1.0.0 --reason "why"
```
**Success looks like:** `models` prints a JSON list with `name`, `version`, `rung`, `strategy`, `spec8`, `status`, `adopted` and `raised_folds` (changes nothing). `model-retire` prints `{"retired": "gbt-filter-trend-pullback@1.0.0"}`, or `{"refused": [...]}` (exit 1). It works signed or unsigned. Replacing an `ACTIVE` model is only done this way: retire it, and a `VALIDATED` successor may be activated by a later hourly run. A newer ladder retires a `VALIDATED` model that waited behind an `ACTIVE` one.

**What happens by itself once everything is signed (verified fact, code and tests).** The hourly governance job (§11) moves a model at most one step per run: `RESEARCH` → `CANDIDATE` (the adoption test, recomputed) → `VALIDATED` (artefact verified) → `ACTIVE` (strategy `PAPER`, no other active filter). It retires every model of a strategy that is retired, missing or revised; an `ACTIVE` model whose strategy is no longer live or whose artefact is bad; and a model that is not `ACTIVE` when a newer ladder supersedes it (an `ACTIVE` model is replaced only by your `model-retire`). Retirement runs signed or unsigned. While promotion is frozen it adds one note, `models: N held while frozen: ...`.

**When an active model fails.** If an `ACTIVE` model's artefact is missing or altered, or one of its inputs is missing, the bot makes **no entry** for that strategy (not a rules-only entry). The daily report counts this under "blocked (model failed)", and the next governance run retires a model with a bad artefact with a critical alert; after that the rules alone decide again. If this happens, check `reports\daily\` and `governance models`.

**Optional check (D-93).** To see whether the trading image ships scikit-learn as a Freqtrade dependency:
```powershell
docker compose run --rm --no-deps --entrypoint python freqtrade -c "import importlib.util; print(importlib.util.find_spec('sklearn') is not None)"
```
**Success looks like:** `True` or `False`; send the line back. Either is acceptable: this system's code never imports it.

## 13. Dashboard

Open **http://127.0.0.1:8090** in your browser. It works on this computer only, needs no login and cannot trade or change anything. It starts with the Docker stack, so it comes back after a restart without the Claude app.

**First start** (after updating the code):
```powershell
docker compose build dashboard
docker compose up -d --no-deps dashboard
```
`--no-deps` leaves every other service, and a running download, alone.

**What it shows:**
- **Historical:** simulated trades on past prices. A run appears by itself after `replay` (below), `validate` (§3) or a screen of a new idea (§10). Trade sizes of a screened idea are worked out for the page, because the screener has no wallet and does not run the risk engine; the page says so.
- **Paper:** the dry-run bot's own trades. Empty until a strategy is promoted.
- **Live:** always empty. Live trading is not built.

**Replay the past again**, for the whole bot and for each strategy alone (needs the data of §2 and one earlier `validate`; it runs four backtests one after another, so not while a large download or another backtest runs):
```powershell
docker compose run --rm -v "${PWD}\reports:/freqtrade/reports" --entrypoint python freqtrade -m trading_system replay --datadir /freqtrade/user_data/data/binance
```
**Success looks like:** one JSON line per run with `trades` and `net`; the runs are on the page within a minute. `--strategy trend-pullback` runs one strategy, `--from` and `--to` (YYYYMMDD) choose the days. It stops where the holdout window starts and refuses to go past it. It registers no trial and is not evidence for the gate.

**If the page does not open:** `docker compose ps dashboard`, then `docker compose logs dashboard`. A red bar on the page names a source that could not be read.

The run files are in `reports\runs`. Deleting one only removes it from the page.

## Safety notes

- The bot refuses to start if anything would allow real trading: `dry_run` off, exchange keys present, futures or margin, manual force-entry, more than one open trade, pairs outside the reviewed list, or the API open beyond this computer. This includes settings passed through `FREQTRADE__…` environment variables.
- Never put Binance API keys in `.env` or anywhere in this project.

# Operations Runbook — paper trading on your own computer (Windows)

**Scope:** Phase 2. Freqtrade runs in **dry-run (paper) mode only**, with the empty `ConductorStrategy`, which never opens a trade. No exchange keys are used or needed. Commands are for **PowerShell**, run from the project folder.

If a step does not show the "Success looks like" result, stop and send the output back in the project thread.

## 1. One-time setup

1. Install **Docker Desktop** for Windows (it sets up WSL 2 if needed) and start it. Install **Git for Windows**.
2. Get the code (the repository is private, so sign in to GitHub when asked):
   ```powershell
   git clone https://github.com/melsiesytech/binance-ai-trading-system.git
   cd binance-ai-trading-system
   ```
3. Create your local settings file and open it:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   Change every `change-me` value. The FreqUI password must be at least 16 characters, and `FREQTRADE__API_SERVER__JWT_SECRET_KEY` at least 32 random characters; the bot refuses to start with the placeholders. Never share or commit `.env`.
4. Build the image:
   ```powershell
   docker compose build freqtrade
   ```
   **Success looks like:** the build ends without `ERROR`.

## 2. Download market data

```powershell
docker compose run --rm freqtrade download-data --config /freqtrade/config/freqtrade/config.json --timeframes 1h --days 1100
```
**Success looks like:** one line per pair, ending without errors. The data is kept in the Docker volume `ftdata`, not in the project folder. Only 1h candles are needed: the system builds 4h candles from them. 1100 days covers the 1000-candle warm-up, about two years of in-sample history and the six-month holdout.

Check the data quality:
```powershell
docker compose run --rm --entrypoint python freqtrade -m trading_system data-quality --datadir /freqtrade/user_data/data/binance --timeframe 1h --allowlist /freqtrade/config/freqtrade/pairs.json
```
**Success looks like:** `"all_ok": true`, with all 8 pairs listed (a pair without data shows `UNAVAILABLE`). Send the output back either way.

## 3. Validate each strategy (research backtests)

Run once per strategy. Replace `20261210` with the last full day of your downloaded data. The reports are written to the `reports\validation` folder in this project.

```powershell
mkdir reports\validation -Force
foreach ($s in "trend-pullback", "range-reversion", "vol-breakout") {
  docker compose run --rm -v "${PWD}\reports:/freqtrade/user_data/reports" --entrypoint python freqtrade -m trading_system validate --strategy $s --datadir /freqtrade/user_data/data/binance --end 20261210 --user-data-dir /freqtrade/user_data --config /freqtrade/config/freqtrade/config.json --out /freqtrade/user_data/reports/validation
}
```
**Success looks like:** for each strategy, a line such as `{"paths": [...], "holdout": null, "gate_passed": false}`, and files `<strategy>-1.0.0-<date>.md` and `.json` plus `evidence.json` in `reports\validation`. **Send all files in that folder back.** Each run takes several minutes (about ten backtests).

- These are research backtests: the strategies are still DRAFT, so they may trade only here, never in dry-run. A good result is not evidence of future profit, and nothing is promoted automatically.
- Do **not** add `--holdout` yet. The most recent six months are kept back and can be used only once per strategy version; we will decide together when to use them (D-32).

## 4. Start paper trading (dry-run)

In dry-run only VALIDATED strategies may trade. All three are DRAFT, so the bot will make **no trades** until you approve a promotion.


```powershell
docker compose up -d freqtrade
docker compose logs --tail 50 freqtrade
```
**Success looks like:** the log contains `Dry run is enabled` and `Using resolved strategy ConductorStrategy`, and no `Refusing to start` line. If you see `Refusing to start Freqtrade`, a safety check stopped it; send the line back.

Open **http://127.0.0.1:8080** in your browser and log in with the username and password from `.env`. It is reachable only from this computer. If the page says the UI is not installed, run `docker compose exec freqtrade freqtrade install-ui` and reload.

## 5. Stop

```powershell
docker compose down
```
Your downloaded data and the paper-trading database stay in Docker volumes. `docker compose down -v` deletes them.

## 6. Emergency stop and breaker (owner commands)

Today the bot never enters a trade, so these do not change what it does yet; from Phase 5 every entry checks them. They need the project database (`DATABASE_URL` in `.env`, created with `uv run alembic upgrade head`).

```powershell
uv run python -m trading_system risk status
uv run python -m trading_system risk emergency-stop on --reason "why you stopped it"
uv run python -m trading_system risk emergency-stop off --reason "why it is safe again"
uv run python -m trading_system risk breaker-reset --reason "what you reviewed"
```
**Success looks like:** one line of JSON. A reason is required; a breaker reset is refused if the breaker is not tripped. To stop new entries in the running bot right now, use **Stop buying** (`/stopentry`) in FreqUI; open trades keep their exits.

## Safety notes

- The bot refuses to start if anything would allow real trading: `dry_run` off, exchange keys present, futures or margin, manual force-entry, more than one open trade, pairs outside the reviewed list, or the API open beyond this computer. This includes settings passed through `FREQTRADE__…` environment variables.
- Never put Binance API keys in `.env` or anywhere in this project.

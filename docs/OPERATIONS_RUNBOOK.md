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
docker compose run --rm freqtrade download-data --config /freqtrade/config/freqtrade/config.json --timeframes 5m 1h 4h 1d --days 730
```
**Success looks like:** one line per pair and timeframe, ending without errors. The data is kept in the Docker volume `ftdata`, not in the project folder.

Check the data quality:
```powershell
docker compose run --rm --entrypoint python freqtrade -m trading_system data-quality --datadir /freqtrade/user_data/data/binance --timeframe 1h --allowlist /freqtrade/config/freqtrade/pairs.json
```
**Success looks like:** `"all_ok": true`, with all 8 pairs listed (a pair without data shows `UNAVAILABLE`). Send the output back either way.

## 3. Backtest (expect zero trades)

```powershell
docker compose run --rm freqtrade backtesting --config /freqtrade/config/freqtrade/config.json --strategy ConductorStrategy --timerange 20250101-20251201 --export none
```
**Success looks like:** a results table with **0 trades**. This is correct: no strategy proposes trades yet (Phase 5), so the risk engine approves nothing and every entry is refused.

## 4. Start paper trading (dry-run)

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

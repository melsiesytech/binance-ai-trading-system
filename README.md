# Binance AI Trading System

A private, modular AI-assisted **Binance Spot** trading system for the owner's own use. [Freqtrade](https://www.freqtrade.io/) (2026.11) is the trading framework; this project adds the intelligence (market regime, strategy selection, opportunity ranking, portfolio sizing) and an independent deterministic risk engine. Goal: slow, steady, capital-preserving growth. No profit is promised.

## Current operating boundary
- Current mode: development, historical backtesting and paper trading only.
- Live trading: disabled and not implemented.
- Spot only; no Futures, Margin, leverage, borrowing, copy trading or withdrawals.
- AI may rank/select validated strategies, but deterministic risk controls govern every simulated or future order.
- No profitability or win-rate guarantees.

## Project principles
1. Protect capital before seeking returns.
2. Separate strategy intelligence from execution authority.
3. Keep exchange credentials out of source control.
4. Make every signal, decision, simulated order and risk rejection auditable.
5. Run the eventual service independently of Claude Code; Claude Code is a development tool, not the production runtime.
6. Do not enable live trading until legal eligibility, Binance account eligibility, security review, testing and explicit owner approval are documented.

## Start here
- [Project status](docs/PROJECT_STATUS.md)
- [Repository audit (Phase 0)](docs/REPOSITORY_AUDIT_REPORT.md)
- [ADR-0001: Freqtrade integration model](docs/ARCHITECTURE_DECISION_RECORDS/ADR-0001-freqtrade-integration-model.md)
- [Freqtrade integration assessment](docs/FREQTRADE_INTEGRATION_ASSESSMENT.md)
- [Technology stack](docs/TECHNOLOGY_STACK.md)
- [AI intelligence](docs/AI_INTELLIGENCE_SPECIFICATION.md) · [Strategy engine](docs/STRATEGY_ENGINE_SPECIFICATION.md) · [Market data](docs/MARKET_DATA_SPECIFICATION.md) · [Portfolio](docs/PORTFOLIO_MANAGEMENT_SPECIFICATION.md) · [Backtesting and validation](docs/BACKTESTING_AND_VALIDATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Binance integration audit](docs/BINANCE_INTEGRATION_AUDIT.md)
- [Security specification](docs/SECURITY_SPECIFICATION.md)
- [Risk management specification](docs/RISK_MANAGEMENT_SPECIFICATION.md)
- [Implementation roadmap](docs/IMPLEMENTATION_ROADMAP.md)
- [Open decisions](docs/OPEN_TECHNICAL_DECISIONS.md)
- [Changelog](docs/CHANGELOG.md)
- [Operations runbook (paper trading on your computer)](docs/OPERATIONS_RUNBOOK.md)
- [First Claude Code task](docs/CLAUDE_CODE_FIRST_TASK.md)

## Setup (development)
Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --extra research     # install locked dependencies (tests need the research extra)
sh scripts/init_env.sh       # creates .env with random secrets; never commit .env
uv run pytest                # tests
uv run ruff check . && uv run mypy
uv run alembic upgrade head  # create/upgrade the database from DATABASE_URL
uv run python -m trading_system health
```

Dashboard (trades, profit and loss; read-only): http://127.0.0.1:8090 while the Docker stack runs, runbook §13.

With Docker (everything bound to 127.0.0.1): run `sh scripts/init_env.sh` (Windows: `scripts\init_env.ps1`, see `docs/OPERATIONS_RUNBOOK.md`), then check with `docker compose config --quiet`. Compose builds the containers' `DATABASE_URL` from `POSTGRES_APP_PASSWORD`.

**Safety flags (implemented, tested):** a flag that is missing defaults to its safe value (`paper` / `false`). A flag that is present must be exactly `false`, `False`, `FALSE` or `0` (and `TRADING_MODE` exactly `paper`); any other value, including `true`, `no`, an empty value, stray spaces, or two spellings of the same flag that disagree, makes the app refuse to start. This applies to the process environment and to `.env`, with the process environment taking precedence.

## Non-negotiable safety defaults
```env
TRADING_MODE=paper
LIVE_TRADING_ENABLED=false
LIVE_EXECUTION_IMPLEMENTED=false
ALLOW_WITHDRAWALS=false
ALLOW_MARGIN=false
ALLOW_FUTURES=false
```

These defaults are enforced in code (`src/trading_system/config/safety.py`) and covered by tests. Freqtrade's own configuration is **not yet** checked; see the implementation status in [Project status](docs/PROJECT_STATUS.md).

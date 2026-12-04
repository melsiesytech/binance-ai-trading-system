# Binance AI Trading System

A private, modular AI-assisted **Binance Spot** trading research and execution platform.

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
- [Architecture](docs/ARCHITECTURE.md)
- [Binance integration audit](docs/BINANCE_INTEGRATION_AUDIT.md)
- [Security specification](docs/SECURITY_SPECIFICATION.md)
- [Risk management specification](docs/RISK_MANAGEMENT_SPECIFICATION.md)
- [Implementation roadmap](docs/IMPLEMENTATION_ROADMAP.md)
- [Open decisions](docs/OPEN_TECHNICAL_DECISIONS.md)
- [First Claude Code task](docs/CLAUDE_CODE_FIRST_TASK.md)

## Non-negotiable safety defaults
```env
TRADING_MODE=paper
LIVE_TRADING_ENABLED=false
LIVE_EXECUTION_IMPLEMENTED=false
ALLOW_WITHDRAWALS=false
ALLOW_MARGIN=false
ALLOW_FUTURES=false
```

These defaults must be enforced in code and tests, not merely documented.

# CLAUDE.md — project rules

Personal Binance **Spot** trading system. Freqtrade is the framework; our package `trading_system` owns the intelligence and the deterministic risk engine. Architecture: `docs/ARCHITECTURE.md`, `docs/ARCHITECTURE_DECISION_RECORDS/`.

## Never
- Enable or implement live trading, use or request exchange API keys, or set `dry_run` false.
- Add Futures, Margin, leverage, borrowing, transfers or withdrawals.
- Let any model, strategy or LLM output reach an order without passing the risk engine.
- Change a risk limit or an owner decision without explicit owner approval, or a strategy's status other than under the owner-signed rule set or by explicit owner command.
- Claim a strategy is profitable without validation evidence.
- Commit or push without explicit owner approval.
- Modify or fork Freqtrade; only `trading_system.integrations.freqtrade` and `user_data/strategies/` may import it.

## Always
- Read the relevant spec in `docs/` before changing a component; update it and `docs/CHANGELOG.md` with the change.
- Fail closed: errors, stale data or uncertain state → no new entry.
- Write tests with the code; a component is done only when its acceptance tests pass.
- Label statements in docs as owner decision, verified fact, recommendation, assumption or open question.
- Record unresolved choices in `docs/OPEN_TECHNICAL_DECISIONS.md`.

## Owner decisions so far
ADR-0001 option A · one open trade at a time · paper wallet 100 USDT · goal: slow, steady, capital-preserving growth · promotion happens only under the owner-signed evidence gate (`config/intelligence/gate.yaml`, D-40 to D-42); signed by the owner on 2026-12-23.

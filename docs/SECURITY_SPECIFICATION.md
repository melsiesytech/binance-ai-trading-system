# Security Specification

## Current phase
No production credentials are required or permitted for foundation work. Use public market data and local simulation.

## Secret handling
- Never commit API keys, secrets, access tokens, seed phrases, passwords or account identifiers.
- Use environment variables or a dedicated secret manager for local development and deployment.
- Keep `.env` files ignored by Git; commit only a sanitized `.env.example`.
- Redact secrets from logs, exceptions, screenshots and issue reports.
- Rotate any credential accidentally exposed and remove it from repository history where necessary.

## Permission boundaries
- No withdrawal permission, ever.
- No Futures, Margin, borrowing or transfer permission.
- Start with public/read-only data.
- Any future API credential must be restricted by IP where supported, least-privilege scoped, separately managed and approved by the owner.
- Do not share credentials with Claude Code, prompts, source files or third-party services.

## Application controls
- Authentication for operator interfaces.
- Role-based access and auditable administrative changes.
- Strong configuration validation and safe defaults.
- Rate limiting, dependency pinning, vulnerability scanning and secure update process.
- Encrypt sensitive data at rest and in transit.
- Back up the ledger and configuration securely.

## Operational controls
- Emergency stop blocks all new orders.
- Fail closed on stale data, uncertain balances, service faults or risk-engine failure.
- Every decision and state transition is timestamped and auditable.
- Separate development, test and production environments.

## Freqtrade-specific boundaries (added 2026-12-11, see ADR-0001)
- `dry_run: true`, empty `exchange.key` / `exchange.secret`; a startup check refuses to run if keys are present or `dry_run` is false.
- `trading_mode: spot`, `margin_mode` unset; a config test fails if `futures` or `margin` appears.
- `force_entry_enable: false`, so no REST/Telegram path bypasses `confirm_trade_entry`.
- Freqtrade REST API and FreqUI bound to `127.0.0.1`; remote access only through SSH tunnel or VPN, with a strong JWT secret and password from the environment.
- `ConductorStrategy` wraps every call into our package and fails closed, because Freqtrade's callback wrapper fails open.
- Emergency stop: a flag checked by the risk engine on every proposal, plus Freqtrade `/stopentry`. Exits and stop-losses keep working.

## Threat model (summary)
| Threat | Control |
|---|---|
| Leaked exchange key | None held in this phase; future keys trade-only, no withdrawal, IP-restricted, stored outside the repo. |
| Bug or model output bypasses risk | Single entry path through `confirm_trade_entry`; fail-closed wrappers; tests that inject exceptions and malformed proposals. |
| Exposed control API | Localhost binding; auth; no public ports in docker-compose. |
| Malicious dependency | Pinned lockfile, `pip-audit` in CI, official Freqtrade image by exact tag. |
| Untrusted strategy code from the internet | Not imported; strategies are written and reviewed in this repo. |
| LLM prompt injection via market commentary | LLM output is never on a trading path and never edits config. |

## Legal gate
Unchanged: live activity is blocked on decisions D-09 and D-10.

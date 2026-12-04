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

# Open Technical Decisions

Track each item with owner, evidence, decision and date. Do not silently assume answers.

| ID | Decision | Current position | Status |
|---|---|---|---|
| D-01 | Backend language | Python preferred | Confirm after repo audit |
| D-02 | Database | Relational store preferred | Open |
| D-03 | Deployment target | Persistent managed service / VPS to assess | Open |
| D-04 | Dashboard | Web dashboard likely | Open |
| D-05 | Market data source | Binance public endpoints initially | Verify limits and data quality |
| D-06 | Strategy set | Start with transparent baseline strategies | Open |
| D-07 | AI model/provider | Keep provider-agnostic interface | Open |
| D-08 | Alerting | Select after operational requirements | Open |
| D-09 | Egypt legal eligibility | Must obtain qualified written advice | Blocking for live activity |
| D-10 | Binance account eligibility | User-specific status unknown | Blocking for live activity |
| D-11 | Execution model | MCP is confirmation-gated; unattended path not approved | Open; no live implementation |
| D-12 | Risk limits | Simulation defaults documented | Require backtest calibration and owner review |

## Decision rule
Claude Code may recommend options with trade-offs. It must not turn a recommendation into an owner-approved decision without explicit confirmation.

# Binance Integration Audit

## Integration options

### Binance Agent OS / MCP
Official endpoint documented by Binance:
`https://agent.binance.com/mcp/agentic`

Claude Code setup documented by Binance:
```bash
claude mcp add binance-mcp-server --transport http https://agent.binance.com/mcp/agentic
```

The official documentation describes an isolated Agentic sub-account and scoped capabilities. It also documents user confirmation for each trade, cancellation and transfer. Therefore, this MCP flow should be treated as a supervised interface, not an unattended execution engine. Do not attempt to bypass its confirmation requirements.

### Binance Spot API
The Spot REST/WebSocket APIs are a distinct integration path. The existence of trade endpoints or API-key permissions does not establish that this user is legally eligible to trade or that automated execution is permitted for their account and jurisdiction.

## Current decision
- Use public market data for research and backtesting.
- Keep MCP integration optional and supervised.
- Do not request production API keys or enable trade/transfer scopes during foundation work.
- Do not implement live order submission in the current phase.
- Evaluate testnet and paper simulation separately; testnet success is not evidence of real-world profitability or legal eligibility.

## Official references
- Binance Agent OS: https://www.binance.com/en/agent-os
- Binance Agentic MCP documentation: https://developers.binance.com/en/docs/agent-native/mcp-server/agentic
- Binance Spot API documentation: https://developers.binance.com/docs/binance-spot-api-docs
- Binance Spot API repository: https://github.com/binance/binance-spot-api-docs
- Binance Spot Testnet documentation: https://github.com/binance/binance-spot-api-docs/tree/master/testnet

Re-check official documentation before implementation because endpoints, eligibility and product behavior can change.

# Repository Audit Report — Phase 0

**Date:** 2026-12-11 · **Branch:** `main` (only branch) · **Working tree before audit:** clean.

## Inspected
`README.md`, `.gitignore`, `config/.env.example`, and all eight files in `docs/`. Git history: 11 commits, all titled "chore: add safe project foundation". No code, tests, CI or dependency files.

Commands: `git clone`, `git log --oneline --all`, `git branch -a`, `git status`; `pip download freqtrade==2026.11` (source inspection only, not installed); PyPI metadata query; official Freqtrade docs (FreqAI, strategy callbacks, backtesting).

## Findings
| # | Finding | Action |
|---|---|---|
| 1 | Docs predate the Freqtrade decision and specify a home-built backtester and paper execution engine. | Architecture rewritten; Freqtrade provides both. |
| 2 | Safety defaults are documented but not enforced anywhere (no code). | Backlog item 2: enforce in config validation + tests. |
| 3 | `.env.example` lives in `config/`; the master brief expects it at the root. | Move in Phase 1. |
| 4 | `.gitignore` ignores `data/` and `logs/` entirely, so `.gitkeep` files can't be committed. | Adjust in Phase 1 (`data/*` + `!data/.gitkeep`). |
| 5 | Commit history has 11 identical messages; no content concern found. | None. |
| 6 | Risk spec max concurrent positions = 2 conflicts with the owner's one-trade decision. | Updated to 1 (owner decision). |
| 7 | Freqtrade callback wrapper fails open; not anticipated by existing docs. | ADR-0001 safeguards. |
| 8 | This development sandbox cannot reach `api.binance.com`. | Phase 2 connectivity runs on owner's machine or host. |

## Unchanged and still valid
Binance integration audit (MCP is confirmation-gated; public data only), security principles, legal gate, first-task prohibitions.

## Acceptance checklist
- [x] Repository inspected · [x] Docs reconciled · [x] Freqtrade version and compatibility · [x] FreqAI assessed · [x] Dynamic selection investigated · [x] Alternatives compared · [x] Architecture documented · [x] Stack documented · [x] Structure defined · [x] Core data models identified · [x] Risk engine architecture · [x] Security boundaries · [x] Testing strategy · [x] Backlog · [x] Decision register
- [x] No live trading code · [x] No credentials requested or used · [x] No commits or pushes

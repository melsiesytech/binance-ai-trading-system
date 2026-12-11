# Open Technical Decisions

Track each item with owner, evidence, decision and date. Claude Code may recommend; only the owner turns a recommendation into a decision.

| ID | Decision | Current position | Status |
|---|---|---|---|
| D-01 | Backend language | Python 3.12 (Freqtrade requires ≥ 3.12) | Recommended |
| D-02 | Database | PostgreSQL runtime, SQLite for tests; could start SQLite-only | Recommended, open |
| D-03 | Deployment target | Phase 2: owner's Windows computer with Docker Desktop (owner decision 2026-12-11). 24/7 host for Phase 7 still open | Decided for Phase 2 |
| D-04 | Dashboard | FreqUI for now; read-only ledger API later | Recommended |
| D-05 | Market data source | Binance public endpoints via Freqtrade/ccxt | Recommended; verify limits in Phase 2 |
| D-06 | Strategy set | Three long-only baselines (`docs/STRATEGY_BASELINES.md`) as research candidates; implemented in Phase 5 as DRAFT | **Owner decision 2026-12-11: accepted** ("Ok, proceed"); research only until validated |
| D-07 | AI model/provider | Rule-based regime first; ML only if walk-forward beats it; LLM for reports only | Recommended |
| D-08 | Alerting | Freqtrade Telegram bot (localhost-controlled) | Recommended, open |
| D-09 | Egypt legal eligibility | Qualified written advice required | **Blocking for live** |
| D-10 | Binance account eligibility | Unknown | **Blocking for live** |
| D-11 | Execution model | ADR-0001 option A, dry-run only | **Decided by owner 2026-12-11** |
| D-12 | Risk limits | Provisional values kept; max concurrent positions = 1 decided by owner. Open: 25% per-asset cap leaves 75% idle with one slot; 0.25% risk rejects stops ≳ 4.8% at 100 USDT | Open; calibrate in Phase 5. Phase 4 implements these values unchanged; new keys (spread, slippage, fee, cooldown, grace) added as provisional |
| D-13 | Paper wallet size | 100 USDT | **Decided by owner 2026-12-11** |
| D-14 | Holding period / timeframes | Hours–days; 1h decisions, 4h/1d context | Owner delegated; Claude Code call |
| D-15 | Pair allowlist | Proposed: BTC, ETH, BNB, SOL, XRP, ADA, LINK, AVAX against USDT (`config/freqtrade/pairs.json`) | Proposed in Phase 2; owner may change |
| D-16 | Promotion gate thresholds | See backtesting doc | Open; owner to approve |
| D-18 | Fundamental analysis | **Owner decision 2026-12-11: must be included.** Design: block-only flags first, scored input only after walk-forward validation. **Owner decision 2026-12-11 (Phase 6): free sources plus curated files** (macro calendar and unlocks in `config/fundamentals/`, Binance announcements cache without keys) | Decided |
| D-19 | Freqtrade env overrides (`FREQTRADE__DRY_RUN`, `FREQTRADE__EXCHANGE__KEY`…) | Phase 2 startup guard must check Freqtrade's merged config, not only our env flags | Implemented in Phase 2 (guard runs on Freqtrade's merged config in a launcher before `freqtrade trade` starts, and again in the strategy constructor) |
| D-20 | Missing safety flags | Default to the safe value; present flags must be exactly false-like (Claude Code call after owner review; owner may require explicit flags instead) | Decided by Claude Code; owner may override |
| D-21 | Runtime Python | 3.14 (from Freqtrade 2026.11 image); CI tests 3.12–3.14 | Recommended |
| D-22 | Ledger mutability | Append-only, enforced by database triggers; state changes are new rows (Phase 3, Claude Code call). Limit (verified fact): a role that owns the tables can drop or disable the triggers, so the guarantee holds against application code, not against a database owner | Implemented |
| D-25 | Correlated-exposure threshold | 0.8 as a provisional constant in `risk/engine.py` (Phase 4, Claude Code call); correlation source added in Phase 6 (D-35), and it cannot bind while max positions = 1. Make it a config key with owner approval before it can bind | Open |
| D-26 | Slippage limit | 0.1% approved by the owner on 2026-12-11 as a provisional value; calibrate with dry-run fills (Phase 5/7) | Decided (provisional) |
| D-27 | Drawdown breaker reset | Verified fact (Phase 4 tests): a reset while equity is still ≥ 5% below its peak trips again on the next proposal, because nothing re-baselines the peak; with no trading, equity cannot recover, so the breaker is effectively a permanent halt. Options: (a) the reset records a new peak baseline; (b) the reset allows one proposal; (c) keep the permanent halt. Current behaviour = (c) | **Owner decision 2026-12-11: option (a)**, "reset sets a new peak". Implemented in Phase 5: the reset stores the newest snapshot's equity as `peak_baseline`; it is refused when there is no snapshot |
| D-28 | Regime thresholds | `config/intelligence/regime.yaml`: min confidence 0.6, trend ADX ≥ 25, range ADX < 20, full EMA separation 2%, stress \|z\| ≥ 3 (BTC) or ≥ 4 (own pair), min 24h quote volume 5M USDT (Claude Code call, Phase 5) | Provisional; calibrate with validation evidence |
| D-29 | Research market assumptions | Backtests use bid/ask = close ∓ 0.02% and slippage 0.05% per side (`config/intelligence/research.yaml`); dry-run uses the live ticker | Provisional (assumption) |
| D-30 | Ranking formula details | `liquidity_factor` = 24h quote volume ÷ (2 × the regime minimum), capped at 1; `cost_penalty` = round-trip cost (0.3%) ÷ stop distance, in R; evidence shrunk by n ÷ (n + 30); outside research, no evidence ⇒ no trade, and a tie for first ⇒ no trade (Claude Code calls, Phase 5) | Provisional |
| D-31 | Promotion gate thresholds | PF > 1.2 stressed, max DD < 5%, ≥ 50 trades, ≥ 2 positive windows, no trade > 25% of net profit — shown in every report as "provisional, owner to approve". Phase 6: kept in `config/intelligence/promotion.yaml` with `approved_sha256: null`; `strategy promote` refuses until the owner sets it to the hash of the thresholds they approve (`strategy thresholds-hash`), and again whenever a threshold changes | **Owner decision needed** before any promotion |
| D-32 | Holdout use | The last six months are used once per strategy version; `validate --holdout` logs it and later runs are labelled in-sample | **Owner decision needed**: when to use it |
| D-33 | Fundamentals thresholds | Macro window 2 h before to 2 h after CPI, FOMC and NFP; unlock ≥ 1% of circulating supply within 7 days; delisting or monitoring notice blocks from `known_at`; max age 90 days (macro calendar), 7 days (unlocks), 24 h (announcements); UNKNOWN blocks every category (`config/fundamentals/policy.yaml`; Claude Code calls, Phase 6). Block-only, so they cannot add risk | Provisional; owner may change |
| D-34 | Announcements source | Assumption: Binance's public announcement list (`bapi/composite/v1/public/cms/article/list/query`, catalog 161) stays readable without keys; the official delist-schedule endpoint needs an API key and is not used. Titles only; futures, margin and other products are ignored. A shape change raises and the cache ages into UNKNOWN | Open: owner verifies on their computer |
| D-35 | Correlation input | Pearson correlation of 1h log returns over 720 candles; fewer than 240 shared candles, a missing frame or a flat series → 1.0 (fail closed); computed against every allowlisted pair per proposal (Claude Code call, Phase 6) | Provisional |
| D-36 | Promotion evidence and holdout gate | `promote` requires the in-sample gate and, on the first holdout use, stressed PF > 1.2, stressed max DD < 5%, expectancy > 0 and holdout evidence; min trades, positive windows and trade share apply in-sample only; dry-run uses only the evidence stored with the promotion (Claude Code calls, Phase 6) | Provisional; part of D-31 |
| D-37 | Macro calendar coverage | 2026-01-01 to 2027-12-31 from official BLS and Federal Reserve pages (read 2026-12-11); `known_at` = release − 30 days; 2024–2025 left out (2025 shutdown revisions); FOMC 2027 dates are tentative per the Fed | Extend yearly |
| D-24 | Database roles for the ledger | Recommendation: a migration/owner role and a separate application role with only INSERT and SELECT on ledger tables, so the running system cannot disable triggers. Needed before Phase 7 continuous operation | Open |
| D-23 | Decimal storage | `NUMERIC(38,18)` on PostgreSQL, exact text on SQLite (SQLite NUMERIC is a float) | Implemented; revisit if SQLite becomes the runtime DB (D-02) |
| D-17 | Freqtrade upgrade policy | Exact pin; deliberate upgrades behind contract tests | Recommended |

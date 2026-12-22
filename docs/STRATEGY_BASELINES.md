# Baseline Strategy Specifications (Phase 5 research candidates)

**Status:** Proposed 2026-12-11 by Claude Code; **accepted by the owner on 2026-12-11** ("Ok, proceed"; D-06) and implemented in Phase 5 as DRAFT strategies (`config/strategies/*.yaml`, `trading_system.strategies`). All three are `DRAFT`. None is approved, validated or expected to be profitable; they exist to exercise the pipeline and produce the first validation evidence. Statements are labelled: **[recommendation]**, **[assumption]**, **[fact]** (verified), **[open]**.

## Rules common to all three

- Long-only Binance Spot, 1h decision candles, pairs from the reviewed allowlist (D-15). **[owner decision: spot only; D-14 delegated timeframes]**
- A signal is computed on a **closed** candle only; the entry is at the next candle's open. No indicator uses a later candle. **[recommendation]**
- The strategy proposes an entry price and a stop price. It never sizes, never reads the wallet and never places orders: the risk engine sizes and approves (`docs/RISK_MANAGEMENT_SPECIFICATION.md`). **[fact: Phase 4 design]**
- **Tradeable stop:** if `(entry − stop) ÷ entry > 4.5%`, the strategy emits no signal. At 100 USDT with a 0.25% risk budget, larger stops size below the ~5 USDT minimum and would be rejected anyway. **[fact: spec table; 4.5% is a recommendation leaving margin]**
- Stops are placed in Freqtrade (`custom_stoploss`) and are never blocked by the risk engine. Every trade also has a time stop. No averaging down, no adding to a position, no martingale. **[owner rule]**
- Exit decisions come only from the strategy that opened the trade (`enter_tag`). **[spec]**
- Costs assumed in research: 0.1% fee per side, 0.05% slippage per side plus half the spread (`docs/BACKTESTING_AND_VALIDATION.md`). **[assumption, to calibrate with dry-run fills]**
- Each parameter has an allowed range for the sensitivity test (±20% must not collapse results). Tuning happens on in-sample data only; the most recent 12 months (D-42) stay locked as holdout. **[spec]**

## 1. Trend pullback (`trend-pullback`)

**Idea:** in an established uptrend, buy a short-term dip when momentum turns back up. **[recommendation]**

| Item | Rule |
|---|---|
| Regime | `TREND_UP` only |
| Context (4h) | EMA(50) > EMA(200) and 4h close > EMA(50) |
| Entry (1h) | RSI(14) on the previous candle < `rsi_dip` and RSI(14) now ≥ `rsi_dip` (turned up) |
| Stop | entry − `atr_mult` × ATR(14, 1h) |
| Target | entry + `target_r` × (entry − stop) |
| Other exits | 4h close below 4h EMA(50) (trend broken); time stop after `max_hours` |

| Parameter | Default | Range |
|---|---:|---|
| rsi_dip | 40 | 30–45 |
| atr_mult | 2.0 | 1.5–3.0 |
| target_r | 2.0 | 1.5–3.0 |
| max_hours | 72 | 24–120 |

Known weaknesses: late entries after long trends; repeated small losses when a trend ends; few signals in bear markets (by design: no shorting). **[assumption]**

## 2. Range mean-reversion (`range-reversion`)

**Idea:** in a sideways market, buy a stretched move below the range and exit back at the middle. **[recommendation]**

| Item | Rule |
|---|---|
| Regime | `RANGE` only |
| Entry (1h) | close < lower Bollinger band(`bb_period`, `bb_std`) and RSI(14) < `rsi_oversold` |
| Stop | lowest low of the last `swing` candles − 0.5 × ATR(14) |
| Exit | close ≥ middle band (SMA `bb_period`); time stop after `max_hours` |

| Parameter | Default | Range |
|---|---:|---|
| bb_period | 20 | 15–30 |
| bb_std | 2.0 | 1.8–2.5 |
| rsi_oversold | 30 | 20–35 |
| swing | 10 | 5–20 |
| max_hours | 48 | 24–96 |

Known weaknesses: the regime label can be late, so a "range" may already be breaking down; the reward is small relative to fees on quiet pairs. **[assumption]**

## 3. Volatility breakout (`vol-breakout`)

**Idea:** buy a close above the recent high when volume confirms, and ride it with a trailing stop. **[recommendation]**

| Item | Rule |
|---|---|
| Regime | `BREAKOUT` (also allowed in `TREND_UP`) |
| Entry (1h) | close > highest high of the previous `donchian` candles and volume > `vol_mult` × SMA(volume, 20) |
| Initial stop | entry − `atr_mult` × ATR(14) |
| Trailing stop | highest close since entry − `trail_mult` × ATR(14); it only moves up |
| Other exits | close below the lowest low of the last `exit_donchian` candles; time stop after `max_hours` |

| Parameter | Default | Range |
|---|---:|---|
| donchian | 20 | 15–40 |
| vol_mult | 1.5 | 1.2–2.5 |
| atr_mult | 2.0 | 1.5–3.0 |
| trail_mult | 2.5 | 2.0–3.5 |
| exit_donchian | 10 | 5–20 |
| max_hours | 96 | 48–168 |

Known weaknesses: many false breakouts in ranges; gaps through the stop on fast moves. **[assumption]**

## What happens next

1. **[open]** Owner reads and accepts or changes these rules.
2. Phase 5 implements them as pure-Python strategy modules, each with a registry record in `DRAFT` and unit tests on fixed price data.
3. Research backtests produce the first validation report per `docs/BACKTESTING_AND_VALIDATION.md`. Promotion to `VALIDATED` needs the promotion gate (D-16, thresholds still open) **and** a logged owner decision.

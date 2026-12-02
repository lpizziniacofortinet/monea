# Monea v2 — assessment and action plan

## 1. Assessment of v0.1 (`patterns.py`, 233 lines)

| Area | Finding | Impact |
|---|---|---|
| Harmonic direction | Orientation was `prices[-1] < prices[0]` (D vs X). A textbook bullish Gartley (100, 200, 138.2, 176.5, 121.4) was reported as **Bearish**; same for Bat. | Wrong direction for every retracement pattern |
| Harmonic ratios | The defining D ratio (AD/XA) was never checked; Bat and Crab overlapped and `elif` order decided. Gartley B range 0.618–0.786 overlapped Butterfly. | Misclassification |
| Leg validation | No check that XA/AB/BC/CD alternate in sign. | Non-patterns accepted |
| Swings | `find_peaks(distance=10)` on closes; peaks and troughs merged without alternation (3/43 consecutive same-type points on a random walk); no amplitude threshold; implicitly uses future bars. | Invalid XABCD inputs; look-ahead |
| RSI | Simple moving average instead of Wilder; NaN in a pure uptrend (should be 100). | Wrong values |
| MA crossover | Fires only if the cross happened on the very last bar. | Almost never fires |
| Decision | Any single "Bullish" string ⇒ BUY; oversold RSI (mean reversion) mixed with trend signals; all inputs equal weight. | Not meaningful |
| Data | `yfinance<0.2.31` pinned (current: 1.x); no interval, no validation, no error handling; `dropna()` silently removes rows. | Fragile |
| Tests | 2 tests (one encoding the wrong Butterfly spec). | — |

## 2. Phases

| Phase | Scope | Status |
|---|---|---|
| 0 Foundations | `monea/` package, `pyproject.toml`, Python ≥3.11, CI (ruff + pytest on 3.11–3.13), legacy `patterns.py` shim | ✅ |
| 1 Data | Provider protocol + yfinance, MultiIndex handling, OHLCV validation with repair log, 1h/4h/1d/1wk, adjusted prices | ✅ |
| 2 Indicators | RSI, MACD, SMA/EMA, ATR, ADX, Bollinger, OBV, RVOL with reference tests | ✅ |
| 3 Swings + harmonics | Causal ZigZag (ATR/% threshold, confirmation bar); Carney spec table; per-ratio tolerance; PRZ; quality; completed/active/potential | ✅ |
| 4 Structure + regime | HH/HL/LH/LL, BOS/CHoCH, S/R clusters, trend × volatility regime with reasons | ✅ |
| 5 Confluence + risk + reporting | Category-averaged weighted score, explicit "not actionable" gating, structural risk/reward, text/JSON/PNG, CLI | ✅ |
| 6 Backtesting | Bar-by-bar engine on confirmed data only; entry/exit rules, stop-loss, … (brief to be completed); costs/slippage; CAGR, Sharpe, max DD, hit rate, expectancy; walk-forward and out-of-sample; per-pattern statistics | ⏳ awaiting full spec |
| 7 Calibration | Use Phase 6 results to tune scoring weights out-of-sample; only then consider reporting empirical hit rates next to scores | ⏳ |

## 3. Design decisions

- **Causality by construction.** Swings carry `confirmed_at`; structure and pattern scans only use swings confirmed at or before the bar evaluated. `analyze(df.iloc[:k+1])` is exactly the report at bar `k`, which is what the backtester will rely on.
- **Category averaging.** Correlated readings (MACD + RSI) are averaged inside their category before weighting, so they cannot outvote an independent category.
- **Opportunistic evidence.** No harmonic pattern / no range extreme is not evidence against a direction; those categories only enter the denominator when present.
- **No probability language.** Scores are labelled heuristic everywhere until Phase 7 calibrates them.
- **Regime as two axes.** Trend (bullish / bearish / ranging) and volatility (high / normal / low) are independent and both reported.

## 4. Known limitations / next candidates

- 4h bars are resampled from 1h with calendar alignment; exchange-session alignment is not modelled.
- Support/resistance uses swing clusters only (no volume profile).
- Additional harmonic patterns (Cypher, Shark, 5-0) and AB=CD can be added as table entries.
- Multi-timeframe confluence (e.g. weekly regime filtering daily signals).

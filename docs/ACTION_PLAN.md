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
| 6 Backtesting | Bar-by-bar engine (next-open fills, stop-first, gap fills, slippage, commission, risk/fixed sizing, time and opposite-signal exits); total/annualised return, max DD, Sharpe, Sortino, profit factor, win rate, avg trade, trades, exposure; train/validation/test; walk-forward with sit-out; Monte Carlo bootstrap; per-pattern statistics; look-ahead checker | ✅ |
| 7 Reporting, visualisation, CI | Candlestick chart with swings, patterns, S/R, volume, RSI, MACD; backtest charts; full terminal report (trend, momentum, volatility, volume, bullish vs bearish confluence); structured logging; exception hierarchy; docs and figures | ✅ |
| 7b Watchlist dashboard | `monea scan`: ranked terminal table and one offline HTML page (score gauges, filters, sorting, interactive candlestick chart with swings, S/R, risk plan, harmonic XABCD/PRZ, volume, RSI; evidence panel; dark mode; mobile) | ✅ |
| 7c Local GUI | `monea gui`: browser interface on 127.0.0.1 (watchlists, scans, backtests), cookie + header + Host checks, CSP; `--demo` synthetic data on every command | ✅ |
| 8.0–8.2 Cache, relative strength, correlation | See `docs/PHASE8_PLAN.md`: on-disk cache; market/sector regression with residual strength (weight 0 until calibrated); watchlist correlation and effective bets | ✅ |
| 8.3 Calibration | `monea calibrate`: bar-by-bar replay, development / selection / holdout with embargo, block-bootstrap intervals, track record next to scores when settings match | ✅ |
| 8 Calibration | Use walk-forward results across a universe of tickers to tune scoring weights out-of-sample; only then consider showing empirical hit rates next to scores | ⏳ next |

## 3. Design decisions

- **Causality by construction.** Swings carry `confirmed_at`; structure and pattern scans only use swings confirmed at or before the bar evaluated. `analyze(df.iloc[:k+1])` is exactly the report at bar `k`, which is what the backtester will rely on.
- **Category averaging.** Correlated readings (MACD + RSI) are averaged inside their category before weighting, so they cannot outvote an independent category.
- **Opportunistic evidence.** No harmonic pattern / no range extreme is not evidence against a direction; those categories only enter the denominator when present.
- **No probability language.** Scores are labelled heuristic everywhere. The calibration's track record describes the past and is never phrased as a probability.
- **Regime as two axes.** Trend (bullish / bearish / ranging) and volatility (high / normal / low) are independent and both reported.
- **Precomputed causal context.** `build_context` computes every series once; `analyze_at(ctx, i)` reads bar *i*. A test asserts it equals `analyze(df.iloc[:i+1])` exactly, which makes per-bar backtesting ~9× faster (3.4 vs 31 ms per bar on 1,500 bars) without trusting it blindly.
- **Conservative fills.** Next-open execution, stop-before-target, gap fills at the open, costs on every fill.
- **Out-of-sample only.** Walk-forward and split modes never report the window parameters were chosen on; folds whose best in-sample result is negative sit out.
- **No ML, no database, no new dependencies.** Backtesting uses NumPy/pandas only.

## 4. Known limitations / next candidates

- Backtests trade one position at a time, per ticker; no portfolio-level allocation across tickers.
- Fractional quantities; no borrow costs for shorts; no dividends beyond adjusted prices.
- Harmonic patterns that satisfy all four ratios are rare; per-pattern statistics need many tickers.
- Classic chart patterns (`patterns/chart_patterns.py` in the brief's suggested layout: head & shoulders, triangles, …) are not implemented; the brief's requirements list does not specify them.

- 4h bars are resampled from 1h with calendar alignment; exchange-session alignment is not modelled.
- Support/resistance uses swing clusters only (no volume profile).
- Additional harmonic patterns (Cypher, Shark, 5-0) and AB=CD can be added as table entries.
- Multi-timeframe confluence (e.g. weekly regime filtering daily signals).

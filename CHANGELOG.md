# Changelog

All notable changes to Monea. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (pre-1.0: minor versions may change behaviour).

## [Unreleased]

### Added
- `docs/FUNDAMENTALS_DATA.md` (#29): research note on point-in-time fundamentals. SEC
  EDGAR XBRL facts carry filing dates (free, US filers only, no estimates); paid sources
  are compared; recommendation: fundamentals stay descriptive and never enter the score.
- Company snapshot (#28): scans and the GUI show current valuation, growth, margins, cash
  flow, debt, the next expected earnings date and analyst coverage from Yahoo Finance,
  labelled with source and date and cached for the day. Missing figures show as "not
  available", funds say fundamentals don't apply, and demo scans show nothing. The snapshot
  is attached after the analysis and never feeds the score (tested). Turn it off with
  `scan --no-fundamentals` or `[fundamentals] enabled = false`.
- Pre-registered hypotheses (#33). `docs/PREREGISTRATION.md` was committed before any
  test code and fixes the three hypotheses: 12-month trend over 60 bars, 20-bar reversal,
  and bullish harmonic patterns. It also fixes their statistics, pass criteria, the
  Benjamini–Hochberg correction and two unexamined test sets. `monea hypotheses` runs them
  exactly as registered: set A (forward 2026) is *interim* until 2027-04-01, and set B
  (six Dow 2015 names never in the calibration) is early evidence only.
- Forward-test journal (`monea journal`, #31). Each scan logs its actionable signals,
  once per signal even if it stays in place. `monea journal score` fills in the outcome
  once 20 bars have passed: return beyond the market, and target or stop first. The
  report groups results by settings, with block-bootstrap intervals and the share the
  calibration's history would have led you to expect. Configure it under `[journal]`;
  skip one scan with `scan --no-journal`.
- Rule-based calibration universe (#32): `monea calibrate --universe dow30-2015` (or
  `[calibration] universe = "dow30-2015"`) uses the 30 Dow Jones Industrial Average
  members on 2015-12-31, fixed, so the choice of stocks uses no hindsight. The report names
  the rule and lists members with missing or partial history (no data, history starting
  after 2016, or ending before the evaluation does).

## [0.7.1] - 2026-12-08

### Fixed
- Relative strength no longer picks an implausible sector ETF (such as XLF, financials, for
  cybersecurity stocks) just because it was the best of eleven weak fits. An automatic pick
  now needs a correlation of at least 0.3 with the stock once the market is removed
  (`[relative] sector_min_corr`); otherwise the stock is compared with the market alone and
  the note names the closest ETF. Configured sectors (`sector_map`) are always used. This
  changes the settings fingerprint, so run `monea calibrate` again to see the track record.
- `--open` and `monea gui` now open the Windows browser when Monea runs under WSL
  (`wslview` if installed, else `explorer.exe`), instead of failing with "Failed to find
  default application". If no browser can be opened, Monea says where the file is.
- 4-hour bars now start at the session open (09:30 and 13:30 for US stocks) instead of at
  midnight of whatever time zone the data arrived in; a missing opening bar leaves a gap
  rather than shifting the day. A ticker delivered in UTC got different bar times from the
  others, which removed the correlation view from a whole `--interval 4h` scan. 4-hour bars of US stocks therefore change slightly (previously
  08:00 and 12:00 New York time).
- The correlation view uses the bar times most tickers share and leaves out a ticker whose
  bars don't line up, with a note, instead of disappearing. When it can't be shown, the
  terminal and the dashboard give the actual reason (no shared bar times, or prices
  that didn't move).
- The correlation view names the bar size ("4-hour returns") instead of always saying "daily".

### Changed
- Calibration docs and the note in every calibration output now say how the default
  universe was chosen: by hand in 2026, not by a rule applied as of 2016, so it adds
  hindsight to survivorship bias, and which results that flatters most.

### Added
- CI also tests Python 3.14.
- Pushing a `vX.Y.Z` tag publishes a GitHub release with that version's notes from this
  changelog (`.github/workflows/release.yml`); the tag must match `__version__`.

## [0.7.0] - 2026-12-08

### Added
- Calibration (Phase 8.3), `monea calibrate`: replays the analysis bar by bar over a
  fixed universe of about 50 large caps and 3 index ETFs (2016–2025) and records what
  followed each bar: 5/10/20-bar returns, also beyond SPY, best and worst excursion, and
  whether the risk plan's target or stop came first.
  - Development 2016–2021 fits non-negative category weights (also by walk-forward,
    year by year); selection 2022–2023 decides whether they replace the current ones,
    only if they win by more than the block-bootstrap uncertainty; categories
    indistinguishable from zero on both get weight 0; the 2024–2025 holdout is measured
    once, at the end. A 20-bar embargo keeps outcomes from crossing period boundaries.
  - Reliability table by score band, rank correlation per category, harmonic table,
    95% intervals from a date-block bootstrap, Benjamini–Hochberg flags, small samples
    marked "insufficient sample".
  - Writes `~/.monea/calibration.json` (synthetic runs: `calibration-demo.json`) and a
    self-contained HTML report.
- Reports, the dashboard and the GUI show a one-line track record next to the score
  ("Historically (2016–2025, …): … went this way 56% of the time (95% CI …)"), only when
  a calibration exists for the same Monea version and settings. After any data-driven
  change the line quotes the holdout only.

### Changed
- Completed harmonic patterns are scanned once per series instead of at every bar
  (same results, about 9× faster bar-by-bar analysis and backtests).
- The relative-strength text says whether it is part of the score, which depends on its
  weight.

## [0.6.0] - 2026-12-07

### Added
- On-disk data cache (`~/.monea/cache`): fresh data served without network calls,
  incremental refresh, full re-download when adjusted history changes or weekly;
  `--no-cache`, `[data] cache = false`, `monea cache info|clear`.
- Relative strength (Phase 8.1): causal rolling regression of each stock on its market
  (local index for non-US listings) and the best-fitting SPDR sector ETF; betas, R²,
  return beyond the benchmarks over 5/20/60 bars with a z-score, stock-specific
  volatility. Shown in the report, a dashboard column, the detail panel and a chart pane.
  New `relative` evidence category with weight 0 (shown, not scored) until calibrated;
  `[relative]` config section.
- Demo prices now share a market factor and sector factors, so betas and correlations
  in demo mode are realistic.
- Watchlist correlation (Phase 8.2): raw and market-removed correlation of daily returns
  over 120 bars, effective number of independent bets, most alike pairs, names ordered
  by clustering. Shown as a heat map under the dashboard, in the GUI, the terminal and
  the scan JSON.

### Fixed
- Dashboard filter chips only bind to filter buttons (other chip-styled buttons no longer
  break the filter counts).

### Changed
- CI cancels superseded runs on pull requests only; every commit on `main` runs to the end.

## [0.5.0] - 2026-12-07

### Added
- `monea gui`: a local browser interface for watchlists, scans (with the dashboard embedded)
  and backtests (summary figures, equity chart, full report, pooled pattern statistics).
  Standard library only; listens on 127.0.0.1 only; private start-up link exchanged for an
  `HttpOnly; SameSite=Strict` cookie; API requires a custom header (CSRF), checks the `Host`
  header (DNS rebinding), validates every input and runs one job at a time.
  Watchlists are saved in `~/.monea/gui.json` (`$MONEA_HOME` to change).
- `--demo` on every command: deterministic synthetic prices for offline use, labelled as
  synthetic in the terminal, the report warnings, the dashboard banner and the GUI.
- `monea.services`: scan and backtest use cases shared by the CLI and the GUI.

## [0.4.0] - 2026-12-07

### Added
- `monea scan`: ranked watchlist in the terminal plus one self-contained, offline HTML
  dashboard: score gauges, filters, search, sorting, sparklines, and an interactive
  candlestick chart per ticker (swings, support/resistance, stop/target, harmonic XABCD
  and PRZ, volume and RSI) with the evidence behind the verdict. Light/dark mode, phone
  layout, deep links (`#TICKER`). ([#9])
- `--watchlist FILE` for scans; `monea --version`.
- Bundles TradingView Lightweight Charts v5.3.0 (Apache-2.0) with its licence and notice.
- Demo dashboard with synthetic data (`docs/demo/`) and a sandboxed-viewer check script.

### Fixed
- Dashboard rows now open inside sandboxed viewers (chat and mail previews).

## [0.3.0] - 2026-12-02

### Added
- Backtesting engine: next-open fills, stop-first, gap fills, slippage, commission,
  risk-based or fixed-fraction sizing, time and opposite-signal exits. ([#8])
- Metrics: total and annualised return, max drawdown, Sharpe, Sortino, profit factor,
  win rate, average trade, R multiple, exposure, buy-and-hold comparison.
- Out-of-sample validation: train/validation/test, walk-forward (folds sit out when
  training fails), Monte Carlo bootstrap, and a look-ahead checker for any strategy.
- Confluence and harmonic strategies; per-pattern historical statistics.
- `monea backtest` command; structured logging (`--log-level`, `--log-json`);
  `MoneaError` exception hierarchy.
- Candlestick chart with volume, RSI and MACD panels; backtest equity/drawdown chart;
  bullish vs bearish confluence and volume conditions in the report.

### Changed
- Support/resistance only uses swings from the last 250 bars.
- The v0.1 helpers (`detect_moving_average_crossover`, `suggest_action`, ...) are back in
  `patterns.py`; the SMA 50/200 crossover is trend evidence again.

### Fixed
- High-volatility score penalty now applies in backtests; exposure counts the exit bar.

## [0.2.0] - 2026-12-02

Rebuild of the engine as the `monea` package. ([#7])

### Added
- Data layer: provider protocol, current yfinance, MultiIndex handling, OHLCV validation
  with a repair log, 1h / 4h / 1d / 1wk bars, adjusted prices.
- Indicators: Wilder RSI/ATR/ADX, MACD, SMA/EMA, Bollinger Bands, OBV, relative volume.
- Causal swing detection (ATR or % threshold) that records when each swing was confirmed.
- Harmonic engine per Carney's specifications (Gartley, Bat, Butterfly, Crab): per-ratio
  tolerance, leg-direction checks, PRZ, quality score, completed/active/potential status.
- Market structure (HH/HL/LH/LL, BOS, CHoCH), support/resistance, trend x volatility regime.
- Weighted confluence score with explicit "not actionable" gating and a structural risk plan.
- Text/JSON/PNG reports, multi-ticker CLI, CI on Python 3.11-3.13, `docs/HOW_IT_WORKS.md`.

### Fixed
- Bullish Gartley and Bat patterns were reported as bearish.
- The defining AD/XA ratio was never checked, so Bat and Crab overlapped.
- RSI used a simple average and returned NaN in a pure uptrend.

### Changed
- Requires Python 3.11+.

## [0.1.0] - 2025-09-12

Original single-file version (`patterns.py`): basic harmonic, moving-average-crossover and
RSI detection with a BUY/SELL/HOLD vote. ([#1]-[#6])

[Unreleased]: https://github.com/lpizziniacofortinet/monea/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/lpizziniacofortinet/monea/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/lpizziniacofortinet/monea/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/lpizziniacofortinet/monea/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/lpizziniacofortinet/monea/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/lpizziniacofortinet/monea/releases/tag/v0.4.0
[0.3.0]: https://github.com/lpizziniacofortinet/monea/pull/8
[0.2.0]: https://github.com/lpizziniacofortinet/monea/pull/7
[0.1.0]: https://github.com/lpizziniacofortinet/monea/pulls?q=is%3Apr+is%3Aclosed+created%3A2025-09-11..2025-09-12
[#1]: https://github.com/lpizziniacofortinet/monea/pull/1
[#6]: https://github.com/lpizziniacofortinet/monea/pull/6
[#7]: https://github.com/lpizziniacofortinet/monea/pull/7
[#8]: https://github.com/lpizziniacofortinet/monea/pull/8
[#9]: https://github.com/lpizziniacofortinet/monea/pull/9

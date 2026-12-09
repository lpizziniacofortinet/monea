# Monea

[![CI](https://github.com/lpizziniacofortinet/monea/actions/workflows/ci.yml/badge.svg)](https://github.com/lpizziniacofortinet/monea/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)](LICENSE)
[![Changelog](https://img.shields.io/badge/changelog-0.7.1-informational)](CHANGELOG.md)

An explainable quantitative market analysis engine: harmonic patterns, market
structure, regime classification, multi-indicator confluence and out-of-sample
backtesting, reported with the evidence behind every conclusion.

> **Decision support, not a trading bot.** Monea never places orders. Its
> scores are heuristic measures of how much the evidence agrees; they are not
> calibrated probabilities, and nothing it prints is investment advice.

![Monea watchlist dashboard](docs/images/dashboard.png)

## Quick start

```bash
git clone https://github.com/lpizziniacofortinet/monea.git && cd monea
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[plot]"
monea gui                                            # browser interface: watchlists, scans, backtests
```

No internet or just curious? Add `--demo` to any command to use invented, clearly labelled prices.

**New here? Read [How Monea works](docs/HOW_IT_WORKS.md)**: the pipeline,
the harmonic patterns, market structure, regimes, how the score is built,
backtesting and how to read the dashboard, with diagrams.

## Install

Requires Python 3.11+. Runtime dependencies: NumPy, pandas, yfinance;
matplotlib for PNG charts (the `plot` extra).

```bash
pip install -e ".[plot]"        # add ",dev" for pytest + ruff
monea --version
```

## Usage

### Browser interface

```bash
monea gui            # opens http://127.0.0.1:8765 with a private link
monea gui --demo     # same, with synthetic prices (offline)
```

Manage watchlists, run scans and see the ranked dashboard, and run backtests
with their charts and reports, all without the command line. It only listens on
your own computer and is protected by the private link it prints at start-up
(details in [How Monea works](docs/HOW_IT_WORKS.md#16-the-browser-interface)).

![Monea GUI](docs/images/gui_scan.png)

### Watchlist dashboard

```bash
monea scan PANW CRWD FTNT NET ZS --open        # ranked list + interactive HTML page
monea scan --watchlist my-tickers.txt          # tickers from a file
```

`--open` uses your default browser. Under WSL it opens the Windows browser (through `wslview`
if installed, else `explorer.exe`); set `BROWSER` to choose another.

One self-contained HTML file (works offline): the watchlist ranked by
confluence score, filters and search, and for each ticker an interactive
candlestick chart with swings, support/resistance, harmonic patterns, stop and
target, plus the evidence behind the verdict. See
[the dashboard guide](docs/HOW_IT_WORKS.md#15-the-watchlist-dashboard) or open the
[demo file](docs/demo/watchlist-demo.html) locally.

### Single-ticker report

```bash
monea PANW                                   # daily bars, 2 years
monea PANW CRWD FTNT --interval 4h --period 6mo
monea PANW --json > panw.json
monea PANW --plot charts/                    # PNG with swings, levels, PRZs
monea PANW --config config/default.toml
```

`python main.py TICKER` and the legacy `python patterns.py TICKER` also work.

### Backtesting

```bash
monea backtest PANW                                   # confluence strategy, walk-forward
monea backtest PANW CRWD FTNT --strategy harmonic --monte-carlo 2000
monea backtest PANW --mode split --json               # train / validation / test
monea backtest PANW --mode simple --plot charts/      # single in-sample run + equity chart
```

Parameters are only ever chosen on data that is not used to report the
result (walk-forward or train/validation/test). See
[Backtesting](docs/HOW_IT_WORKS.md#13-backtesting-and-statistical-validation).

Add `--log-level INFO` (or `--log-json`) to any command for structured logs.
Downloads are cached in `~/.monea/cache`; `--no-cache` skips it, `monea cache clear` empties it.

Intervals: `1h`, `4h` (resampled from 1h), `1d`, `1wk`. Yahoo limits intraday
history to roughly the last 730 days.

### Calibration: what followed each score

```bash
monea calibrate                  # ~50 large caps, 2016-2025; a few minutes the first time
monea calibrate --demo --open    # same pipeline on synthetic prices
monea calibrate --universe dow30-2015   # the Dow 30 as of 2015-12-31: chosen by rule, not hindsight
```

Replays the analysis bar by bar and measures what happened over the next 20 bars.
Weights are fitted on 2016–2021, adopted only if they beat the current ones on
2022–2023 by more than the uncertainty, and 2024–2025 is measured once at the end.
Afterwards each report and dashboard shows a one-line track record next to the
score, only while your settings match the calibrated ones. See
[Calibration](docs/HOW_IT_WORKS.md#19-calibration-what-followed-each-score).

### Forward test: what followed the signals since you started

```bash
monea journal score   # fill in outcomes whose 20 bars have passed, then report
monea journal         # report only
```

Every `monea scan` (and GUI scan) logs its actionable signals to a local journal, once
per signal even if it stays in place for days. Twenty bars later `monea journal score`
records what happened: the return beyond the market and whether the target or the stop
came first, next to what the calibration's history led you to expect. These are prices
nobody could have looked at in advance. `--no-journal` skips logging for one scan;
`[journal] enabled = false` turns it off.

### Pre-registered hypotheses

```bash
monea hypotheses     # 12-month trend, 20-bar reversal, bullish harmonics: tested as registered
```

Three patterns the calibration hinted at, written down in
[`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) before any test existed, and tested
only on data nobody has examined. The forward 2026 set decides from 2027-04-01; until
then results are labelled interim.

### Company snapshot

Each ticker in a scan also shows current fundamentals from Yahoo Finance: valuation,
growth, margins, cash flow, debt, the next earnings date and analyst coverage. They're
labelled with their source and date and are **never part of the score**: free sources
have only today's figures, which can't be tested without look-ahead (see
[`docs/FUNDAMENTALS_DATA.md`](docs/FUNDAMENTALS_DATA.md)). `--no-fundamentals`
skips them.

### Library

```python
from monea import analyze, load_config
from monea.data import load_ohlcv
from monea.reporting import to_text

cfg = load_config("config/default.toml")
df, report = load_ohlcv("PANW", period="2y", interval="1d")
print(to_text(analyze(df, cfg, ticker="PANW", data_report=report)))
```

## What you get

![Report screenshot](docs/images/report_screenshot.png)

Every report gives a verdict and the reasons for it: supporting and
conflicting evidence, the market regime, structure, levels, harmonic patterns
with their exact Fibonacci ratios, and a risk reference.

| | |
|---|---|
| ![Harmonic patterns](docs/images/harmonic_patterns.png) | ![Market structure](docs/images/structure.png) |
| **Harmonic patterns**: Gartley, Bat, Butterfly, Crab per Carney's ratios, with PRZ and quality score | **Market structure**: HH/HL/LH/LL, Break of Structure, Change of Character |
| ![Confluence](docs/images/confluence.png) | ![Regime](docs/images/regime.png) |
| **Confluence**: weighted, category-averaged score with explicit actionability gates | **Regime**: trend × volatility, with the numbers behind each label |
| ![Correlation](docs/images/dashboard_correlation.png) | ![Dashboard detail](docs/images/dashboard_detail.png) |
| **How your watchlist moves together**: correlation before and after removing the market, effective number of bets | **Relative strength**: how much of each move the market and sector explain, and what's left |
| ![Walk-forward](docs/images/walk_forward.png) | ![Backtest](docs/images/backtest_equity.png) |
| **Walk-forward**: tune on one window, report only the next unseen one | **Backtest**: out-of-sample equity vs buy-and-hold, drawdown, every trade |
| ![Calibration](docs/images/calibration_report.png) | |
| **Calibration**: what followed each score band, with honest intervals (demo data shown) | |

## What it does

| Module | Responsibility |
|---|---|
| `monea.data` | Provider interface (yfinance), MultiIndex flattening, OHLCV validation and repair log, 4h resampling. All prices split/dividend-adjusted. |
| `monea.indicators` | RSI (Wilder), MACD, SMA/EMA, ATR (Wilder), ADX/DMI, Bollinger, OBV, relative volume. Pure pandas/NumPy. |
| `monea.patterns.swing` | Causal ZigZag on High/Low with ATR- or %-based reversal threshold. Each swing records the bar at which it was confirmed. |
| `monea.patterns.harmonic` | Gartley, Bat, Butterfly, Crab per Carney's ratios; independent per-ratio tolerance; leg-direction checks; PRZ; quality score; completed / active / potential status. |
| `monea.market` | HH/HL/LH/LL, BOS and CHoCH, clustered support/resistance, trend x volatility regime with reasons, relative strength vs market and sector. |
| `monea.analysis` | Weighted, category-averaged confluence score; supporting / conflicting evidence; structure-based risk/reward. |
| `monea.backtesting` | Bar-by-bar engine (next-open fills, stop-first, gaps, costs, slippage, sizing), metrics, train/validation/test, walk-forward, Monte Carlo, look-ahead checker; confluence and harmonic strategies. |
| `monea.reporting` | Text, JSON, candlestick/volume/RSI/MACD charts, backtest charts and the self-contained HTML watchlist dashboard (bundles TradingView Lightweight Charts, Apache-2.0). |
| `monea.gui` | Local browser interface (`monea gui`): standard-library HTTP server on 127.0.0.1, watchlists, scan and backtest jobs. |
| `monea.calibration` | Bar-by-bar replay with outcomes strictly after each bar; development / selection / holdout with an embargo; block bootstrap intervals, Benjamini–Hochberg; config-hashed results (`monea calibrate`). |
| `monea.services` | Scan, backtest and calibration use cases shared by the CLI and the GUI. |
| `monea.data.demo` | Deterministic synthetic prices for `--demo`. |
| `monea.log`, `monea.exceptions` | Structured (key=value or JSON) logging; `MoneaError` hierarchy. |

### Look-ahead and repainting

Every step is causal: analysing `df.iloc[:k+1]` gives exactly what would have
been reported at bar `k`, and the backtester's per-bar view is tested to be
identical to that. Confirmed swings never move; a swing's
`confirmed_at` is always after its extreme. Harmonic patterns whose D point is
not yet confirmed are reported as `active` or `potential`, never `completed`.
The tests check these properties.

### When Monea says "no actionable signal"

A directional verdict requires all of: |score| ≥ threshold (raised in high
volatility), enough evidence coverage, a minimum number of independent
supporting signals, and a structural stop/target with reward/risk ≥ the
configured minimum. Otherwise the report says why not.

## Configuration

See [`config/default.toml`](config/default.toml). Every threshold (swing
sensitivity, harmonic tolerance, ADX levels, scoring weights, risk
parameters) is configurable.

## Development

```bash
pytest        # deterministic, no network
ruff check .
```

Roadmap: [`docs/ACTION_PLAN.md`](docs/ACTION_PLAN.md). Changes: [`CHANGELOG.md`](CHANGELOG.md).
Figures: `python docs/scripts/make_figures.py` regenerates `docs/images/`;
`python docs/scripts/make_dashboard_demo.py` rebuilds the demo dashboard and its
screenshots (needs Playwright).

The version lives in `monea/__init__.py` (`__version__`); `pyproject.toml` reads it from
there. To release: move the `[Unreleased]` notes in `CHANGELOG.md` under the new version,
bump `__version__`, merge, then push a tag `vX.Y.Z` on that merge commit. The release
workflow checks that the tag matches `__version__` and publishes a GitHub release with that
version's changelog section as notes.

## License

Monea is licensed under the [GNU General Public License v3.0](LICENSE).

It bundles [TradingView Lightweight Charts™](https://www.tradingview.com/lightweight-charts/)
v5.3.0 (Copyright © TradingView, Inc., Apache License 2.0) for the HTML dashboard; see
[`monea/reporting/assets/`](monea/reporting/assets/) for its licence and notice.

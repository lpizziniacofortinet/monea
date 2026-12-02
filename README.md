# Monea

An explainable quantitative market analysis engine: harmonic patterns, market
structure, regime classification and multi-indicator confluence, reported with
the evidence behind every conclusion.

> **Decision support, not a trading bot.** Monea never places orders. Its
> scores are heuristic measures of how much the evidence agrees; they are not
> calibrated probabilities, and nothing it prints is investment advice.

## Install

Requires Python 3.11+.

```bash
pip install -e ".[plot]"        # add ",dev" for pytest + ruff
```

## Usage

```bash
monea PANW                                   # daily bars, 2 years
monea PANW CRWD FTNT --interval 4h --period 6mo
monea PANW --json > panw.json
monea PANW --plot charts/                    # PNG with swings, levels, PRZs
monea PANW --config config/default.toml
```

`python main.py TICKER` and the legacy `python patterns.py TICKER` also work.

Intervals: `1h`, `4h` (resampled from 1h), `1d`, `1wk`. Yahoo limits intraday
history to roughly the last 730 days.

### Library

```python
from monea import analyze, load_config
from monea.data import load_ohlcv
from monea.reporting import to_text

cfg = load_config("config/default.toml")
df, report = load_ohlcv("PANW", period="2y", interval="1d")
print(to_text(analyze(df, cfg, ticker="PANW", data_report=report)))
```

## What it does

| Module | Responsibility |
|---|---|
| `monea.data` | Provider interface (yfinance), MultiIndex flattening, OHLCV validation and repair log, 4h resampling. All prices split/dividend-adjusted. |
| `monea.indicators` | RSI (Wilder), MACD, SMA/EMA, ATR (Wilder), ADX/DMI, Bollinger, OBV, relative volume. Pure pandas/NumPy. |
| `monea.patterns.swing` | Causal ZigZag on High/Low with ATR- or %-based reversal threshold. Each swing records the bar at which it was confirmed. |
| `monea.patterns.harmonic` | Gartley, Bat, Butterfly, Crab per Carney's ratios; independent per-ratio tolerance; leg-direction checks; PRZ; quality score; completed / active / potential status. |
| `monea.market` | HH/HL/LH/LL, BOS and CHoCH, clustered support/resistance, trend x volatility regime with reasons. |
| `monea.analysis` | Weighted, category-averaged confluence score; supporting / conflicting evidence; structure-based risk/reward. |
| `monea.reporting` | Text, JSON and chart output. |

### Look-ahead and repainting

Every step is causal: analysing `df.iloc[:k+1]` gives exactly what would have
been reported at bar `k`. Confirmed swings never move; a swing's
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

Roadmap: [`docs/ACTION_PLAN.md`](docs/ACTION_PLAN.md).

"""Use-case functions shared by the CLI and the local GUI.

Each function takes a ``loader`` (``ticker, period, interval -> (df, report)``)
so callers can swap the data source (live yfinance, the synthetic demo
provider, or a test double) without touching the analysis.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from monea.config import MoneaConfig
from monea.data import ValidationReport, load_ohlcv
from monea.engine import Analysis, analyze
from monea.exceptions import MoneaError

log = logging.getLogger(__name__)

Loader = Callable[[str, str, str], tuple[pd.DataFrame, ValidationReport | None]]
Progress = Callable[[int, int, str], None]

# Yahoo-style symbols: letters, digits and . - ^ = (e.g. BRK-B, ^GSPC, EURUSD=X, 0700.HK)
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$|^\^[A-Z0-9.\-=]{1,14}$")


def normalize_tickers(raw: list[str]) -> tuple[list[str], list[str]]:
    """Upper-case, de-duplicate and validate symbols. Returns ``(valid, rejected)``."""
    valid, bad = [], []
    for t in raw:
        t = t.strip().upper()
        if not t:
            continue
        (valid if TICKER_RE.match(t) else bad).append(t)
    return list(dict.fromkeys(valid)), bad


def rank_key(a: Analysis) -> tuple[int, float]:
    """Actionable setups first, then by how strongly the evidence leans either way."""
    return (0 if a.signal.actionable else 1, -abs(a.signal.score))


def load_benchmarks(
    tickers: list[str],
    cfg: MoneaConfig,
    loader: Loader = load_ohlcv,
    progress: Progress | None = None,
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Close prices of every market index and sector ETF the tickers need (each loaded once)."""
    from monea.market.relative import benchmarks_for

    if not cfg.relative.enabled:
        return {}, {}
    needed: list[str] = []
    for t in tickers:
        plan = benchmarks_for(t, cfg.relative)
        if plan.market:
            needed += [plan.market, *plan.sectors]
    needed = list(dict.fromkeys(needed))
    closes, errors = {}, {}
    for k, sym in enumerate(needed, 1):
        if progress:
            progress(k, len(needed), f"benchmark {sym}")
        try:
            df, _ = loader(sym, cfg.data.period, cfg.data.interval)
            closes[sym] = df["Close"]
        except MoneaError as exc:
            errors[sym] = str(exc)
            log.warning("benchmark unavailable", extra={"ctx": {"symbol": sym, "error": str(exc)}})
    return closes, errors


@dataclass
class ScanOutcome:
    items: list[Any]  # monea.reporting.html.ScanItem, ranked
    errors: dict[str, str] = field(default_factory=dict)
    correlation: Any | None = None  # monea.market.correlation.CorrelationView


def scan_tickers(
    tickers: list[str],
    cfg: MoneaConfig,
    loader: Loader = load_ohlcv,
    progress: Progress | None = None,
) -> ScanOutcome:
    """Load and analyse each ticker; failures are collected, not raised."""
    from monea.reporting.html import ScanItem

    items, errors = [], {}
    bench, _ = load_benchmarks(tickers, cfg, loader,
                               (lambda k, n, t: progress(0, len(tickers), f"{t} ({k} of {n})")) if progress else None)
    for k, ticker in enumerate(tickers, 1):
        if progress:
            progress(k, len(tickers), ticker)
        try:
            df, report = loader(ticker, cfg.data.period, cfg.data.interval)
            items.append(ScanItem(ticker, df, analyze(df, cfg, ticker=ticker, data_report=report,
                                                      benchmarks=bench)))
        except MoneaError as exc:
            log.error("scan failed", extra={"ctx": {"ticker": ticker, "error": str(exc)}})
            errors[ticker] = str(exc)
    items.sort(key=lambda i: rank_key(i.analysis))
    from monea.market.correlation import watchlist_correlation

    market = cfg.relative.market
    corr = watchlist_correlation({i.ticker: i.df["Close"] for i in items}, bench.get(market), market)
    return ScanOutcome(items, errors, corr)


@dataclass
class BacktestOutcome:
    ticker: str
    text: str
    data: dict[str, Any]  # JSON-ready result
    trades: list[Any]
    df: pd.DataFrame
    plot_result: Any | None  # BacktestResult to chart, if any
    metrics: dict[str, Any]
    benchmark_return: float | None


def backtest_ticker(
    ticker: str,
    df: pd.DataFrame,
    cfg: MoneaConfig,
    strategy: str = "confluence",
    mode: str = "walk-forward",
    train_bars: int | None = None,
    test_bars: int | None = None,
    anchored: bool = False,
    monte_carlo_runs: int | None = None,
) -> BacktestOutcome:
    """Run one backtest mode for one ticker and render its text report."""
    from monea.backtesting import (
        DEFAULT_GRIDS,
        make_factory,
        monte_carlo,
        run_backtest,
        train_validate_test,
        walk_forward,
    )
    from monea.backtesting.engine import BacktestResult
    from monea.reporting import backtest_report as br

    if mode not in ("simple", "split", "walk-forward"):
        raise ValueError(f"Unknown mode {mode!r}")
    bt = cfg.backtest
    factory = make_factory(strategy, cfg)
    grid = DEFAULT_GRIDS[strategy]
    data: dict[str, Any] = {"ticker": ticker, "strategy": strategy, "mode": mode}
    if mode == "simple":
        res = run_backtest(df, factory({}), bt)
        trades, text = res.trades, br.backtest_text(res, df.index)
        text += ("\n\nNote: simple mode is in-sample with default parameters; use walk-forward "
                 "or split for out-of-sample evidence.")
        data["result"] = br.result_dict(res)
        plot_res, metrics, bench = res, res.metrics, res.benchmark_return
    elif mode == "split":
        rep = train_validate_test(df, factory, grid, bt)
        test = rep.results["test"]
        trades, text = test.trades, br.split_text(rep, df.index)
        data["result"] = br.split_dict(rep)
        plot_res, metrics, bench = test, test.metrics, test.benchmark_return
    else:
        rep = walk_forward(df, factory, grid, bt, train_bars, test_bars, anchored)
        trades, text = rep.trades, br.walk_forward_text(rep, df.index)
        data["result"] = br.walk_forward_dict(rep)
        plot_res = BacktestResult("walk-forward OOS", rep.folds[0].test[0], rep.folds[-1].test[1],
                                  rep.equity, rep.trades, rep.metrics, rep.benchmark_return)
        metrics, bench = rep.metrics, rep.benchmark_return
    if monte_carlo_runs:
        if trades:
            mc = monte_carlo(trades, monte_carlo_runs, bt.seed)
            text += "\n\n" + br.monte_carlo_text(mc)
            data["monte_carlo"] = br.monte_carlo_dict(mc)
        else:
            text += "\n\nMonte Carlo skipped: no out-of-sample trades."
    return BacktestOutcome(ticker, text, data, trades, df, plot_res, metrics, bench)

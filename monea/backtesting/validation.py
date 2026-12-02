"""Out-of-sample validation: train/validation/test splits, walk-forward, Monte Carlo.

The rule throughout: **parameters are chosen on data that is never used to
report final performance.**

* :func:`train_validate_test` ranks parameters on *train*, picks among the
  top candidates on *validation*, then evaluates the single winner once on
  *test*.
* :func:`walk_forward` repeats "optimise on a window, evaluate on the next
  unseen window" and stitches the out-of-sample segments together.
* :func:`monte_carlo` bootstraps trade returns to show how much the result
  depends on the particular sequence of trades.
* :func:`lookahead_check` verifies that a strategy's decision at bar ``k`` is
  the same whether or not bars after ``k`` exist.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from monea.backtesting.engine import BacktestResult, Strategy, Trade, run_backtest
from monea.backtesting.metrics import compute_metrics, max_drawdown, periods_per_year
from monea.config import BacktestConfig
from monea.engine import MIN_BARS
from monea.exceptions import BacktestError

log = logging.getLogger(__name__)

Factory = Callable[[dict[str, Any]], Strategy]


def expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*grid.values())]


def _objective(res: BacktestResult, cfg: BacktestConfig) -> float:
    if (res.metrics.get("trades") or 0) < cfg.min_trades:
        return float("-inf")
    v = res.metrics.get(cfg.objective)
    return float("-inf") if v is None else float(v)


@dataclass
class Candidate:
    params: dict[str, Any]
    result: BacktestResult
    score: float


def optimize(
    df: pd.DataFrame,
    factory: Factory,
    grid: dict[str, list[Any]],
    start: int,
    end: int,
    cfg: BacktestConfig,
) -> list[Candidate]:
    """Backtest every parameter set on ``[start, end)``; best objective first."""
    out = []
    for params in expand_grid(grid):
        strat = factory(params)
        strat.prepare(df)
        res = run_backtest(df, strat, cfg, start, end, prepared=True)
        out.append(Candidate(params, res, _objective(res, cfg)))
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def chronological_split(n: int, cfg: BacktestConfig, warmup: int = MIN_BARS) -> dict[str, tuple[int, int]]:
    """Contiguous, non-overlapping train / validation / test windows after a warm-up."""
    usable = n - warmup
    if usable < 30:
        raise BacktestError(f"Not enough bars to split ({n}, warm-up {warmup})")
    a = warmup + int(usable * cfg.train_fraction)
    b = a + int(usable * cfg.validation_fraction)
    if not warmup < a < b < n:
        raise BacktestError("Split fractions leave an empty window")
    return {"train": (warmup, a), "validation": (a, b), "test": (b, n)}


@dataclass
class SplitReport:
    windows: dict[str, tuple[int, int]]
    chosen: dict[str, Any]
    results: dict[str, BacktestResult]
    ranking: list[tuple[dict[str, Any], float, float]]  # params, train score, validation score


def train_validate_test(
    df: pd.DataFrame,
    factory: Factory,
    grid: dict[str, list[Any]],
    cfg: BacktestConfig | None = None,
    top_k: int = 3,
) -> SplitReport:
    cfg = cfg or BacktestConfig()
    w = chronological_split(len(df), cfg)
    ranked = optimize(df, factory, grid, *w["train"], cfg)
    finalists = ranked[: max(1, top_k)]
    scored = []
    for cand in finalists:
        strat = factory(cand.params)
        strat.prepare(df)
        val = run_backtest(df, strat, cfg, *w["validation"], prepared=True)
        scored.append((cand, val, _objective(val, cfg)))
    best, best_val, _ = max(scored, key=lambda x: x[2])
    strat = factory(best.params)
    strat.prepare(df)
    test = run_backtest(df, strat, cfg, *w["test"], prepared=True)  # evaluated exactly once
    log.info("train/validation/test complete", extra={"ctx": {"chosen": best.params}})
    return SplitReport(
        w, best.params, {"train": best.result, "validation": best_val, "test": test},
        [(c.params, c.score, v) for c, _, v in scored],
    )


@dataclass
class Fold:
    train: tuple[int, int]
    test: tuple[int, int]
    params: dict[str, Any]
    train_score: float
    result: BacktestResult
    sat_out: bool = False  # best in-sample objective below cfg.min_train_objective


class _Flat:
    """Never trades; used for folds that sit out."""

    name = "flat"

    def prepare(self, df: pd.DataFrame) -> None:
        pass

    def signal(self, i: int) -> None:
        return None


@dataclass
class WalkForwardReport:
    folds: list[Fold]
    equity: pd.Series  # stitched out-of-sample equity
    trades: list[Trade]
    metrics: dict[str, Any]
    benchmark_return: float
    param_stability: dict[str, int] = field(default_factory=dict)


def walk_forward(
    df: pd.DataFrame,
    factory: Factory,
    grid: dict[str, list[Any]],
    cfg: BacktestConfig | None = None,
    train_bars: int | None = None,
    test_bars: int | None = None,
    anchored: bool = False,
) -> WalkForwardReport:
    """Rolling (or anchored) walk-forward analysis.

    Fold ``k`` optimises on ``[train_start, train_end)`` and evaluates the
    winner on ``[train_end, train_end + test_bars)``. Test windows never
    overlap and are always strictly after their training window. If the best
    in-sample objective is below ``cfg.min_train_objective`` the fold sits out
    (no trades) rather than deploying parameters that failed in-sample.
    """
    cfg = cfg or BacktestConfig()
    train_bars = train_bars or cfg.wf_train_bars
    test_bars = test_bars or cfg.wf_test_bars
    n = len(df)
    first = MIN_BARS
    if first + train_bars + test_bars > n:
        raise BacktestError(
            f"Walk-forward needs at least {first + train_bars + test_bars} bars "
            f"(warm-up {first} + train {train_bars} + test {test_bars}); have {n}"
        )
    folds: list[Fold] = []
    t0 = first + train_bars
    while t0 + test_bars <= n:
        tr = (first if anchored else t0 - train_bars, t0)
        te = (t0, min(t0 + test_bars, n))
        ranked = optimize(df, factory, grid, *tr, cfg)
        best = ranked[0]
        sit_out = cfg.min_train_objective is not None and best.score < cfg.min_train_objective
        strat = _Flat() if sit_out else factory(best.params)
        strat.prepare(df)
        res = run_backtest(df, strat, cfg, *te, prepared=True)
        folds.append(Fold(tr, te, best.params, best.score, res, sit_out))
        log.info("walk-forward fold", extra={"ctx": {"train": tr, "test": te, "params": best.params,
                                                     "oos_trades": len(res.trades)}})
        t0 += test_bars

    # Stitch: chain each fold's returns so capital carries over between folds.
    pieces, level = [], cfg.initial_capital
    for f in folds:
        seg = f.result.equity / cfg.initial_capital * level
        level = float(seg.iloc[-1])
        pieces.append(seg)
    equity = pd.concat(pieces)
    trades = [t for f in folds for t in f.result.trades]
    in_mkt = sum(round(f.result.metrics["exposure"] * f.result.metrics["bars"]) for f in folds)
    metrics = compute_metrics(equity, trades, in_mkt, periods_per_year(df.index), cfg.initial_capital,
                              cfg.risk_free_rate)
    c = df["Close"]
    bench = float(c.iloc[folds[-1].test[1] - 1] / c.iloc[folds[0].test[0]] - 1)
    stability: dict[str, int] = {}
    for f in folds:
        key = "(sat out)" if f.sat_out else ", ".join(f"{k}={v}" for k, v in f.params.items())
        stability[key] = stability.get(key, 0) + 1
    return WalkForwardReport(folds, equity, trades, metrics, bench, stability)


@dataclass
class MonteCarloReport:
    runs: int
    total_return: dict[str, float]  # percentile -> value
    max_drawdown: dict[str, float]
    prob_loss: float
    observed_total_return: float
    observed_max_drawdown: float
    samples: np.ndarray | None = field(default=None, compare=False, repr=False)  # total returns


def monte_carlo(
    trades: list[Trade], runs: int = 1000, seed: int = 7, percentiles=(5, 25, 50, 75, 95)
) -> MonteCarloReport:
    """Bootstrap the per-trade returns (with replacement) and compound them.

    Each run draws as many trades as were observed. The spread of outcomes
    shows how dependent the result is on a few trades or on their ordering.
    Returns are trade P&L relative to equity at entry, so position sizing
    is respected.
    """
    if not trades:
        raise BacktestError("Monte Carlo needs at least one trade")
    r = np.array([t.return_pct for t in trades])
    rng = np.random.default_rng(seed)
    draws = rng.choice(r, size=(runs, len(r)), replace=True)
    curves = np.cumprod(1 + draws, axis=1)
    totals = curves[:, -1] - 1
    peaks = np.maximum.accumulate(np.concatenate([np.ones((runs, 1)), curves], axis=1), axis=1)
    dds = (np.concatenate([np.ones((runs, 1)), curves], axis=1) / peaks - 1).min(axis=1)
    obs_curve = pd.Series(np.concatenate([[1.0], np.cumprod(1 + r)]))
    pct = {f"p{p}": float(np.percentile(totals, p)) for p in percentiles}
    pdd = {f"p{p}": float(np.percentile(dds, p)) for p in percentiles}
    return MonteCarloReport(runs, pct, pdd, float((totals < 0).mean()),
                            float(obs_curve.iloc[-1] - 1), max_drawdown(obs_curve), totals)


def lookahead_check(
    make_strategy: Callable[[], Strategy], df: pd.DataFrame, bars: list[int]
) -> list[int]:
    """Bars where a strategy decides differently once future data is present.

    For each bar ``k``, compares the decision made with the full frame against
    the decision made with the frame truncated at ``k``. An empty list means no
    look-ahead was detected at the probed bars.
    """
    full = make_strategy()
    full.prepare(df)
    bad = []
    for k in bars:
        trunc = make_strategy()
        trunc.prepare(df.iloc[: k + 1])
        if full.signal(k) != trunc.signal(k):
            bad.append(k)
    return bad

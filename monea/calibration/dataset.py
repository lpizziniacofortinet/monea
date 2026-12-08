"""Replay the analysis bar by bar and attach outcomes that lie strictly after each bar.

Features at bar *i* come from :func:`monea.engine.analyze_at`, which only sees
bars ``0..i`` (verified by the test suite). Each row keeps the mean evidence of
every category, so the score can be recomputed later under other weights
without replaying the analysis. Outcomes use bars ``i+1..i+h`` only.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from monea.config import MoneaConfig
from monea.engine import MIN_BARS, analyze_at, build_context
from monea.exceptions import MoneaError

log = logging.getLogger(__name__)


def category_means(signal) -> dict[str, float]:
    """Mean ``direction * strength`` per category over all evidence, weight-0 categories included."""
    out: dict[str, list[float]] = {}
    for e in [*signal.supporting, *signal.conflicting, *signal.neutral, *signal.informational]:
        out.setdefault(e.category, []).append(e.direction * e.strength)
    return {c: float(np.mean(v)) for c, v in out.items()}


def _first_hit(direction: str, stop: float, target: float, high: np.ndarray, low: np.ndarray) -> str:
    """Which level the next bars touched first; a bar touching both counts as the stop (conservative)."""
    for hi, lo in zip(high, low, strict=True):
        stopped = lo <= stop if direction == "bullish" else hi >= stop
        if stopped:
            return "stop"
        if (hi >= target) if direction == "bullish" else (lo <= target):
            return "target"
    return "neither"


def ticker_rows(
    ticker: str,
    df: pd.DataFrame,
    cfg: MoneaConfig,
    benchmarks: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """One row per evaluated bar of ``df`` between the calibration start and holdout end."""
    cal = cfg.calibration
    cats = list(cfg.scoring.weights)
    horizons = sorted(set(cal.horizons) | {cal.horizon})
    h_max = max(horizons + [cal.embargo_bars])
    ctx = build_context(df, cfg, ticker, benchmarks)
    idx = df.index
    start, end = pd.Timestamp(cal.start), pd.Timestamp(cal.holdout_end)
    if idx.tz is not None:
        start, end = start.tz_localize(idx.tz), end.tz_localize(idx.tz)
    first = max(MIN_BARS - 1, int(idx.searchsorted(start)))
    last = int(idx.searchsorted(end, side="right")) - 1
    close = df["Close"].to_numpy(float)
    high, low = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    market = (benchmarks or {}).get(cfg.relative.market)
    mkt = None
    if market is not None and ticker.upper() != cfg.relative.market.upper():
        mkt = market.reindex(idx).ffill(limit=3).to_numpy(float)
    n = len(df)
    rows = []
    for i in range(first, last + 1):
        a = analyze_at(ctx, i, ticker=ticker)
        s = a.signal
        row = {"ticker": ticker, "date": idx[i], "score": s.score, "actionable": s.actionable,
               "direction": s.direction,
               "label_end": idx[i + h_max] if i + h_max < n else pd.NaT}
        means = category_means(s)
        for c in cats:
            row[f"cat_{c}"] = means.get(c, np.nan)
        for h in horizons:
            ret = close[i + h] / close[i] - 1 if i + h < n else np.nan
            row[f"ret_{h}"] = ret
            if mkt is not None and i + h < n and np.isfinite(mkt[i]) and np.isfinite(mkt[i + h]):
                row[f"exc_{h}"] = ret - (mkt[i + h] / mkt[i] - 1)
            else:
                row[f"exc_{h}"] = np.nan
        h = cal.horizon
        if i + h < n:
            row["mfe"] = high[i + 1 : i + h + 1].max() / close[i] - 1
            row["mae"] = low[i + 1 : i + h + 1].min() / close[i] - 1
            row["first_hit"] = (_first_hit(a.risk.direction, a.risk.stop, a.risk.target,
                                           high[i + 1 : i + h + 1], low[i + 1 : i + h + 1])
                                if a.risk is not None else None)
        else:
            row["mfe"] = row["mae"] = np.nan
            row["first_hit"] = None
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty and out["date"].dt.tz is not None:
        out["date"] = out["date"].dt.tz_localize(None)
        out["label_end"] = out["label_end"].dt.tz_localize(None)
    return out


def _job(args):
    ticker, df, cfg, bench = args
    try:
        return ticker, ticker_rows(ticker, df, cfg, bench), None
    except MoneaError as exc:
        return ticker, None, str(exc)


def build_rows(
    frames: dict[str, pd.DataFrame],
    cfg: MoneaConfig,
    benchmarks: dict[str, pd.Series],
    jobs: int = 1,
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rows for every ticker, sorted by date (the bootstrap relies on that order)."""
    tasks = [(t, df, cfg, benchmarks) for t, df in frames.items()]
    parts, errors = [], {}
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = pool.map(_job, tasks)
            for k, (t, rows, err) in enumerate(results, 1):
                if progress:
                    progress(k, len(tasks), t)
                (parts.append(rows) if rows is not None else errors.__setitem__(t, err))
    else:
        for k, task in enumerate(tasks, 1):
            if progress:
                progress(k, len(tasks), task[0])
            t, rows, err = _job(task)
            (parts.append(rows) if rows is not None else errors.__setitem__(t, err))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(), errors
    table = pd.concat(parts, ignore_index=True)
    return table.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True), errors

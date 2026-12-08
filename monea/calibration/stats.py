"""Statistics with honest uncertainty: rank correlation, block bootstrap, Benjamini-Hochberg.

Forward returns over 20 bars overlap from one day to the next, and stocks move
together on the same day, so treating rows as independent would make every
interval far too narrow. :class:`BlockBootstrap` resamples blocks of
consecutive *dates* and keeps every ticker of a date together, which preserves
both kinds of dependence.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd


def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank); NaN stays NaN."""
    return pd.Series(x).rank(method="average").to_numpy(float)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation ignoring NaN pairs; NaN when either side is constant or too short."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > 0 else float("nan")


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (the information coefficient)."""
    ok = np.isfinite(a) & np.isfinite(b)
    return corr(ranks(a[ok]), ranks(b[ok])) if ok.sum() >= 3 else float("nan")


class BlockBootstrap:
    """Moving-block bootstrap over dates. ``dates`` must be sorted ascending."""

    def __init__(self, dates: np.ndarray, block: int, runs: int, seed: int) -> None:
        dates = np.asarray(dates)
        if len(dates) and np.any(dates[1:] < dates[:-1]):
            raise ValueError("rows must be sorted by date")
        _, starts = np.unique(dates, return_index=True)
        self.bounds = np.append(starts, len(dates))
        self.n_dates = len(starts)
        self.block = max(1, min(block, self.n_dates or 1))
        self.runs, self.seed = runs, seed

    def draws(self) -> Iterator[np.ndarray]:
        """Row indices of each resample: blocks of consecutive dates, all tickers of a date kept together."""
        if self.n_dates == 0:
            return
        rng = np.random.default_rng(self.seed)
        n_blocks = math.ceil(self.n_dates / self.block)
        b = self.bounds
        for _ in range(self.runs):
            starts = rng.integers(0, self.n_dates - self.block + 1, n_blocks)
            yield np.concatenate([np.arange(b[s], b[s + self.block]) for s in starts])

    def run(self, stat: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """``runs x k`` matrix of ``stat(indices)``."""
        out = [np.atleast_1d(np.asarray(stat(idx), float)) for idx in self.draws()]
        return np.vstack(out) if out else np.empty((0, 0))


def interval(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    b = boot[np.isfinite(boot)]
    if len(b) < 20:
        return float("nan"), float("nan")
    a = (1 - level) / 2 * 100
    return float(np.percentile(b, a)), float(np.percentile(b, 100 - a))


def p_value(boot: np.ndarray, null: float) -> float:
    """Two-sided bootstrap p-value: how often the resampled statistic lands on the far side of ``null``."""
    b = boot[np.isfinite(boot)]
    if len(b) < 20:
        return float("nan")
    tail = min(int((b <= null).sum()), int((b >= null).sum()))
    return float(min(1.0, 2 * (tail + 1) / (len(b) + 1)))


def benjamini_hochberg(p: list[float], q: float) -> list[bool]:
    """Which tests survive a false discovery rate of ``q`` (NaN p-values never do)."""
    pv = np.array([x if x == x else np.inf for x in p], float)
    m = int(np.isfinite(pv).sum())
    if m == 0:
        return [False] * len(p)
    order = np.argsort(pv)
    passed = np.zeros(len(p), bool)
    k_max = 0
    for rank, j in enumerate(order, 1):
        if np.isfinite(pv[j]) and pv[j] <= q * rank / m:
            k_max = rank
    passed[order[:k_max]] = True
    return passed.tolist()

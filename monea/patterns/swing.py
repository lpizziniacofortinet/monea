"""Causal swing (ZigZag) detection.

A swing high is confirmed only when price has subsequently fallen from it by at
least a threshold (ATR multiple or percentage); swing lows symmetrically. Each
swing records the bar at which it became known (``confirmed_at``), so callers
can reconstruct exactly what was knowable at any past bar - no look-ahead and
no repainting of confirmed swings.

Swings alternate strictly high/low/high/... by construction and use bar
``High``/``Low`` rather than closes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from monea.config import SwingConfig
from monea.indicators.volatility import atr

SwingKind = Literal["high", "low"]


@dataclass(frozen=True)
class Swing:
    index: int  # bar position of the extreme
    timestamp: pd.Timestamp
    price: float
    kind: SwingKind
    confirmed_at: int | None  # bar position at which it was confirmed; None = pending

    @property
    def confirmed(self) -> bool:
        return self.confirmed_at is not None


@dataclass(frozen=True)
class SwingResult:
    swings: list[Swing]  # confirmed swings, alternating
    pending: Swing | None  # running extreme of the current, unconfirmed leg
    # Running-extreme bar index and kind (+1 high, -1 low, 0 none) after each bar.
    pending_index: np.ndarray | None = None
    pending_kind: np.ndarray | None = None
    prices: tuple[np.ndarray, np.ndarray] | None = None  # (high, low)
    timestamps: pd.Index | None = None

    def known_at(self, bar: int) -> list[Swing]:
        """Confirmed swings that were known at the close of ``bar``."""
        return [s for s in self.swings if s.confirmed_at is not None and s.confirmed_at <= bar]

    def pending_at(self, bar: int) -> Swing | None:
        """The unconfirmed running extreme as it stood at the close of ``bar``."""
        if self.pending_index is None or self.pending_kind is None or self.prices is None:
            raise ValueError("per-bar pending state not recorded")
        k = int(self.pending_kind[bar])
        if k == 0:
            return None
        j = int(self.pending_index[bar])
        kind: SwingKind = "high" if k > 0 else "low"
        price = self.prices[0][j] if k > 0 else self.prices[1][j]
        return Swing(j, self.timestamps[j], float(price), kind, None)

    def at(self, bar: int) -> SwingResult:
        """Snapshot of what was knowable at the close of ``bar``."""
        return SwingResult(self.known_at(bar), self.pending_at(bar))


def _thresholds(df: pd.DataFrame, cfg: SwingConfig) -> np.ndarray:
    if cfg.method == "atr":
        return (atr(df, cfg.atr_period) * cfg.atr_multiplier).to_numpy()
    if cfg.method == "percent":
        if not 0 < cfg.percent < 1:
            raise ValueError("percent must be in (0, 1)")
        return np.full(len(df), np.nan)  # computed relative to the extreme price
    raise ValueError(f"Unknown swing method {cfg.method!r}")


def detect_swings(df: pd.DataFrame, cfg: SwingConfig | None = None) -> SwingResult:
    """Run the ZigZag over ``df`` bar by bar."""
    cfg = cfg or SwingConfig()
    n = len(df)
    if n == 0:
        return SwingResult([], None, np.zeros(0, int), np.zeros(0, int), (np.zeros(0), np.zeros(0)), df.index)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    thr_arr = _thresholds(df, cfg)
    idx = df.index

    def threshold(i: int, ref_price: float) -> float:
        if cfg.method == "percent":
            return cfg.percent * ref_price
        return thr_arr[i]

    def mk(i: int, kind: SwingKind, confirmed_at: int | None) -> Swing:
        price = high[i] if kind == "high" else low[i]
        return Swing(i, idx[i], float(price), kind, confirmed_at)

    swings: list[Swing] = []
    pend_idx = np.full(n, -1, dtype=int)
    pend_kind = np.zeros(n, dtype=int)
    trend = 0  # 0 unknown, +1 tracking a high (last swing was low), -1 tracking a low
    hi_i = lo_i = 0
    for i in range(n):
        if trend == 0:
            if high[i] > high[hi_i]:
                hi_i = i
            if low[i] < low[lo_i]:
                lo_i = i
            t_up = threshold(i, low[lo_i])
            t_dn = threshold(i, high[hi_i])
            if np.isnan(t_up) or np.isnan(t_dn):
                pass
            elif lo_i < i and high[i] - low[lo_i] >= t_up:
                swings.append(mk(lo_i, "low", i))
                trend = 1
                hi_i = lo_i + 1 + int(np.argmax(high[lo_i + 1 : i + 1]))
            elif hi_i < i and high[hi_i] - low[i] >= t_dn:
                swings.append(mk(hi_i, "high", i))
                trend = -1
                lo_i = hi_i + 1 + int(np.argmin(low[hi_i + 1 : i + 1]))
        elif trend == 1:
            if high[i] > high[hi_i]:
                hi_i = i
            elif not np.isnan(t := threshold(i, high[hi_i])) and high[hi_i] - low[i] >= t:
                swings.append(mk(hi_i, "high", i))
                trend = -1
                lo_i = i
        else:  # trend == -1
            if low[i] < low[lo_i]:
                lo_i = i
            elif not np.isnan(t := threshold(i, low[lo_i])) and high[i] - low[lo_i] >= t:
                swings.append(mk(lo_i, "low", i))
                trend = 1
                hi_i = i
        if trend == 1:
            pend_idx[i], pend_kind[i] = hi_i, 1
        elif trend == -1:
            pend_idx[i], pend_kind[i] = lo_i, -1

    pending = None
    if trend == 1:
        pending = mk(hi_i, "high", None)
    elif trend == -1:
        pending = mk(lo_i, "low", None)
    return SwingResult(swings, pending, pend_idx, pend_kind, (high, low), idx)

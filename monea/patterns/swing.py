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

    def known_at(self, bar: int) -> list[Swing]:
        """Confirmed swings that were known at the close of ``bar``."""
        return [s for s in self.swings if s.confirmed_at is not None and s.confirmed_at <= bar]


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
        return SwingResult([], None)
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
                continue
            if lo_i < i and high[i] - low[lo_i] >= t_up:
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
                continue
            t = threshold(i, high[hi_i])
            if not np.isnan(t) and high[hi_i] - low[i] >= t:
                swings.append(mk(hi_i, "high", i))
                trend = -1
                lo_i = i
        else:  # trend == -1
            if low[i] < low[lo_i]:
                lo_i = i
                continue
            t = threshold(i, low[lo_i])
            if not np.isnan(t) and high[i] - low[lo_i] >= t:
                swings.append(mk(lo_i, "low", i))
                trend = 1
                hi_i = i

    pending = None
    if trend == 1:
        pending = mk(hi_i, "high", None)
    elif trend == -1:
        pending = mk(lo_i, "low", None)
    return SwingResult(swings, pending)

"""Shared smoothing primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd


def wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA), as used by RSI, ATR and ADX.

    Seeded with the simple mean of the first ``period`` valid values, then
    ``s_t = s_{t-1} + (x_t - s_{t-1}) / period``. Leading NaNs are skipped;
    a NaN inside the series holds the previous value. Output is NaN until the
    seed window is complete.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    values = series.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < period:
        return pd.Series(out, index=series.index, name=series.name)
    start = valid[0]
    seed_end = start + period  # exclusive
    window = values[start:seed_end]
    if np.isnan(window).any():
        # Gaps in the seed window: seed on the first `period` valid values.
        seed_end = valid[period - 1] + 1
        window = values[valid[:period]]
    prev = float(np.mean(window))
    out[seed_end - 1] = prev
    for i in range(seed_end, len(values)):
        x = values[i]
        if not np.isnan(x):
            prev = prev + (x - prev) / period
        out[i] = prev
    return pd.Series(out, index=series.index, name=series.name)


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division returning NaN where the denominator is 0 or NaN."""
    den = den.where(den != 0)
    return num / den

"""Volume indicators: OBV, Relative Volume."""

from __future__ import annotations

import numpy as np
import pandas as pd

from monea.indicators._smoothing import safe_divide


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume, starting at 0 on the first bar."""
    direction = np.sign(df["Close"].diff()).fillna(0.0)
    return (direction * df["Volume"]).cumsum().rename("obv")


def relative_volume(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume divided by the mean of the *previous* ``period`` bars.

    Excluding the current bar from the baseline keeps a volume spike from
    diluting its own measurement. Zero baseline -> NaN.
    """
    baseline = volume.shift(1).rolling(period, min_periods=period).mean()
    return safe_divide(volume, baseline).rename("rvol")

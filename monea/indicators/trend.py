"""Trend indicators: SMA, EMA, ADX/DMI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from monea.indicators._smoothing import wilder_smooth
from monea.indicators.volatility import true_range


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average; NaN until ``period`` observations exist."""
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average with ``alpha = 2 / (period + 1)``.

    Uses the recursive form (``adjust=False``) and suppresses output until
    ``period`` observations exist, so the seed's influence has decayed.
    """
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Wilder's Directional Movement System.

    Returns columns ``plus_di``, ``minus_di``, ``dx`` and ``adx``.
    ``+DM = up`` if ``up > down`` and ``up > 0`` (else 0), symmetrically for ``-DM``,
    where ``up = High_t - High_{t-1}`` and ``down = Low_{t-1} - Low_t``.
    """
    high, low = df["High"], df["Low"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    plus_dm.iloc[0] = np.nan
    minus_dm.iloc[0] = np.nan

    tr = true_range(df)
    tr.iloc[0] = np.nan  # first bar has no previous close; keep windows aligned
    atr_ = wilder_smooth(tr, period)
    plus_di = 100 * wilder_smooth(plus_dm, period) / atr_.where(atr_ > 0)
    minus_di = 100 * wilder_smooth(minus_dm, period) / atr_.where(atr_ > 0)

    di_sum = plus_di + minus_di
    dx = 100 * (plus_di - minus_di).abs() / di_sum.where(di_sum > 0)
    dx = dx.where(~(di_sum == 0), 0.0)
    return pd.DataFrame(
        {"plus_di": plus_di, "minus_di": minus_di, "dx": dx, "adx": wilder_smooth(dx, period)},
        index=df.index,
    )

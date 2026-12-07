"""Volatility indicators: True Range, ATR, Bollinger Bands."""

from __future__ import annotations

import pandas as pd

from monea.indicators._smoothing import safe_divide, wilder_smooth


def true_range(df: pd.DataFrame) -> pd.Series:
    """``max(H-L, |H-C_prev|, |L-C_prev|)``; the first bar uses ``H-L``."""
    prev_close = df["Close"].shift(1)
    ranges = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1, skipna=True).rename("tr")


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range with Wilder smoothing."""
    return wilder_smooth(true_range(df), period).rename("atr")


def bollinger_bands(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands using the population standard deviation (as Bollinger specifies).

    Returns ``middle``, ``upper``, ``lower``, ``percent_b`` and ``bandwidth``.
    """
    middle = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
            "percent_b": safe_divide(close - lower, upper - lower),
            "bandwidth": safe_divide(upper - lower, middle),
        },
        index=close.index,
    )

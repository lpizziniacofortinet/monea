"""Momentum indicators: RSI, MACD."""

from __future__ import annotations

import numpy as np
import pandas as pd

from monea.indicators._smoothing import wilder_smooth
from monea.indicators.trend import ema


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI.

    Edge cases: no losses in the window -> 100, no gains -> 0, flat -> 50.
    The first value appears at position ``period`` (``period`` price changes).
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = wilder_smooth(gain, period)
    avg_loss = wilder_smooth(loss, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100 - 100 / (1 + rs)
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    out = out.where(avg_gain.notna() & avg_loss.notna())
    return out.rename("rsi")


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line (EMA fast - EMA slow), signal line (EMA of MACD) and histogram."""
    if fast >= slow:
        raise ValueError("fast period must be shorter than slow period")
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "histogram": line - sig}, index=close.index)

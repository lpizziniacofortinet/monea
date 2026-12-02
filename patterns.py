"""Backward-compatible API and entry point for Monea v0.1.

``python patterns.py TICKER`` still works and now runs the full engine.
Every public v0.1 function is kept, implemented on top of the new modules.
New code should use :mod:`monea` directly; in particular
:func:`suggest_action` is the v0.1 vote and is superseded by the confluence
engine (``monea.analyze(df).signal``).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from monea.cli import main as _cli_main
from monea.indicators import rsi as _rsi
from monea.indicators import sma as _sma
from monea.patterns.harmonic import classify_points


def download_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Validated, adjusted daily OHLCV (flat columns) for ``ticker``."""
    from monea.data import load_ohlcv

    return load_ohlcv(ticker, period, "1d")[0]


def detect_key_points(prices, percent: float = 0.05) -> list[int]:
    """Indices of confirmed alternating swing points on a close-only series."""
    from monea.config import SwingConfig
    from monea.patterns.swing import detect_swings

    p = np.ravel(np.asarray(prices, dtype=float))
    df = pd.DataFrame({"High": p, "Low": p, "Close": p}, index=pd.RangeIndex(len(p)))
    res = detect_swings(df, SwingConfig(method="percent", percent=percent))
    return [s.index for s in res.swings]


def detect_harmonic_pattern(prices, tolerance: float = 0.04) -> str | None:
    """Classify five X-A-B-C-D prices; returns e.g. ``'Bullish Gartley'`` or ``None``.

    Uses the spec-based engine (direction from the XA leg, D ratio required).
    """
    p = np.ravel(np.asarray(prices, dtype=float))
    if len(p) < 5:
        return None
    matches = classify_points(p[-5:], tolerance)
    if not matches:
        return None
    best = matches[0]
    return f"{best.direction.title()} {best.spec}"


def detect_moving_average_crossover(data: pd.DataFrame, short: int = 50, long: int = 200) -> str | None:
    """'Bullish MA Crossover' / 'Bearish MA Crossover' if the SMAs crossed on the last bar."""
    if len(data) < long + 2:
        return None
    s, l_ = _sma(data["Close"], short), _sma(data["Close"], long)
    if s.iloc[-2:].isna().any() or l_.iloc[-2:].isna().any():
        return None
    if s.iloc[-1] > l_.iloc[-1] and s.iloc[-2] <= l_.iloc[-2]:
        return "Bullish MA Crossover"
    if s.iloc[-1] < l_.iloc[-1] and s.iloc[-2] >= l_.iloc[-2]:
        return "Bearish MA Crossover"
    return None


def calculate_rsi(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder RSI of ``data['Close']`` (v0.1 used a simple average)."""
    return _rsi(data["Close"], period)


def detect_rsi_pattern(rsi: pd.Series, overbought: float = 70, oversold: float = 30) -> str | None:
    """'Bearish RSI' above ``overbought``, 'Bullish RSI' below ``oversold`` (last value)."""
    if rsi.dropna().empty or np.isnan(rsi.iloc[-1]):
        return None
    if rsi.iloc[-1] > overbought:
        return "Bearish RSI"
    if rsi.iloc[-1] < oversold:
        return "Bullish RSI"
    return None


def suggest_action(patterns: list[str | None]) -> str:
    """v0.1 vote: BUY/SELL/HOLD from pattern names. Superseded by the confluence engine."""
    labels = [p for p in patterns if p]
    buy = any(p.startswith("Bullish") for p in labels)
    sell = any(p.startswith("Bearish") for p in labels)
    if buy and sell:
        return "HOLD"
    return "SELL" if sell else "BUY" if buy else "HOLD"


def describe_patterns(patterns: list[str | None]) -> str:
    found = [p for p in patterns if p]
    return "Detected patterns: " + ", ".join(found) + "." if found else "No significant patterns detected."


def analyze(ticker: str) -> None:
    """Print the full v2 analysis for ``ticker`` and save a chart (v0.1 signature)."""
    _cli_main([ticker, "--plot", "."])


if __name__ == "__main__":
    sys.exit(_cli_main())

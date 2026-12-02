"""Backward-compatible entry point for Monea v0.1.

``python patterns.py TICKER`` still works and now runs the full v0.2 engine.
The old helper functions are kept as thin wrappers over the new modules; new
code should import from :mod:`monea` directly.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from monea.cli import main as _cli_main
from monea.indicators import rsi as _rsi
from monea.patterns.harmonic import classify_points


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


def detect_key_points(prices, percent: float = 0.05) -> list[int]:
    """Indices of confirmed alternating swing points on a close-only series."""
    from monea.config import SwingConfig
    from monea.patterns.swing import detect_swings

    p = np.ravel(np.asarray(prices, dtype=float))
    df = pd.DataFrame({"High": p, "Low": p, "Close": p}, index=pd.RangeIndex(len(p)))
    res = detect_swings(df, SwingConfig(method="percent", percent=percent))
    return [s.index for s in res.swings]


def calculate_rsi(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder RSI of ``data['Close']`` (v0.1 used a simple average)."""
    return _rsi(data["Close"], period)


if __name__ == "__main__":
    sys.exit(_cli_main())

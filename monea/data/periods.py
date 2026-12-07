"""yfinance-style period strings (``6mo``, ``2y``, ``30d``, ``max``) as calendar days."""

from __future__ import annotations

import re

import pandas as pd

_PERIOD = re.compile(r"^(\d+)(d|wk|mo|y)$")
_DAYS = {"d": 1, "wk": 7, "mo": 30.4, "y": 365.25}
MAX_DAYS = 365.25 * 50


def period_days(period: str, today: pd.Timestamp | None = None) -> float:
    """Approximate calendar days covered by ``period``."""
    if period == "max":
        return MAX_DAYS
    if period == "ytd":
        now = today or pd.Timestamp.today()
        return float((now.normalize() - pd.Timestamp(year=now.year, month=1, day=1)).days or 1)
    m = _PERIOD.match(period)
    if not m:
        raise ValueError(f"Unsupported period {period!r} (examples: 6mo, 2y, 30d, max)")
    return int(m.group(1)) * _DAYS[m.group(2)]

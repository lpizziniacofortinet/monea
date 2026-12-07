"""Synthetic market data for demos and offline use.

:class:`DemoProvider` invents deterministic OHLCV for any symbol: the same
ticker always produces the same series, with regime switches (trending up,
down, sideways) so every part of the engine has something to find. Use it via
``--demo`` on any command. **None of these prices are real.**
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from monea.data.periods import period_days


def _calendar_days(period: str) -> float:
    return min(period_days(period), 365.25 * 20)


DEMO_NOTICE = "Synthetic demo prices: invented by Monea, not real market data"


def demo_loader(ticker: str, period: str, interval: str):
    """``load_ohlcv`` with :class:`DemoProvider`, flagging every result as synthetic."""
    from monea.data.providers import load_ohlcv

    df, report = load_ohlcv(ticker, period, interval, provider=DemoProvider())
    report.issues.insert(0, DEMO_NOTICE)
    return df, report


class DemoProvider:
    """Deterministic synthetic prices, shaped like a yfinance download."""

    end = pd.Timestamp("2026-12-04")

    def fetch(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        days = _calendar_days(period)
        if interval == "1wk":
            idx = pd.date_range(end=self.end, periods=max(int(days / 7), 1), freq="W-FRI")
        elif interval == "1d":
            idx = pd.bdate_range(end=self.end, periods=max(int(days * 252 / 365.25), 1))
        elif interval == "1h":
            sessions = pd.bdate_range(end=self.end, periods=max(int(days * 252 / 365.25), 1))
            idx = pd.DatetimeIndex([d + pd.Timedelta(hours=14, minutes=30) + pd.Timedelta(hours=h)
                                    for d in sessions for h in range(7)])
        else:
            raise ValueError(f"Demo data supports 1h, 1d and 1wk bars, not {interval!r}")
        n = len(idx)
        scale = {"1h": 0.35, "1d": 1.0, "1wk": 2.2}[interval]
        rng = np.random.default_rng(zlib.crc32(ticker.upper().encode()))
        regimes = rng.choice([0.0025, 0.0015, 0.0, -0.0015, -0.0025], size=n // 120 + 1)
        mu = np.repeat(regimes, 120)[:n] * scale
        vol = rng.uniform(0.010, 0.022) * scale
        start = rng.uniform(20, 400)
        close = start * np.exp(np.cumsum(mu + rng.normal(0, vol, n)))
        open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, vol / 4, n))
        wick = np.abs(rng.normal(0, vol / 2, n)) * close
        return pd.DataFrame(
            {
                "Open": open_,
                "High": np.maximum(open_, close) + wick,
                "Low": np.minimum(open_, close) - wick,
                "Close": close,
                "Volume": rng.integers(300_000, 3_000_000, n).astype(float),
            },
            index=idx,
        )

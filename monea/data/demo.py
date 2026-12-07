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


_SECTORS = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
_MARKETS = {"SPY", "^GSPC", "^GDAXI", "FTSEMIB.MI", "^FCHI", "^FTSE", "^IBEX", "^AEX", "^SSMI", "^GSPTSE",
            "^HSI", "^N225"}


def _seed(name: str) -> int:
    return zlib.crc32(name.upper().encode())


class DemoProvider:
    """Deterministic synthetic prices, shaped like a yfinance download.

    Returns are built like real ones: every stock = beta x a shared market factor
    + beta x its sector's factor + its own noise and trend regimes. Market symbols
    (SPY, ^GDAXI, ...) return the market factor and sector ETFs (XLK, ...) the
    market plus their sector factor, so relative-strength and correlation views
    have real structure to find. Factors live on one fixed calendar, so the same
    date gets the same market move whatever period is requested.
    """

    end = pd.Timestamp("2026-12-04")
    _years = 20

    def _calendar(self, interval: str) -> pd.DatetimeIndex:
        days = 365.25 * self._years
        if interval == "1wk":
            return pd.date_range(end=self.end, periods=int(days / 7), freq="W-FRI")
        sessions = pd.bdate_range(end=self.end, periods=int(days * 252 / 365.25))
        if interval == "1d":
            return sessions
        if interval == "1h":
            recent = sessions[-int(2.5 * 252):]  # hourly history is short, like Yahoo's
            return pd.DatetimeIndex([d + pd.Timedelta(hours=14, minutes=30) + pd.Timedelta(hours=h)
                                     for d in recent for h in range(7)])
        raise ValueError(f"Demo data supports 1h, 1d and 1wk bars, not {interval!r}")

    def _factor(self, name: str, n: int, vol: float) -> np.ndarray:
        return np.random.default_rng(_seed("__factor__" + name)).normal(0, vol, n)

    def fetch(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        cal = self._calendar(interval)
        scale = {"1h": 0.35, "1d": 1.0, "1wk": 2.2}[interval]
        n_all = len(cal)
        t = ticker.upper()
        rng = np.random.default_rng(_seed(t))
        market = self._factor("market", n_all, 0.009 * scale) + 0.0003 * scale
        if t in _MARKETS:
            r = market
        elif t in _SECTORS:
            r = rng.uniform(0.8, 1.2) * market + self._factor(t, n_all, 0.007 * scale)
        else:
            sector = _SECTORS[_seed(t) % len(_SECTORS)]
            regimes = rng.choice([0.0025, 0.0015, 0.0, -0.0015, -0.0025], size=n_all // 120 + 1)
            drift = np.repeat(regimes, 120)[:n_all] * scale * 0.6
            r = (rng.uniform(0.6, 1.6) * market + rng.uniform(0.3, 1.0) * self._factor(sector, n_all, 0.007 * scale)
                 + rng.normal(0, rng.uniform(0.006, 0.016) * scale, n_all) + drift)
        start_price = rng.uniform(20, 400)
        close_all = start_price * np.exp(np.cumsum(r))
        keep = cal >= self.end - pd.Timedelta(days=_calendar_days(period))
        idx, close = cal[keep], close_all[keep]
        n = len(idx)
        vol = float(np.std(r[keep])) if n > 1 else 0.01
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

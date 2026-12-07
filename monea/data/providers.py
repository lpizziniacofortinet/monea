"""Market data providers.

Acquisition is separated from analysis: providers return raw frames,
:func:`load_ohlcv` validates them, and nothing downstream touches the network.

Price adjustment convention: all OHLC prices are split- and dividend-adjusted
(``auto_adjust=True``), so indicators, swings and levels are mutually consistent.
"""

from __future__ import annotations

import logging
from typing import Protocol

import pandas as pd

from monea.data.validation import ValidationReport, resample_ohlcv, validate_ohlcv
from monea.exceptions import DataProviderError  # noqa: E402  (re-exported)

log = logging.getLogger(__name__)


class DataProvider(Protocol):
    def fetch(self, ticker: str, period: str, interval: str) -> pd.DataFrame: ...


# interval requested -> (native interval to download, resample rule or None)
SUPPORTED_INTERVALS: dict[str, tuple[str, str | None]] = {
    "1h": ("1h", None),
    "4h": ("1h", "4h"),
    "1d": ("1d", None),
    "1wk": ("1wk", None),
}


class YFinanceProvider:
    """Yahoo Finance via ``yfinance``. Intraday history is limited to ~730 days."""

    def fetch(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover
            raise DataProviderError("yfinance is not installed") from exc
        try:
            raw = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        except Exception as exc:  # yfinance raises a wide variety of errors
            raise DataProviderError(f"Download failed for {ticker}: {exc}") from exc
        if raw is None or raw.empty:
            raise DataProviderError(
                f"No data for {ticker} (period={period}, interval={interval}); "
                "check the symbol and that the period is allowed for this interval"
            )
        return raw


def load_ohlcv(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
    provider: DataProvider | None = None,
    cache: bool = True,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Download (through the on-disk cache unless ``cache=False``), validate and resample OHLCV data.

    An explicit ``provider`` is used as given, without the cache.
    """
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(f"Unsupported interval {interval!r}; use one of {list(SUPPORTED_INTERVALS)}")
    native, rule = SUPPORTED_INTERVALS[interval]
    if provider is None:
        provider = YFinanceProvider()
        if cache:
            from monea.data.cache import CachedProvider, cache_dir

            provider = CachedProvider(provider, cache_dir())
    log.info("fetching data", extra={"ctx": {"ticker": ticker, "period": period, "interval": interval}})
    raw = provider.fetch(ticker, period, native)
    df, report = validate_ohlcv(raw, ticker=ticker)
    for issue in report.issues:
        log.warning("data repaired", extra={"ctx": {"ticker": ticker, "issue": issue}})
    if rule:
        df = resample_ohlcv(df, rule)
        report.add(f"Resampled {native} bars to {interval}")
        report.rows_out = len(df)
    return df, report

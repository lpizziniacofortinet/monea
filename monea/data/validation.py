"""OHLCV normalisation and validation.

All analysis assumes a DataFrame with a sorted, unique ``DatetimeIndex`` and
float columns ``Open, High, Low, Close, Volume``. This module converts raw
provider output into that shape and records every repair it makes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]
OHLCV = [*OHLC, "Volume"]


from monea.exceptions import DataValidationError  # noqa: E402  (re-exported)


@dataclass
class ValidationReport:
    rows_in: int = 0
    rows_out: int = 0
    issues: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.issues.append(msg)


def normalize_columns(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Flatten yfinance-style MultiIndex columns and standardise names.

    yfinance returns ``(Price, Ticker)`` MultiIndex columns even for a single
    ticker in recent versions, and ``(Ticker, Price)`` when ``group_by='ticker'``.
    Both layouts are handled.
    """
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        price_level = None
        for level in range(df.columns.nlevels):
            values = {str(v).title() for v in df.columns.get_level_values(level)}
            if "Close" in values:
                price_level = level
                break
        if price_level is None:
            raise DataValidationError("MultiIndex columns contain no 'Close' field")
        other = [lvl for lvl in range(df.columns.nlevels) if lvl != price_level]
        for lvl in other:
            keys = list(dict.fromkeys(df.columns.get_level_values(lvl)))
            if len(keys) == 1:
                df = df.droplevel(lvl, axis=1)
            elif ticker is not None and ticker in keys:
                df = df.xs(ticker, axis=1, level=lvl)
            else:
                raise DataValidationError(
                    f"Data contains several tickers {keys}; specify which one to use"
                )
            # Levels shift after dropping; only one non-price level is expected.
            break
    df.columns = [str(c).strip().title() for c in df.columns]
    return df


def validate_ohlcv(
    df: pd.DataFrame, ticker: str | None = None
) -> tuple[pd.DataFrame, ValidationReport]:
    """Return a cleaned OHLCV frame and a report of what was changed.

    Rules:
    * index converted to ``DatetimeIndex``, sorted, duplicates keep the last row
    * non-numeric / non-finite / non-positive prices -> row dropped
    * bars violating ``Low <= min(Open, Close)`` and ``High >= max(Open, Close)``
      -> row dropped (corrupt bar; repairing would invent data)
    * missing volume -> 0 (indices often report none); infinite or negative volume -> row dropped
    """
    report = ValidationReport(rows_in=len(df))
    if df is None or df.empty:
        raise DataValidationError("No data returned")

    df = normalize_columns(df, ticker)
    missing = [c for c in OHLC if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
        report.add("Volume column missing; filled with 0")
    df = df[OHLCV].apply(pd.to_numeric, errors="coerce").astype(float)

    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("Index cannot be parsed as datetimes") from exc
    df.index.name = "Date"

    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
        report.add("Index was not sorted; sorted ascending")
    dup = df.index.duplicated(keep="last")
    if dup.any():
        report.add(f"Dropped {int(dup.sum())} duplicated timestamps (kept last)")
        df = df[~dup]

    prices = df[OHLC]
    bad_price = ~np.isfinite(prices).all(axis=1) | (prices <= 0).any(axis=1)
    if bad_price.any():
        report.add(f"Dropped {int(bad_price.sum())} rows with missing or non-positive prices")
        df = df[~bad_price]

    body_hi = df[["Open", "Close"]].max(axis=1)
    body_lo = df[["Open", "Close"]].min(axis=1)
    inconsistent = (df["High"] < body_hi - 1e-9) | (df["Low"] > body_lo + 1e-9)
    if inconsistent.any():
        report.add(f"Dropped {int(inconsistent.sum())} rows with inconsistent High/Low")
        df = df[~inconsistent]

    vol_nan = df["Volume"].isna()
    if vol_nan.any():
        report.add(f"Filled {int(vol_nan.sum())} missing volume values with 0")
        df = df.assign(Volume=df["Volume"].fillna(0.0))
    bad_vol = ~np.isfinite(df["Volume"]) | (df["Volume"] < 0)
    if bad_vol.any():
        report.add(f"Dropped {int(bad_vol.sum())} rows with infinite or negative volume")
        df = df[~bad_vol]

    if df.empty:
        raise DataValidationError("No valid rows left after validation")
    report.rows_out = len(df)
    return df, report


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate OHLCV bars to a coarser timeframe (e.g. ``'4h'``).

    Bars are labelled by their start time and only built from bars that exist,
    so empty buckets (nights, weekends) are dropped rather than forward-filled.
    Intraday buckets start at each day's first bar, so tickers trading the same
    session get the same bar times whatever time zone their data arrives in.
    """
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    step = pd.Timedelta(rule)
    if step < pd.Timedelta(days=1) and len(df):
        # Intraday: anchor each day's buckets on that day's first bar (the session open), not on
        # midnight of whatever time zone the index happens to be in. Midnight anchoring put a
        # ticker delivered in UTC on different 4h boundaries from one delivered in New York time
        # (09:30-13:30 ET vs 07:00-11:00 ET), so the two could no longer be compared bar by bar.
        idx = df.index
        day = idx.normalize()
        first = pd.Series(idx, index=idx).groupby(day).transform("min")
        label = first + ((idx - first) // step) * step
        out = df.groupby(pd.DatetimeIndex(label, name=idx.name)).agg(agg)
        return out.dropna(subset=["Close"])
    out = df.resample(rule, label="left", closed="left").agg(agg)
    return out.dropna(subset=["Close"])

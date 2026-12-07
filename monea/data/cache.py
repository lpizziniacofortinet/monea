"""On-disk cache in front of a data provider.

Files live in ``<monea home>/cache/<interval>/<TICKER>.csv.gz`` with a small JSON
sidecar. Rules:

* **Fresh enough:** if the last download is younger than ``max_age`` (6 hours for
  daily/weekly bars, 15 minutes for intraday), the cache is served without any
  network call.
* **Incremental:** otherwise only recent bars are downloaded and merged; the new
  download wins where timestamps overlap.
* **Adjustment changes:** prices are dividend/split adjusted, so a new dividend or
  split rewrites the past. If overlapping closes disagree by more than
  ``adjust_tolerance``, the whole history is downloaded again, so one consistent
  adjustment is used throughout.
* **Weekly full refresh** regardless, as a safety net for adjustments that fall
  outside the overlap.
* **Longer history requested than cached:** full download for the new period.
* **Corrupt or unreadable files** are ignored and replaced.

Writes are atomic (temporary file + rename). Demo data is never cached.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from monea.data.periods import period_days
from monea.data.providers import DataProvider
from monea.data.validation import OHLCV, DataValidationError, normalize_columns

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
FULL_REFRESH = pd.Timedelta(days=7)
_SAFE = re.compile(r"[^A-Za-z0-9._\-=^]")
# Short re-download windows for incremental refresh, by native interval.
_RECENT = {"1h": "5d", "1d": "1mo", "1wk": "6mo"}
_MAX_AGE = {"1h": pd.Timedelta(minutes=15), "1d": pd.Timedelta(hours=6), "1wk": pd.Timedelta(hours=6)}


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


@dataclass
class CacheStats:
    hits: int = 0
    incremental: int = 0
    full: int = 0


class CachedProvider:
    """Wraps any :class:`DataProvider` with the on-disk cache described above."""

    def __init__(
        self,
        inner: DataProvider,
        root: Path,
        now: Callable[[], pd.Timestamp] = _utcnow,
        full_refresh: pd.Timedelta = FULL_REFRESH,
        adjust_tolerance: float = 1e-3,
    ) -> None:
        self.inner = inner
        self.root = Path(root)
        self.now = now
        self.full_refresh = full_refresh
        self.adjust_tolerance = adjust_tolerance
        self.stats = CacheStats()

    # ---- files -------------------------------------------------------------
    def _paths(self, ticker: str, interval: str) -> tuple[Path, Path]:
        name = _SAFE.sub("_", ticker.upper()).lstrip(".") or "_"  # no separators, no hidden files
        d = self.root / interval
        return d / f"{name}.csv.gz", d / f"{name}.json"

    def _read(self, ticker: str, interval: str) -> tuple[pd.DataFrame, dict] | None:
        data_p, meta_p = self._paths(ticker, interval)
        if not data_p.exists() or not meta_p.exists():
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("version") != FORMAT_VERSION or meta.get("ticker") != ticker.upper():
                return None
            df = pd.read_csv(data_p, index_col=0, parse_dates=[0])
            if list(df.columns) != OHLCV or df.empty:
                return None
            if meta.get("tz"):
                df.index = df.index.tz_localize("UTC").tz_convert(meta["tz"]) if df.index.tz is None else df.index
            return df, meta
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("ignoring unreadable cache file", extra={"ctx": {"ticker": ticker, "error": str(exc)}})
            return None

    def _write(self, ticker: str, interval: str, df: pd.DataFrame, meta: dict) -> None:
        data_p, meta_p = self._paths(ticker, interval)
        data_p.parent.mkdir(parents=True, exist_ok=True)
        tz = str(df.index.tz) if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None else None
        out = df.copy()
        if tz:
            out.index = out.index.tz_convert("UTC").tz_localize(None)
        for target, writer in ((data_p, lambda p: out.to_csv(p, compression="gzip")),
                               (meta_p, lambda p: Path(p).write_text(json.dumps({**meta, "tz": tz}),
                                                                     encoding="utf-8"))):
            fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=target.suffix)
            os.close(fd)
            try:
                writer(tmp)
                os.replace(tmp, target)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    # ---- fetching ----------------------------------------------------------
    def _download(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        raw = self.inner.fetch(ticker, period, interval)
        df = normalize_columns(raw, ticker)
        missing = [c for c in ("Open", "High", "Low", "Close") if c not in df.columns]
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")
        if "Volume" not in df.columns:
            df["Volume"] = 0.0
        df = df[OHLCV].apply(pd.to_numeric, errors="coerce")
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df

    def _full(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        df = self._download(ticker, period, interval)
        now = self.now().isoformat()
        self._write(ticker, interval, df, {"version": FORMAT_VERSION, "ticker": ticker.upper(),
                                           "period_days": period_days(period), "full_at": now, "last_at": now})
        self.stats.full += 1
        log.info("cache: full download", extra={"ctx": {"ticker": ticker, "interval": interval, "period": period}})
        return df

    def _slice(self, df: pd.DataFrame, period: str) -> pd.DataFrame:
        days = period_days(period)
        if days >= 365.25 * 49:
            return df
        last = df.index.max()
        return df[df.index >= last - pd.Timedelta(days=days)]

    def fetch(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        now = self.now()
        cached = self._read(ticker, interval)
        if cached is None:
            return self._slice(self._full(ticker, period, interval), period)
        df, meta = cached
        want_days, have_days = period_days(period), float(meta.get("period_days", 0))
        full_at = pd.Timestamp(meta["full_at"])
        last_at = pd.Timestamp(meta["last_at"])
        if want_days > have_days * 1.001 or now - full_at > self.full_refresh:
            longest = period if want_days >= have_days else _days_to_period(have_days)
            return self._slice(self._full(ticker, longest, interval), period)
        if now - last_at <= _MAX_AGE.get(interval, pd.Timedelta(hours=6)):
            self.stats.hits += 1
            log.info("cache: hit", extra={"ctx": {"ticker": ticker, "interval": interval}})
            return self._slice(df, period)

        recent = self._download(ticker, _RECENT.get(interval, "1mo"), interval)
        overlap = df.index.intersection(recent.index)
        if len(overlap):
            old, new = df.loc[overlap, "Close"], recent.loc[overlap, "Close"]
            drift = ((new - old).abs() / old.abs()).max()
            if pd.notna(drift) and drift > self.adjust_tolerance:
                log.info("cache: adjustment changed, full download",
                         extra={"ctx": {"ticker": ticker, "max_close_change": round(float(drift), 5)}})
                return self._slice(self._full(ticker, _days_to_period(have_days), interval), period)
        merged = pd.concat([df[~df.index.isin(recent.index)], recent]).sort_index()
        self._write(ticker, interval, merged, {**meta, "last_at": now.isoformat()})
        self.stats.incremental += 1
        log.info("cache: incremental update", extra={"ctx": {"ticker": ticker, "new_rows": len(recent)}})
        return self._slice(merged, period)


def _days_to_period(days: float) -> str:
    """Smallest yfinance period string covering ``days``."""
    if days >= 365.25 * 49:
        return "max"
    years = int(-(-days // 365.25))
    return f"{years}y" if days > 60 else f"{int(days) + 1}d"


def cache_dir() -> Path:
    from monea.paths import monea_home

    return monea_home() / "cache"


def cache_info(root: Path | None = None) -> dict[str, object]:
    root = root or cache_dir()
    files = list(root.glob("*/*.csv.gz")) if root.exists() else []
    return {"path": str(root), "series": len(files), "bytes": sum(f.stat().st_size for f in files)}


def clear_cache(root: Path | None = None) -> int:
    root = root or cache_dir()
    n = len(list(root.glob("*/*.csv.gz"))) if root.exists() else 0
    if root.exists():
        shutil.rmtree(root)
    return n

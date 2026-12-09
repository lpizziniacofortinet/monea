"""Forward-test journal: every actionable signal from now on, scored once its outcome is known.

The calibration measures the past; this measures signals Monea gives from the
day you start using it, on prices nobody could have looked at in advance.

* :func:`record` is called by each scan (CLI and GUI). It appends every
  actionable signal with its bar date, score, risk plan, Monea version and
  settings hash. A signal that stays in place counts once: a ticker is logged
  again in the same direction only after ``horizon`` bars have passed.
* :func:`score` fills in the outcome once ``horizon`` bars exist after the
  signal's bar: the return, the return beyond the market, and whether the
  target or the stop was touched first. Nothing is filled in earlier.
* :func:`summary` reports the results per settings hash, with block-bootstrap
  intervals, next to what the calibration's history would have led you to
  expect for the same scores.

The journal lives in ``<monea home>/journal.csv.gz`` (synthetic ``--demo``
runs: ``journal-demo.csv.gz``). Nothing leaves the machine.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from monea import __version__
from monea.config import MoneaConfig
from monea.paths import monea_home

COLUMNS = [
    "logged_at", "bar_date", "ticker", "interval", "direction", "score", "entry", "stop", "target", "market",
    "monea_version", "config_hash", "horizon",
    "scored_at", "outcome_date", "ret", "exc", "first_hit",
]
OUTCOME = ["scored_at", "outcome_date", "ret", "exc", "first_hit"]

Loader = Callable[[str, str, str], tuple[pd.DataFrame, Any]]


def journal_path(demo: bool = False) -> Path:
    return monea_home() / ("journal-demo.csv.gz" if demo else "journal.csv.gz")


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialise read-modify-write between a CLI scan and the GUI (POSIX advisory lock)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(path.suffix + ".lock"), "w") as fh:
        try:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - not POSIX
            pass
        yield


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        df = pd.read_csv(fh, dtype={"ticker": str, "first_hit": str, "config_hash": str})
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    for c in ("logged_at", "bar_date", "ticker", "interval", "direction", "market", "monea_version",
              "config_hash", "scored_at", "outcome_date", "first_hit"):
        df[c] = df[c].astype(object)  # empty columns read back as float; outcomes are written as text
    return df[COLUMNS]


def _save(df: pd.DataFrame, path: Path) -> None:
    buf = io.StringIO()
    df[COLUMNS].to_csv(buf, index=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".journal-", suffix=".csv.gz")
    with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    os.replace(tmp, path)


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).isoformat()


def record(items: Sequence[Any], cfg: MoneaConfig, interval: str, path: Path,
           now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> int:
    """Append the actionable signals of a scan (``ScanItem``s). Returns how many were logged."""
    from monea.calibration.store import config_hash
    from monea.market.relative import benchmarks_for

    horizon = cfg.journal.horizon
    chash = config_hash(cfg)
    rows = []
    with _locked(path):
        log = load(path)
        for item in items:
            a = item.analysis
            s = a.signal
            if not s.actionable or a.risk is None:
                continue
            bar = pd.Timestamp(item.df.index[-1])
            same = log[(log["ticker"] == item.ticker) & (log["interval"] == interval)
                       & (log["direction"] == s.direction) & (log["config_hash"] == chash)]
            if not same.empty:
                last = pd.Timestamp(same["bar_date"].iloc[-1])
                last = last.tz_convert(bar.tz) if bar.tz is not None and last.tz is not None else last
                if int((item.df.index > last).sum()) < horizon:
                    continue  # the same signal is still in place: count it once
            market = benchmarks_for(item.ticker, cfg.relative).market if cfg.relative.enabled else None
            rows.append({"logged_at": now().isoformat(timespec="seconds"), "bar_date": _iso(bar),
                         "ticker": item.ticker, "interval": interval, "direction": s.direction,
                         "score": round(float(s.score), 2), "entry": a.risk.entry, "stop": a.risk.stop,
                         "target": a.risk.target, "market": market or cfg.relative.market,
                         "monea_version": __version__, "config_hash": chash, "horizon": horizon})
        if rows:
            _save(pd.concat([log, pd.DataFrame(rows)], ignore_index=True), path)
    return len(rows)


def _outcome(row: pd.Series, df: pd.DataFrame, market: pd.Series | None) -> dict[str, Any] | None:
    """Outcome of one entry, or ``None`` while fewer than ``horizon`` bars follow its bar."""
    from monea.calibration.dataset import _first_hit

    h = int(row["horizon"])
    bar = pd.Timestamp(row["bar_date"])
    idx = df.index
    if idx.tz is not None and bar.tz is None:
        bar = bar.tz_localize(idx.tz)
    elif idx.tz is not None:
        bar = bar.tz_convert(idx.tz)
    i = int(idx.searchsorted(bar))
    if i >= len(idx) or idx[i] != bar or i + h >= len(idx):
        return None
    close = df["Close"].to_numpy(float)
    ret = close[i + h] / close[i] - 1
    if market is None:
        return None  # benchmark not loaded (yet): keep waiting rather than finalise without it
    m = market.reindex(idx).ffill(limit=3).to_numpy(float)
    if not (np.isfinite(m[i]) and np.isfinite(m[i + h])):
        return None  # the benchmark has no price on these bars yet: keep waiting
    exc = ret - (m[i + h] / m[i] - 1)
    hit = _first_hit(row["direction"], float(row["stop"]), float(row["target"]),
                     df["High"].to_numpy(float)[i + 1: i + h + 1], df["Low"].to_numpy(float)[i + 1: i + h + 1])
    return {"outcome_date": _iso(idx[i + h]), "ret": ret, "exc": exc, "first_hit": hit}


def score(path: Path, loader: Loader, now: Callable[[], datetime] = lambda: datetime.now(UTC),
          progress: Callable[[int, int, str], None] | None = None) -> tuple[int, int]:
    """Fill in outcomes that are now known. Returns ``(newly scored, still waiting)``."""
    with _locked(path):
        log = load(path)
        todo = log[log["scored_at"].isna()]
        if todo.empty:
            return 0, 0
        cache: dict[tuple[str, str], pd.DataFrame | None] = {}
        today = now()
        oldest = pd.to_datetime(todo["bar_date"], utc=True).min()
        age_days = (pd.Timestamp(today).tz_convert("UTC") - oldest).days if pd.notna(oldest) else 0

        def period_for(interval: str) -> str:
            # Far enough back to include the oldest pending signal (with room for its horizon).
            if interval in ("1h", "4h"):
                return "2y"  # Yahoo keeps about 730 days of hourly bars; older ones are marked expired
            return "2y" if age_days < 600 else "max"

        def prices(ticker: str, interval: str) -> pd.DataFrame | None:
            if (ticker, interval) not in cache:
                try:
                    cache[(ticker, interval)] = loader(ticker, period_for(interval), interval)[0]
                except Exception:  # noqa: BLE001 - a failed download only delays scoring
                    cache[(ticker, interval)] = None
            return cache[(ticker, interval)]

        done = 0
        for k, (j, row) in enumerate(todo.iterrows(), 1):
            if progress:
                progress(k, len(todo), str(row["ticker"]))
            df = prices(str(row["ticker"]), str(row["interval"]))
            if df is None:
                continue
            if str(row["interval"]) in ("1h", "4h") and pd.Timestamp(row["bar_date"]).tz_localize(None) < (
                    df.index[0].tz_localize(None) if df.index.tz is not None else df.index[0]):
                # Older than the hourly history the provider keeps: it can never be scored now.
                log.at[j, "first_hit"] = "expired"
                log.at[j, "scored_at"] = now().isoformat(timespec="seconds")
                done += 1
                continue
            mkt = prices(str(row["market"]), str(row["interval"])) if isinstance(row["market"], str) else None
            out = _outcome(row, df, None if mkt is None else mkt["Close"])
            if out is None:
                continue
            for c, v in out.items():
                log.at[j, c] = v
            log.at[j, "scored_at"] = now().isoformat(timespec="seconds")
            done += 1
        if done:
            _save(log, path)
        return done, int(log["scored_at"].isna().sum())


@dataclass
class GroupSummary:
    config_hash: str
    interval: str
    horizon: int
    logged: int
    scored: int
    expired: int  # too old to score: the provider no longer has those bars
    first_date: str
    hit: float | None
    hit_ci: tuple[float, float] | None
    mean_exc: float | None
    target_first: float | None
    stop_first: float | None
    history_expected: float | None  # mean historical hit rate of these scores' bands, if a calibration matches


def summary(path: Path, calibration: dict[str, Any] | None = None, runs: int = 1000,
            seed: int = 7) -> list[GroupSummary]:
    """Results per settings hash and interval. Intervals come from a bootstrap over signal dates."""
    from monea.calibration.stats import BlockBootstrap, interval

    log = load(path)
    out = []
    log["horizon"] = pd.to_numeric(log["horizon"], errors="coerce").fillna(20).astype(int)
    for (chash, iv, hz), g in log.groupby(["config_hash", "interval", "horizon"], sort=False):
        expired = int((g["first_hit"] == "expired").sum())
        sc = g[g["scored_at"].notna() & g["exc"].notna()].copy()
        sc["date"] = pd.to_datetime(sc["bar_date"], utc=True)
        sc = sc.sort_values("date")
        sign = np.where(sc["direction"] == "bullish", 1.0, -1.0)
        hits = (sign * sc["exc"].to_numpy(float) > 0).astype(float)
        hit = ci = None
        if len(sc):
            hit = float(hits.mean())
            if len(sc) >= 20:
                boot = BlockBootstrap(sc["date"].to_numpy(), 5, runs, seed)
                lo, hi = interval(boot.run(lambda m, h=hits: [float(m @ h / m.sum())])[:, 0])
                ci = (lo, hi)
        fh = sc["first_hit"]
        expected = None
        if (calibration and calibration.get("config_hash") == chash and iv == "1d"
                and int(calibration.get("horizon", -1)) == int(hz) and len(sc)):
            bands = calibration["display"]["bands"]
            vals = []
            for s in sc["score"].astype(float):
                b = next((b for b in bands if b["lo"] <= s < b["hi"]), bands[-1] if s >= bands[-1]["lo"] else None)
                if b and b.get("direction") and b.get("hit") is not None:
                    vals.append(b["hit"])
            expected = float(np.mean(vals)) if vals else None
        out.append(GroupSummary(
            str(chash), str(iv), int(hz), len(g), len(sc), expired, str(g["bar_date"].min())[:10], hit, ci,
            float(sc["exc"].mean()) if len(sc) else None,
            float((fh == "target").mean()) if len(sc) else None,
            float((fh == "stop").mean()) if len(sc) else None, expected))
    return out


def summary_text(groups: list[GroupSummary], current_hash: str) -> str:
    if not groups:
        return "The journal is empty. Each 'monea scan' adds its actionable signals."
    lines = []
    for g in groups:
        tag = " (current settings)" if g.config_hash == current_hash else ""
        lines.append(f"## Forward test since {g.first_date}, {g.interval} bars, outcome after {g.horizon} bars, "
                     f"settings {g.config_hash}{tag}")
        lines.append(f"- {g.logged} signals logged, {g.scored} with a known outcome"
                     + (f", {g.expired} too old to score (data no longer available)" if g.expired else ""))
        if not g.scored:
            continue
        ci = f" (95% CI {g.hit_ci[0]:.0%}–{g.hit_ci[1]:.0%})" if g.hit_ci else " (interval from 20 outcomes)"
        lines.append(f"- Return beyond the market went the signalled way {g.hit:.0%} of the time{ci}; "
                     f"average {g.mean_exc:+.1%}")
        lines.append(f"- Target first {g.target_first:.0%}, stop first {g.stop_first:.0%}")
        if g.history_expected is not None:
            lines.append(f"- The calibration's history for the same scores: {g.history_expected:.0%}")
    lines.append("\nForward results are few at first: wait for dozens of outcomes before reading much into them.")
    return "\n".join(lines)

"""Company snapshot: current fundamentals, shown for context and never scored (#28).

Free sources give today's figures only, not what was known on each past date
(see ``docs/FUNDAMENTALS_DATA.md``), so nothing here can be tested without
look-ahead. The snapshot therefore stays outside the analysis: it is attached to
a scan result for display and never reaches the confluence score.

Every value keeps its source and date. Missing values stay missing: no zeros,
no estimates. Yahoo data is for personal use only.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from monea.paths import monea_home

log = logging.getLogger(__name__)

SOURCE = "Yahoo Finance"
NOTICE = "Current figures from Yahoo Finance (personal use only). Shown for context; not part of the score."

# (group, label, Yahoo key, kind): kind tells the page how to format the number.
FIELDS: tuple[tuple[str, str, str, str], ...] = (
    ("Valuation", "Market cap", "marketCap", "money"),
    ("Valuation", "Price / earnings (trailing)", "trailingPE", "ratio"),
    ("Valuation", "Price / earnings (forward)", "forwardPE", "ratio"),
    ("Valuation", "Price / book", "priceToBook", "ratio"),
    ("Valuation", "Enterprise value / EBITDA", "enterpriseToEbitda", "ratio"),
    ("Growth", "Revenue growth (year on year)", "revenueGrowth", "pct"),
    ("Growth", "Earnings growth (year on year)", "earningsGrowth", "pct"),
    ("Profitability", "Gross margin", "grossMargins", "pct"),
    ("Profitability", "Operating margin", "operatingMargins", "pct"),
    ("Profitability", "Net margin", "profitMargins", "pct"),
    ("Profitability", "Return on equity", "returnOnEquity", "pct"),
    ("Cash flow", "Free cash flow (12 months)", "freeCashflow", "money"),
    ("Cash flow", "Operating cash flow (12 months)", "operatingCashflow", "money"),
    ("Debt", "Total debt", "totalDebt", "money"),
    ("Debt", "Cash", "totalCash", "money"),
    ("Debt", "Debt / equity", "debtToEquity", "pct100"),
    ("Debt", "Current ratio", "currentRatio", "ratio"),
    ("Analysts (third-party opinion, as reported)", "Analysts covering", "numberOfAnalystOpinions", "count"),
    ("Analysts (third-party opinion, as reported)", "Mean price target", "targetMeanPrice", "price"),
)


@dataclass
class Snapshot:
    ticker: str
    as_of: str  # ISO date the figures were fetched
    source: str = SOURCE
    kind: str = "equity"  # equity, etf, or unknown
    name: str | None = None
    currency: str | None = None  # currency of the financial figures
    values: dict[str, float | None] = field(default_factory=dict)  # Yahoo key -> value or None
    next_earnings: str | None = None
    note: str | None = None  # e.g. why nothing is shown

    def rows(self) -> list[dict[str, Any]]:
        """Display rows in a fixed order; values stay ``None`` when Yahoo has none."""
        return [{"group": g, "label": label, "key": k, "kind": kind, "value": self.values.get(k)}
                for g, label, k, kind in FIELDS]


def _clean(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _next_earnings(calendar: Any) -> str | None:
    dates = calendar.get("Earnings Date") if isinstance(calendar, dict) else None
    if not dates:
        return None
    first = dates[0] if isinstance(dates, list | tuple) else dates
    try:
        return date.fromisoformat(str(first)[:10]).isoformat()
    except ValueError:
        return None


def from_yahoo(ticker: str, info: dict[str, Any], calendar: Any, today: date) -> Snapshot:
    """Build a snapshot from yfinance's ``info`` and ``calendar`` (separated out for testing)."""
    quote = str(info.get("quoteType") or "").upper()
    kind = "etf" if quote in ("ETF", "MUTUALFUND") else "equity" if quote == "EQUITY" else "unknown"
    snap = Snapshot(ticker, today.isoformat(), kind=kind, name=info.get("longName") or info.get("shortName"),
                    currency=info.get("financialCurrency") or info.get("currency"))
    if kind == "etf":
        snap.note = "Fund: company fundamentals don't apply."
        return snap
    snap.values = {k: _clean(info.get(k)) for _, _, k, _ in FIELDS}
    snap.next_earnings = _next_earnings(calendar)
    if not any(v is not None for v in snap.values.values()):
        snap.note = "Yahoo has no fundamentals for this ticker."
    return snap


def _cache_path(ticker: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in ticker.upper()) or "_"
    return monea_home() / "fundamentals" / f"{safe}.json"


def fetch_snapshot(ticker: str, today: date | None = None) -> Snapshot | None:
    """Today's snapshot from Yahoo, cached for the day. ``None`` if it can't be fetched."""
    today = today or datetime.now(UTC).date()
    path = _cache_path(ticker)
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("as_of") == today.isoformat():
            return Snapshot(**cached)
    except (OSError, ValueError, TypeError):
        pass
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        info = t.info or {}
        try:
            calendar = t.calendar
        except Exception:  # noqa: BLE001 - the earnings date is optional
            calendar = None
    except Exception as exc:  # noqa: BLE001 - yfinance raises many kinds of errors
        log.info("no fundamentals for %s: %s", ticker, exc)
        return None
    snap = from_yahoo(ticker, info, calendar, today)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".snap-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(snap), fh)
        os.replace(tmp, path)
    except OSError:
        pass
    return snap


def notice_for(snap: Snapshot) -> str:
    """The line shown above a snapshot, naming its actual source."""
    if snap.source == SOURCE:
        return NOTICE
    if snap.source == "demo":
        return "Demo mode: no company figures for synthetic prices. Not part of the score."
    return f"Figures from {snap.source}. Shown for context; not part of the score."


def demo_snapshot(ticker: str) -> Snapshot:
    return Snapshot(ticker, datetime.now(UTC).date().isoformat(), source="demo", kind="unknown",
                    note="Not available with synthetic demo prices.")


SnapshotSource = Callable[[str], "Snapshot | None"]

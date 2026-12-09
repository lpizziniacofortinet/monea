"""Self-contained HTML watchlist dashboard.

:func:`render_dashboard` turns a list of analyses into one HTML file that works
offline: data, styles, scripts and the charting library are all inlined. The
page ranks the watchlist by confluence score; opening a row shows an
interactive candlestick chart (TradingView Lightweight Charts, Apache-2.0)
and the evidence behind the verdict.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd

from monea import __version__
from monea.config import MoneaConfig
from monea.engine import Analysis
from monea.indicators import ema, rsi
from monea.reporting.report import DISCLAIMER

CHART_BARS = 300
SPARK_BARS = 60


@dataclass
class ScanItem:
    ticker: str
    df: pd.DataFrame
    analysis: Analysis
    snapshot: Any = None  # monea.data.fundamentals.Snapshot: display only, never part of the analysis


def _num(v: Any, digits: int = 4) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def _t(ts: pd.Timestamp) -> int:
    """Epoch seconds. Naive timestamps are explicitly localised to UTC, never to the host's zone,
    because the chart reads numeric times as UTC."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.timestamp())


def _series(values: pd.Series, times: list[int]) -> list[list[float]]:
    return [[t, round(float(v), 4)] for t, v in zip(times, values.to_numpy(), strict=True) if np.isfinite(v)]


def _evidence(e) -> dict[str, Any]:
    return {"category": e.category, "name": e.name, "direction": e.direction,
            "strength": _num(e.strength, 2), "detail": e.detail}


def _relative_payload(a: Analysis, times: list[int], start: int) -> dict[str, Any]:
    r = a.relative
    if r is None:
        return {"available": False, "note": a.relative_note or "no benchmark data"}
    path = r.resid_path.iloc[start:]
    base = 1 + float(path.iloc[0]) if len(path) else 1.0
    return {
        "available": True, "market": r.market, "sector": r.sector, "sectorNote": r.sector_note,
        "betaMarket": _num(r.beta_market, 2), "betaSector": _num(r.beta_sector, 2), "r2": _num(r.r2, 3),
        "r5": _num(r.resid_5), "r20": _num(r.resid_20), "r60": _num(r.resid_60), "z20": _num(r.z_20, 2),
        "idioVol": _num(r.idio_vol, 3), "summary": r.sentence(a.ticker or "the stock"),
        "scored": any(e.category == "relative"
                      for e in [*a.signal.supporting, *a.signal.conflicting, *a.signal.neutral]),
        "path": [[t, round(((1 + float(v)) / base - 1) * 100, 3)] for t, v in zip(times, path, strict=False)],
    }


def _snapshot_payload(snap: Any) -> dict[str, Any] | None:
    if snap is None:
        return None
    from monea.data.fundamentals import notice_for

    return {"asOf": snap.as_of, "source": snap.source, "kind": snap.kind, "name": snap.name,
            "currency": snap.currency, "nextEarnings": snap.next_earnings, "note": snap.note,
            "notice": notice_for(snap), "rows": [{**r, "value": _num(r["value"], 6)} for r in snap.rows()]}


def item_payload(item: ScanItem, cfg: MoneaConfig) -> dict[str, Any]:
    """Everything the page needs for one ticker, JSON-safe."""
    a, full = item.analysis, item.df
    start = len(full) - CHART_BARS
    for p in a.patterns:  # widen the window so every pattern point is visible
        start = min(start, full.index.get_loc(p.points["X"].timestamp) - 10)
    start = max(0, start)
    df = full.iloc[start:]
    times = [_t(ts) for ts in df.index]
    close = full["Close"]
    s = a.signal
    high_vol = a.regime.volatility == "high"
    threshold = cfg.scoring.actionable_score + (cfg.scoring.high_vol_penalty if high_vol else 0.0)

    def chg(n: int) -> float | None:
        return _num(close.iloc[-1] / close.iloc[-1 - n] - 1) if len(close) > n else None

    below = sorted((lv for lv in a.levels if lv.price < a.close), key=lambda lv: -lv.price)[:3]
    above = sorted((lv for lv in a.levels if lv.price >= a.close), key=lambda lv: lv.price)[:3]
    last_event = a.structure.last_event
    return {
        "ticker": item.ticker,
        "interval": a.interval,
        "asOf": a.as_of.isoformat(),
        "close": _num(a.close),
        "change1": chg(1),
        "change20": chg(20),
        "spark": [_num(v) for v in close.iloc[-SPARK_BARS:]],
        "signal": {
            "direction": s.direction, "score": _num(s.score, 1), "bullish": _num(s.bullish_score, 1),
            "bearish": _num(s.bearish_score, 1), "coverage": _num(s.coverage, 2),
            "actionable": s.actionable, "verdict": s.verdict, "threshold": threshold,
            "history": a.history, "historyNote": a.history_note,
            "reasons": s.reasons,
            "supporting": [_evidence(e) for e in s.supporting],
            "conflicting": [_evidence(e) for e in s.conflicting],
            "neutral": [_evidence(e) for e in s.neutral],
            "informational": [_evidence(e) for e in s.informational],
        },
        "regime": {"trend": a.regime.trend, "volatility": a.regime.volatility, "label": a.regime.label,
                   "reasons": a.regime.reasons},
        "structure": {
            "trend": a.structure.trend, "reasons": a.structure.reasons,
            "lastEvent": None if last_event is None else {
                "kind": last_event.kind, "direction": last_event.direction,
                "level": _num(last_event.level), "time": _t(last_event.timestamp)},
        },
        "levels": [{"price": _num(lv.price), "kind": lv.kind, "touches": lv.touches} for lv in below + above],
        "patterns": [
            {
                "label": p.label, "name": p.name, "direction": p.direction, "status": p.status,
                "quality": _num(p.quality, 0), "completion": _num(p.completion, 2),
                "points": [{"name": k, "time": _t(v.timestamp), "price": _num(v.price)} for k, v in p.points.items()],
                "prz": [_num(p.prz.low), _num(p.prz.high)], "invalidation": _num(p.invalidation),
                "ratios": p.ratio_report(), "confluence": p.prz.confluence,
            }
            for p in a.patterns
        ],
        "risk": None if a.risk is None else {
            "direction": a.risk.direction, "entry": _num(a.risk.entry), "stop": _num(a.risk.stop),
            "target": _num(a.risk.target), "rewardRisk": _num(a.risk.reward_risk, 2),
            "stopBasis": a.risk.stop_basis, "targetBasis": a.risk.target_basis},
        "relative": _relative_payload(a, times, start),
        "snapshot": _snapshot_payload(item.snapshot),
        "indicators": {k: _num(v) for k, v in a.indicators.items()},
        "atr": _num(a.atr),
        "warnings": a.warnings + ([f"data: {i}" for i in a.data_report.issues] if a.data_report else []),
        "chart": {
            "candles": [[t, _num(o), _num(h), _num(lo), _num(c), _num(v, 0)]
                        for t, o, h, lo, c, v in zip(times, df["Open"], df["High"], df["Low"], df["Close"],
                                                     df["Volume"], strict=True)],
            "ema20": _series(ema(close, 20).iloc[start:], times),
            "ema50": _series(ema(close, 50).iloc[start:], times),
            "ema200": _series(ema(close, 200).iloc[start:], times),
            "rsi": _series(rsi(close).iloc[start:], times),
            "swings": [{"time": _t(sw.timestamp), "price": _num(sw.price), "kind": sw.kind}
                       for sw in a.swings.swings if sw.index >= start],
        },
    }


def correlation_payload(v: Any | None) -> dict[str, Any] | None:
    if v is None:
        return None

    def mat(m: np.ndarray | None) -> list[list[float]] | None:
        return None if m is None else [[round(float(x), 3) if np.isfinite(x) else None for x in row] for row in m]

    return {
        "tickers": v.tickers, "raw": mat(v.raw), "residual": mat(v.residual),
        "effectiveBets": _num(v.effective_bets, 2), "effectiveBetsResidual": _num(v.effective_bets_residual, 2),
        "window": v.window, "nObs": v.n_obs, "market": v.market, "sentence": v.sentence(),
        "dropped": v.dropped,
    }


def _asset(name: str) -> str:
    return resources.files("monea.reporting").joinpath("assets", name).read_text(encoding="utf-8")


def render_dashboard(
    items: list[ScanItem],
    errors: dict[str, str] | None = None,
    config: MoneaConfig | None = None,
    generated: datetime | None = None,
    demo: bool = False,
    correlation: Any | None = None,
    correlation_note: str | None = None,
) -> str:
    """Return the complete HTML document."""
    cfg = config or MoneaConfig()
    payload = {
        "version": __version__,
        "generated": (generated or datetime.now()).isoformat(timespec="minutes"),
        "interval": cfg.data.interval,
        "period": cfg.data.period,
        "disclaimer": DISCLAIMER,
        "demo": demo,
        "items": [item_payload(i, cfg) for i in items],
        "errors": [{"ticker": k, "error": v} for k, v in (errors or {}).items()],
        "correlation": correlation_payload(correlation),
        "correlationNote": correlation_note,
    }
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    html = _asset("dashboard.html")
    lib = _asset("lightweight-charts.standalone.production.js").replace("</script", "<\\/script")
    return html.replace("/*__MONEA_LIB__*/", lib).replace('"__MONEA_DATA__"', data)

"""The pre-registered hypotheses of ``docs/PREREGISTRATION.md`` (#33), tested exactly as registered.

Nothing here may be tuned after the first run: the features, horizons, test sets,
statistics and pass criteria are fixed by the registration, which was committed
before this code. A changed version is a new hypothesis and needs a new entry there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from monea.calibration.stats import BlockBootstrap, SpearmanPair, benjamini_hochberg, interval, p_value
from monea.config import CALIBRATION_UNIVERSE, DOW30_2015, MoneaConfig

MARKET = "SPY"
RUNS, SEED, Q, MIN_N = 1000, 7, 0.05, 30


@dataclass(frozen=True)
class TestSet:
    key: str
    title: str
    tickers: tuple[str, ...]
    start: str
    end: str
    decides_from: date | None  # None: early evidence only, never decides
    role: str


TEST_SETS = (
    TestSet("A", "Forward 2026", tuple(dict.fromkeys(CALIBRATION_UNIVERSE + DOW30_2015)), "2026-01-02", "2026-12-31",
            date(2027, 4, 1), "decides the verdict from 2027-04-01; interim before"),
    TestSet("B", "New names, 2016–2025", tuple(t for t in DOW30_2015 if t not in CALIBRATION_UNIVERSE),
            "2016-01-04", "2025-12-31", None, "early evidence only (six stocks never in the calibration)"),
)


def price_rows(ticker: str, close: pd.Series, market: pd.Series, start: str, end: str) -> pd.DataFrame:
    """H1/H2 features (bars up to t) and outcomes (bars after t), one row per date in [start, end]."""
    c = close.astype(float)
    if c.index.tz is not None:
        c.index = c.index.tz_localize(None)
    m = market.astype(float)
    if m.index.tz is not None:
        m.index = m.index.tz_localize(None)
    m = m.reindex(c.index).ffill(limit=3)
    lc, lm = np.log(c), np.log(m)
    out = pd.DataFrame(index=c.index)
    out["mom"] = (lc.shift(21) - lc.shift(252)) - (lm.shift(21) - lm.shift(252))
    out["rev"] = -((lc - lc.shift(20)) - (lm - lm.shift(20)))
    for h in (20, 60, 120):
        out[f"fwd_{h}"] = (c.shift(-h) / c - 1) - (m.shift(-h) / m - 1)
    out = out.loc[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]
    out.insert(0, "ticker", ticker)
    return out.rename_axis("date").reset_index()


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


def _too_few(n: int, n_dates: int, block: int) -> bool:
    """Registered minimums: 30 cases, and at least three bootstrap blocks of dates."""
    return n < MIN_N or n_dates < 3 * block


def _ic_test(rows: pd.DataFrame, feature: str, outcome: str, block: int, runs: int) -> dict[str, Any]:
    rows = _sorted(rows[rows[feature].notna() & rows[outcome].notna()])
    n = len(rows)
    res: dict[str, Any] = {"statistic": "rank correlation", "null": 0.0, "n": n,
                           "n_dates": int(rows["date"].nunique()) if n else 0}
    if _too_few(n, res["n_dates"], block):
        return {**res, "value": None, "ci": [None, None], "p": None}
    pair = SpearmanPair(rows[feature].to_numpy(float), rows[outcome].to_numpy(float))
    boot = BlockBootstrap(rows["date"].to_numpy(), block, runs, SEED).run(lambda m: [pair.ic(m)])[:, 0]
    return {**res, "value": pair.ic(), "ci": list(interval(boot)), "p": p_value(boot, 0.0)}


def _hit_test(rows: pd.DataFrame, block: int, runs: int) -> dict[str, Any]:
    rows = _sorted(rows[(rows["cat_harmonic"] > 0) & rows["fwd_20"].notna()])
    n = len(rows)
    res: dict[str, Any] = {"statistic": "share that beat the market", "null": 0.5, "n": n,
                           "n_dates": int(rows["date"].nunique()) if n else 0}
    if n < MIN_N:  # harmonic cases are sparse in time; 30 cases is the registered minimum
        return {**res, "value": None, "ci": [None, None], "p": None}
    hits = (rows["fwd_20"].to_numpy(float) > 0).astype(float)
    boot = BlockBootstrap(rows["date"].to_numpy(), block, runs, SEED).run(lambda m: [m @ hits / m.sum()])[:, 0]
    return {**res, "value": float(hits.mean()), "ci": list(interval(boot)), "p": p_value(boot, 0.5)}


def evaluate(price: pd.DataFrame, harmonic: pd.DataFrame, test_set: TestSet, today: date,
             runs: int = RUNS, incomplete: dict[str, str] | None = None) -> dict[str, Any]:
    """Run H1-H3 (+ H1 at 120 bars, reported only) on one test set, with the registered verdict rules.

    ``incomplete`` lists registered tickers whose prices don't cover the window: the sample is then not
    the registered one, so no hypothesis gets a verdict (the figures are still shown).
    """
    tests = {
        "H1": ("Trend over 12 months predicts the next 60 bars", _ic_test(price, "mom", "fwd_60", 60, runs)),
        "H2": ("Short-term reversal over the next 20 bars", _ic_test(price, "rev", "fwd_20", 20, runs)),
        "H3": ("Bullish harmonic patterns go the right way", _hit_test(harmonic, 20, runs)),
    }
    flags = benjamini_hochberg([float("nan") if t["p"] is None else t["p"] for _, t in tests.values()], Q)
    interim = test_set.decides_from is not None and today < test_set.decides_from
    out = {}
    for (key, (title, t)), sig in zip(tests.items(), flags, strict=True):
        if t["value"] is None or incomplete:
            verdict = "insufficient"
        else:
            passed = t["ci"][0] is not None and t["ci"][0] > t["null"] and sig
            verdict = "interim" if interim else ("pass" if passed else "fail")
        out[key] = {"title": title, **t, "significant": bool(sig), "verdict": verdict}
    out["H1_120"] = {"title": "Trend over 12 months, next 120 bars (reported only)",
                     **_ic_test(price, "mom", "fwd_120", 120, runs), "verdict": "reported only"}
    return {"key": test_set.key, "title": test_set.title, "role": test_set.role, "start": test_set.start,
            "end": test_set.end, "tickers": list(test_set.tickers), "interim": interim,
            "incomplete": dict(incomplete or {}), "results": out}


def coverage_gaps(frames: dict[str, pd.DataFrame], errors: dict[str, str], test_set: TestSet,
                  market_last: pd.Timestamp) -> dict[str, str]:
    """Registered tickers whose prices don't cover the set's window (registered completeness rule)."""
    gaps = {t: f"no data ({errors[t]})" for t in test_set.tickers if t in errors}
    start = pd.Timestamp(test_set.start)
    end = min(pd.Timestamp(test_set.end), market_last) - pd.Timedelta(days=7)
    for t, df in frames.items():
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        why = []
        if idx[0] > start:
            why.append(f"history starts {idx[0].date()}")
        if idx[-1] < end:
            why.append(f"history ends {idx[-1].date()}")
        if why:
            gaps[t] = " and ".join(why)
    return gaps


def run(loader: Callable[[str, str, str], tuple[pd.DataFrame, Any]], sets: tuple[TestSet, ...] = TEST_SETS,
        today: date | None = None, runs: int = RUNS, jobs: int = 1,
        progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Load prices, build the registered features and outcomes, and evaluate every test set."""
    from dataclasses import replace

    from monea.calibration.dataset import build_rows

    today = today or date.today()
    market = loader(MARKET, "max", "1d")[0]["Close"]
    cfg = MoneaConfig()  # registered: Monea's default settings, whatever the user's config says
    out: dict[str, Any] = {"registration": "docs/PREREGISTRATION.md", "run_on": today.isoformat(), "sets": []}
    for s in sets:
        frames, errors = {}, {}
        for k, t in enumerate(s.tickers, 1):
            if progress:
                progress(k, len(s.tickers), f"set {s.key}: loading {t}")
            try:
                frames[t] = loader(t, "max", "1d")[0]
            except Exception as exc:  # noqa: BLE001 - a missing ticker is reported, not fatal
                errors[t] = str(exc)
        price = pd.concat([price_rows(t, df["Close"], market, s.start, s.end) for t, df in frames.items()],
                          ignore_index=True) if frames else pd.DataFrame()
        # H3 needs Monea's own harmonic reading at each bar: replay the analysis over the window only.
        window = replace(cfg, calibration=replace(cfg.calibration, start=s.start, holdout_end=s.end))
        rows, row_errors = build_rows(frames, window, {MARKET: market}, jobs,
                                      (lambda k, n, t, key=s.key: progress(k, n, f"set {key}: replaying {t}"))
                                      if progress else None)
        errors.update(row_errors)
        harmonic = pd.DataFrame(columns=["ticker", "date", "cat_harmonic", "fwd_20"])
        if not rows.empty and not price.empty:
            harmonic = rows[["ticker", "date", "cat_harmonic"]].merge(price[["ticker", "date", "fwd_20"]],
                                                                       on=["ticker", "date"], how="inner")
        mkt_last = market.index[-1]
        mkt_last = pd.Timestamp(mkt_last.tz_localize(None) if getattr(mkt_last, "tzinfo", None) else mkt_last)
        result = evaluate(price if not price.empty else pd.DataFrame(columns=["ticker", "date", "mom", "rev",
                                                                               "fwd_20", "fwd_60", "fwd_120"]),
                          harmonic, s, today, runs, coverage_gaps(frames, errors, s, mkt_last))
        result["errors"] = errors
        out["sets"].append(result)
    return out


def _fmt(v: Any, pct: bool) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:+.3f}"


def text(result: dict[str, Any]) -> str:
    lines = [f"Pre-registered hypotheses ({result['registration']}), run on {result['run_on']}"]
    for s in result["sets"]:
        lines += ["", f"## Set {s['key']}: {s['title']} ({s['start']} to {s['end']}), {s['role']}"]
        for key, r in s["results"].items():
            pct = r["statistic"].startswith("share")
            ci = r["ci"]
            lines.append(f"- {key} {r['title']}: {_fmt(r['value'], pct)} "
                         f"(95% CI {_fmt(ci[0], pct)} to {_fmt(ci[1], pct)}; n = {r['n']:,} over "
                         f"{r['n_dates']} dates) -> {r['verdict'].upper()}")
        if s.get("incomplete"):
            lines.append("  Incomplete set, so no verdict: " + "; ".join(f"{t} ({e})" for t, e in
                                                                         s["incomplete"].items()))
        if s["interim"]:
            lines.append("  Interim: outcomes are still arriving; this set decides from "
                         "2027-04-01 and nothing above is a verdict yet.")
    lines.append("\nA hypothesis is supported only if it passes on set A once set A decides. "
                 "Every result is reported, including failures.")
    return "\n".join(lines)

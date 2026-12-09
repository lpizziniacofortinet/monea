"""Fit on development, decide on selection, measure the holdout once.

The rows from :mod:`monea.calibration.dataset` are split by date into three
periods that never mix. A row belongs to a period only if its outcome is also
known before the next period starts (the *embargo*: its label, which looks
``embargo_bars`` ahead, must end before the boundary). Without that gap the
last rows of one period would carry prices from the next one.

1. **Walk-forward inside development** measures the tuning procedure itself:
   each year is scored with weights fitted on the earlier years only.
2. **Fit** non-negative category weights on all of development.
3. **Selection** decides whether the fitted weights replace the current ones:
   only if they beat them by more than the block-bootstrap uncertainty.
   Categories indistinguishable from zero on both development and selection
   get weight 0.
4. **Holdout** is evaluated once, after every decision, with the settings that
   will ship. If any decision changed the settings, only holdout figures are
   displayed; otherwise the full 2016-2025 record is legitimate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from monea import __version__
from monea.calibration.stats import (
    BlockBootstrap,
    SpearmanPair,
    benjamini_hochberg,
    corr,
    interval,
    p_value,
    rank_corr,
    ranks,
)
from monea.config import CalibrationConfig, MoneaConfig

log = logging.getLogger(__name__)

SURVIVORSHIP_NOTE = ("The universe was picked by hand in 2026 from companies that still exist and are still "
                     "large, not by a rule applied as of the start date. It leaves out the ones that were "
                     "delisted, acquired or shrank, which flatters long-only and buy-the-dip results.")
HISTORY_NOTE = "History, not a probability for the next move."


@dataclass
class DateAudit:
    """Records the dates each stage of the pipeline was given, in order."""

    stages: list[dict[str, Any]] = field(default_factory=list)

    def see(self, stage: str, rows: pd.DataFrame) -> None:
        self.stages.append({
            "stage": stage, "rows": len(rows),
            "first": None if rows.empty else rows["date"].min().date().isoformat(),
            "last": None if rows.empty else rows["date"].max().date().isoformat(),
            "last_label": (None if rows.empty or rows["label_end"].isna().all()
                           else rows["label_end"].max().date().isoformat()),
        })


@dataclass(frozen=True)
class Periods:
    start: pd.Timestamp
    development_end: pd.Timestamp
    selection_end: pd.Timestamp
    holdout_end: pd.Timestamp

    @classmethod
    def from_config(cls, cal: CalibrationConfig) -> Periods:
        return cls(*(pd.Timestamp(x) for x in (cal.start, cal.development_end, cal.selection_end, cal.holdout_end)))

    @property
    def selection_start(self) -> pd.Timestamp:
        return self.development_end + pd.Timedelta(days=1)

    @property
    def holdout_start(self) -> pd.Timestamp:
        return self.selection_end + pd.Timedelta(days=1)


def period_rows(
    table: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp, boundary: pd.Timestamp | None, horizon: int
) -> pd.DataFrame:
    """Rows dated in ``[lo, hi]`` with a known outcome; with a ``boundary``, the label must end before it."""
    date = table["date"]
    keep = (date >= lo) & (date <= hi + pd.Timedelta(hours=23, minutes=59)) & table[f"exc_{horizon}"].notna()
    if boundary is not None:
        keep &= table["label_end"].notna() & (table["label_end"] < boundary)
    return table.loc[keep]


def categories(cfg: MoneaConfig) -> list[str]:
    return list(cfg.scoring.weights)


def score_with(rows: pd.DataFrame, weights: dict[str, float], cats: list[str]) -> np.ndarray:
    """The confluence score each row would have had under ``weights`` (same formula as ``score_evidence``)."""
    m = rows[[f"cat_{c}" for c in cats]].to_numpy(float)
    w = np.array([max(weights.get(c, 0.0), 0.0) for c in cats])
    present = np.isfinite(m)
    den = present @ w
    num = np.nan_to_num(m) @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 100 * num / np.where(den > 0, den, 1), 0.0)


def _norm(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 0 else w


def fit_weights(rows: pd.DataFrame, cats: list[str], cal: CalibrationConfig,
                start: dict[str, float] | None = None) -> tuple[dict[str, float], float]:
    """Non-negative weights maximising the rank correlation of the score with the forward excess return.

    Random search over the simplex, then a few rounds of coordinate refinement.
    Deterministic for a given seed.
    """
    target = ranks(rows[f"exc_{cal.horizon}"].to_numpy(float))
    k = len(cats)

    def objective(w: np.ndarray) -> float:
        v = corr(ranks(score_with(rows, dict(zip(cats, w, strict=True)), cats)), target)
        return v if v == v else -1.0

    rng = np.random.default_rng(cal.seed)
    candidates = [np.ones(k) / k, *np.eye(k)]
    if start:
        candidates.append(_norm(np.array([max(start.get(c, 0.0), 0.0) for c in cats])))
    candidates += list(rng.dirichlet(np.full(k, 0.5), cal.fit_candidates))
    scored = [(objective(w), i) for i, w in enumerate(candidates) if w.sum() > 0]
    best_v, best_i = max(scored)
    best = candidates[best_i].copy()
    for _ in range(3):
        improved = False
        for j in range(k):
            for f in (0.0, 0.5, 2.0):
                w = best.copy()
                w[j] = w[j] * f if w[j] > 0 else (best[best > 0].mean() if f > 1 else 0.0)
                w = _norm(w)
                if w.sum() == 0:
                    continue
                v = objective(w)
                if v > best_v + 1e-9:
                    best_v, best, improved = v, w, True
        if not improved:
            break
    return {c: round(float(x), 3) for c, x in zip(cats, best, strict=True)}, float(best_v)


def compare_on_selection(rows: pd.DataFrame, current: np.ndarray, tuned: np.ndarray,
                         cal: CalibrationConfig) -> dict[str, Any]:
    """Paired block bootstrap of IC(tuned) - IC(current) on the selection period."""
    y = rows[f"exc_{cal.horizon}"].to_numpy(float)
    pc, pt = SpearmanPair(np.asarray(current, float), y), SpearmanPair(np.asarray(tuned, float), y)
    boot = BlockBootstrap(rows["date"].to_numpy(), cal.block_bars, cal.bootstrap_runs, cal.seed)
    # Paired: both correlations come from the same resample, each re-ranked within it.
    diff = boot.run(lambda m: [pt.ic(m) - pc.ic(m)])[:, 0] if len(rows) else np.array([])
    ic_c, ic_t = pc.ic(), pt.ic()
    lo, hi = interval(diff)
    return {"ic_current": ic_c, "ic_tuned": ic_t, "difference": ic_t - ic_c, "difference_ci": [lo, hi],
            "n": len(rows), "adopt": bool(lo == lo and lo > 0)}


def _band_direction(lo: float, hi: float) -> int:
    return 1 if lo >= 0 else -1 if hi <= 0 else 0


def describe(rows: pd.DataFrame, score: np.ndarray, cats: list[str], cal: CalibrationConfig) -> dict[str, Any]:
    """Reliability bands, per-category ICs, harmonic and target/stop tables, with intervals and BH flags."""
    h = cal.horizon
    exc = rows[f"exc_{h}"].to_numpy(float)
    n = len(rows)
    edges = np.asarray(cal.band_edges, float)
    nb = len(edges) - 1
    code = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, nb - 1)
    dirs = [_band_direction(edges[b], edges[b + 1]) for b in range(nb)]
    hit = (np.sign(score) * exc > 0).astype(float)
    pairs = {"score": SpearmanPair(score, exc)}
    pairs.update({c: SpearmanPair(rows[f"cat_{c}"].to_numpy(float), exc) for c in cats})
    harm = rows["cat_harmonic"].to_numpy(float) if "cat_harmonic" in rows else np.full(n, np.nan)
    hsign = np.where(np.isfinite(harm), np.sign(harm), 0)
    hhit = (hsign * exc > 0).astype(float)
    fh = rows["first_hit"].to_numpy(object)
    act = rows["actionable"].to_numpy(bool) & pd.notna(fh)
    tgt = (fh == "target").astype(float)

    def share(m: np.ndarray, mask: np.ndarray, values: np.ndarray) -> float:
        w = m[mask]
        return float(w @ values[mask] / w.sum()) if w.sum() > 0 else np.nan

    def stat(m: np.ndarray) -> np.ndarray:
        """Every statistic for a resample in which row ``k`` appears ``m[k]`` times."""
        cnt = np.bincount(code, m, minlength=nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            hr = np.bincount(code, hit * m, minlength=nb) / cnt
            mean = np.bincount(code, exc * m, minlength=nb) / cnt
        harm_hr = [share(m, hsign == s, hhit) for s in (1, -1)]
        ics = [p.ic(m) for p in pairs.values()]
        return np.concatenate([hr, mean, ics, harm_hr, [share(m, act, tgt)]])

    point = stat(np.ones(n)) if n else np.full(2 * nb + len(cats) + 4, np.nan)
    boot = BlockBootstrap(rows["date"].to_numpy(), cal.block_bars, cal.bootstrap_runs, cal.seed)
    mat = boot.run(stat) if n else np.empty((0, len(point)))

    def ci(j: int) -> list[float]:
        return list(interval(mat[:, j])) if len(mat) else [float("nan")] * 2

    def pv(j: int, null: float) -> float:
        return p_value(mat[:, j], null) if len(mat) else float("nan")

    counts = np.bincount(code, minlength=nb) if n else np.zeros(nb, int)
    tests: list[tuple[dict[str, Any], float]] = []
    bands = []
    for b in range(nb):
        d = dirs[b]
        enough = counts[b] >= cal.min_n
        row = {"lo": float(edges[b]), "hi": float(edges[b + 1]), "direction": d, "n": int(counts[b]),
               "sufficient": bool(enough),
               "hit": point[b] if d else None, "hit_ci": ci(b) if d else None,
               "mean": point[nb + b], "mean_ci": ci(nb + b)}
        row["p"] = (pv(b, 0.5) if d else pv(nb + b, 0.0)) if enough else float("nan")
        bands.append(row)
        tests.append((row, row["p"]))
    ic = {}
    for k, name in enumerate(["score", *cats]):
        j = 2 * nb + k
        n_c = pairs[name].n
        enough = n_c >= cal.min_n
        ic[name] = {"ic": point[j], "ci": ci(j), "n": n_c, "sufficient": bool(enough),
                    "p": pv(j, 0.0) if enough else float("nan")}
        tests.append((ic[name], ic[name]["p"]))
    harmonic = []
    for k, (s, label) in enumerate(((1, "bullish"), (-1, "bearish"))):
        j = 2 * nb + len(cats) + 1 + k
        n_h = int((hsign == s).sum())
        enough = n_h >= cal.min_n
        r = {"direction": label, "n": n_h, "sufficient": bool(enough), "hit": point[j], "hit_ci": ci(j),
             "p": pv(j, 0.5) if enough else float("nan")}
        harmonic.append(r)
        tests.append((r, r["p"]))
    j = len(point) - 1
    first_hit = {"n": int(act.sum()), "target_first": point[j], "ci": ci(j), "window": h,
                 "stop_first": float(((fh == "stop") & act).sum() / act.sum()) if act.any() else None,
                 "sufficient": bool(act.sum() >= cal.min_n)}
    for (obj, _), ok in zip(tests, benjamini_hochberg([p for _, p in tests], cal.fdr), strict=True):
        obj["significant"] = bool(ok)
    years = {}
    if n:
        yr = rows["date"].dt.year.to_numpy()
        for y in np.unique(yr):
            m = yr == y
            years[str(int(y))] = {"ic": rank_corr(score[m], exc[m]), "n": int(m.sum())}
    return {"n": n, "n_tickers": int(rows["ticker"].nunique()) if n else 0,
            "first": rows["date"].min().date().isoformat() if n else None,
            "last": rows["date"].max().date().isoformat() if n else None,
            "bands": bands, "ic": ic, "harmonic": harmonic, "first_hit": first_hit, "ic_by_year": years}


def _indistinguishable(entry: dict[str, Any]) -> bool:
    """Enough readings, and an interval that includes zero. Too few readings prove nothing either way,
    so a rarely seen category is left as it is rather than switched off."""
    lo, hi = entry["ci"]
    return bool(entry["sufficient"]) and lo == lo and hi == hi and lo <= 0 <= hi


def run_calibration(
    table: pd.DataFrame,
    cfg: MoneaConfig,
    audit: DateAudit | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The full fit / decide / report sequence. Returns a JSON-ready dict (see ``store``)."""
    from monea.calibration.store import config_hash

    cal = cfg.calibration
    audit = audit if audit is not None else DateAudit()
    h, cats = cal.horizon, categories(cfg)
    per = Periods.from_config(cal)
    table = table.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    embargo = cal.embargo_bars > 0  # 0 switches the embargo off (only to demonstrate the leak it prevents)
    dev = period_rows(table, per.start, per.development_end, per.selection_start if embargo else None, h)
    sel = period_rows(table, per.selection_start, per.selection_end, per.holdout_start if embargo else None, h)
    current = {c: float(cfg.scoring.weights[c]) for c in cats}

    # 1. walk-forward inside development: each year scored with weights fitted on earlier years only
    walk = []
    for year in range(cal.walk_forward_from, per.development_end.year + 1):
        boundary = pd.Timestamp(year=year, month=1, day=1)
        train = dev[(dev["date"] < boundary) & ((dev["label_end"] < boundary) | (not embargo))]
        test = dev[dev["date"].dt.year == year]
        if len(train) < cal.min_n or len(test) < cal.min_n:
            continue
        audit.see(f"walk_forward_fit_{year}", train)
        w, _ = fit_weights(train, cats, cal, current)
        audit.see(f"walk_forward_test_{year}", test)
        y = ranks(test[f"exc_{h}"].to_numpy(float))
        walk.append({"year": year, "n": len(test), "weights": w,
                     "ic_tuned": corr(ranks(score_with(test, w, cats)), y),
                     "ic_current": corr(ranks(score_with(test, current, cats)), y)})

    # 2. fit on all of development
    audit.see("fit", dev)
    tuned, fit_ic = fit_weights(dev, cats, cal, current) if len(dev) >= cal.min_n else (dict(current), float("nan"))
    dev_desc = describe(dev, score_with(dev, current, cats), cats, cal)

    # 3. decide on selection only
    audit.see("selection", sel)
    decision = compare_on_selection(sel, score_with(sel, current, cats), score_with(sel, tuned, cats), cal)
    sel_desc = describe(sel, score_with(sel, current, cats), cats, cal)
    adopted = bool(decision["adopt"])
    base = dict(tuned) if adopted else dict(current)
    pruned = [c for c in cats if _indistinguishable(dev_desc["ic"][c]) and _indistinguishable(sel_desc["ic"][c])]
    shipped = {c: (0.0 if c in pruned else base[c]) for c in cats}
    prune_note = None
    if not any(v > 0 for v in shipped.values()):
        shipped, prune_note = base, ("No category is distinguishable from zero; weights left unchanged rather "
                                     "than switching every category off.")
        pruned_applied: list[str] = []
    else:
        pruned_applied = [c for c in pruned if base[c] > 0]
    changed = adopted or bool(pruned_applied)

    # 4. holdout, once, with the settings that will ship
    hold = period_rows(table, per.holdout_start, per.holdout_end, None, h)
    audit.see("holdout", hold)
    hold_desc = describe(hold, score_with(hold, shipped, cats), cats, cal)
    if changed:
        display = {"label": f"{per.holdout_start.year}–{per.holdout_end.year} holdout", "holdout_only": True,
                   **hold_desc}
    else:
        full = period_rows(table, per.start, per.holdout_end, None, h)
        display = {"label": f"{per.start.year}–{per.holdout_end.year}", "holdout_only": False,
                   **describe(full, score_with(full, shipped, cats), cats, cal)}

    reason = []
    if adopted:
        reason.append("tuned weights beat the current ones on selection by more than the bootstrap uncertainty")
    else:
        reason.append("tuned weights did not beat the current ones on selection by more than the bootstrap "
                      "uncertainty, so the current weights stay")
    if pruned_applied:
        reason.append("set to weight 0 (indistinguishable from zero on development and selection): "
                      + ", ".join(pruned_applied))
    if prune_note:
        reason.append(prune_note)
    shipped_cfg_hash = config_hash(cfg, shipped)
    return {
        "monea_version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        **(meta or {}),
        "config_hash": shipped_cfg_hash,
        "horizon": h,
        "band_edges": list(cal.band_edges),
        "min_n": cal.min_n,
        "periods": {"development": [cal.start, cal.development_end],
                    "selection": [per.selection_start.date().isoformat(), cal.selection_end],
                    "holdout": [per.holdout_start.date().isoformat(), cal.holdout_end],
                    "embargo_bars": cal.embargo_bars},
        "survivorship": (meta or {}).get("survivorship", SURVIVORSHIP_NOTE),
        "weights": {"current": current, "tuned": tuned, "shipped": shipped},
        "decision": {**decision, "adopted": adopted, "fit_ic_development": fit_ic,
                     "indistinguishable": pruned, "pruned": pruned_applied, "changed": changed,
                     "reason": "; ".join(reason)},
        "walk_forward": walk,
        "periods_summary": {"development": dev_desc, "selection": sel_desc, "holdout": hold_desc},
        "display": display,
        "audit": audit.stages,
        "bootstrap": {"block_bars": cal.block_bars, "runs": cal.bootstrap_runs, "fdr": cal.fdr},
    }

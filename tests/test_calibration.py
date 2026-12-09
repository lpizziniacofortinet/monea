"""Phase 8.3 calibration: the 'done when' criteria of docs/PHASE8_PLAN.md."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from monea import __version__
from monea.calibration import pipeline
from monea.calibration.dataset import ticker_rows
from monea.calibration.pipeline import Periods, period_rows, run_calibration, score_with
from monea.calibration.stats import BlockBootstrap, SpearmanPair, benjamini_hochberg, rank_corr
from monea.calibration.store import config_hash, historical_line, json_ready, load_calibration, save_calibration
from monea.config import MoneaConfig
from monea.data.demo import DemoProvider

CATS = list(MoneaConfig().scoring.weights)


def small_cfg(**cal) -> MoneaConfig:
    cfg = MoneaConfig()
    base = {"bootstrap_runs": 200, "fit_candidates": 40, **cal}
    return replace(cfg, calibration=replace(cfg.calibration, **base))


def synthetic_table(edge: float = 0.0, n_tickers: int = 10, seed: int = 0, leak_volume: bool = False) -> pd.DataFrame:
    """Rows shaped like ``ticker_rows`` output. ``edge`` plants a link between trend and the outcome."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-12-01", "2026-03-31")
    frames = []
    for k in range(n_tickers):
        n = len(dates)
        cats = {c: np.clip(rng.normal(0, 0.5, n), -1, 1) for c in CATS}
        cats["harmonic"] = np.where(rng.random(n) < 0.03, rng.choice([-0.8, 0.8], n), np.nan)
        cats["mean_reversion"] = np.where(rng.random(n) < 0.1, rng.choice([-0.8, 0.8], n), np.nan)
        exc = edge * 0.03 * cats["trend"] + rng.normal(0, 0.03, n)
        label_end = pd.Series(dates).shift(-20).to_numpy()
        if leak_volume:  # rows whose outcome crosses into selection "know" it (a leak the embargo must stop)
            crossing = (dates <= pd.Timestamp("2021-12-31")) & (label_end >= np.datetime64("2022-01-01"))
            cats["volume"] = np.where(crossing, np.clip(exc * 30, -1, 1), cats["volume"])
        df = pd.DataFrame({"ticker": f"T{k}", "date": dates, "actionable": False, "label_end": label_end,
                           **{f"cat_{c}": v for c, v in cats.items()}})
        for h in (5, 10, 20):
            df[f"ret_{h}"] = exc
            df[f"exc_{h}"] = exc
        df.loc[df.index[-20:], ["exc_20", "ret_20"]] = np.nan
        df["mfe"], df["mae"], df["first_hit"] = 0.0, 0.0, None
        frames.append(df)
    t = pd.concat(frames, ignore_index=True)
    t["score"] = score_with(t, MoneaConfig().scoring.weights, CATS)
    t["direction"] = np.where(t["score"] > 0, "bullish", np.where(t["score"] < 0, "bearish", "neutral"))
    return t.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


@pytest.fixture(scope="module")
def planted():
    t = synthetic_table(edge=0.6, seed=1)
    return t, json_ready(run_calibration(t, small_cfg()))


def test_planted_edge_is_detected_with_an_interval_that_covers_the_truth(planted):
    _, r = planted
    # The population rank correlation of trend with the outcome, from a large independent sample.
    big = synthetic_table(edge=0.6, n_tickers=60, seed=99)
    truth = rank_corr(big["cat_trend"].to_numpy(), big["exc_20"].to_numpy())
    for period in ("development", "selection", "holdout"):
        lo, hi = r["periods_summary"][period]["ic"]["trend"]["ci"]
        assert lo <= truth <= hi, (period, lo, truth, hi)
        assert lo > 0 and r["periods_summary"][period]["ic"]["trend"]["significant"]
    strong = [b for b in r["display"]["bands"] if b["direction"] and b["sufficient"] and abs(b["lo"]) >= 35]
    assert strong and all(b["hit_ci"][0] > 0.5 for b in strong)


def test_random_walk_gives_intervals_that_include_50_percent_and_adopts_nothing():
    r = json_ready(run_calibration(synthetic_table(edge=0.0, seed=2), small_cfg()))
    assert r["decision"]["adopted"] is False
    directional = [b for b in r["display"]["bands"] if b["direction"] and b["sufficient"]]
    assert directional
    assert all(b["hit_ci"][0] <= 0.5 <= b["hit_ci"][1] for b in directional)
    assert not any(b["significant"] for b in r["display"]["bands"])
    assert not r["display"]["ic"]["score"]["significant"]


def test_shuffling_dates_breaks_the_result(planted):
    t, r = planted
    assert r["display"]["ic"]["score"]["ci"][0] > 0
    rng = np.random.default_rng(5)
    shuffled = t.copy()
    for _, idx in shuffled.groupby("ticker").groups.items():  # outcomes moved to other dates, per ticker
        perm = rng.permutation(idx)
        for col in [c for c in t.columns if c.startswith(("exc_", "ret_"))]:
            shuffled.loc[idx, col] = t.loc[perm, col].to_numpy()
    s = json_ready(run_calibration(shuffled, small_cfg()))
    lo, hi = s["display"]["ic"]["score"]["ci"]
    assert lo <= 0 <= hi
    assert s["decision"]["adopted"] is False


def test_fitting_and_selection_never_see_holdout_or_embargoed_dates(monkeypatch, planted):
    t, _ = planted
    cfg = small_cfg()
    per = Periods.from_config(cfg.calibration)
    seen: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    fit, compare = pipeline.fit_weights, pipeline.compare_on_selection

    def spy_fit(rows, *a, **k):
        seen.append(("fit", rows["date"].max(), rows["label_end"].max()))
        return fit(rows, *a, **k)

    def spy_compare(rows, *a, **k):
        seen.append(("select", rows["date"].max(), rows["label_end"].max()))
        return compare(rows, *a, **k)

    monkeypatch.setattr(pipeline, "fit_weights", spy_fit)
    monkeypatch.setattr(pipeline, "compare_on_selection", spy_compare)
    audit = pipeline.DateAudit()
    run_calibration(t, cfg, audit)
    assert {s for s, *_ in seen} == {"fit", "select"}
    for stage, last_date, last_label in seen:
        assert last_date < per.holdout_start and last_label < per.holdout_start, stage
        if stage == "fit":  # development rows: outcome known before selection starts
            assert last_label < per.selection_start
    # The holdout is looked at once, last, after every decision.
    names = [s["stage"] for s in audit.stages]
    assert names[-1] == "holdout" and names.count("holdout") == 1
    for s in audit.stages[:-1]:
        assert s["last"] < per.holdout_start.date().isoformat()
        assert s["last_label"] < per.holdout_start.date().isoformat()


def test_embargo_drops_rows_whose_outcome_crosses_a_boundary():
    t = synthetic_table(seed=3)
    per = Periods.from_config(small_cfg().calibration)
    dev = period_rows(t, per.start, per.development_end, per.selection_start, 20)
    assert dev["label_end"].max() < per.selection_start
    crossing = t[(t["date"] <= per.development_end) & (t["label_end"] >= per.selection_start)]
    assert crossing["date"].nunique() == 20  # exactly the last 20 bars of development
    assert not dev.index.isin(crossing.index).any()


def test_removing_the_embargo_lets_a_boundary_leak_inflate_the_fit():
    t = synthetic_table(seed=4, leak_volume=True)
    with_gap = run_calibration(t, small_cfg())
    without = run_calibration(t, small_cfg(embargo_bars=0))
    # Without the gap the fit learns the leaked category and looks better on development than it is.
    assert without["weights"]["tuned"]["volume"] > 0.1 > with_gap["weights"]["tuned"]["volume"]
    assert without["decision"]["fit_ic_development"] > with_gap["decision"]["fit_ic_development"]
    assert (without["periods_summary"]["development"]["ic"]["volume"]["ic"]
            > with_gap["periods_summary"]["development"]["ic"]["volume"]["ic"] + 0.01)


def test_hash_mismatch_hides_the_historical_line(tmp_path, planted):
    _, r = planted
    cfg = MoneaConfig()
    r = {**r, "config_hash": config_hash(cfg), "monea_version": __version__, "demo": False}
    path = save_calibration(r, tmp_path / "calibration.json")
    data, note = load_calibration(cfg, path=path)
    assert data is not None and note is None
    assert "History, not a probability" in historical_line(data, 70.0)

    other = replace(cfg, scoring=replace(cfg.scoring, weights={**cfg.scoring.weights, "trend": 0.5}))
    data, note = load_calibration(other, path=path)
    assert data is None and "settings" in note
    assert load_calibration(cfg, demo=True, path=path)[0] is None  # demo results never show for real data
    path.write_text(json.dumps({**r, "monea_version": "0.0.1"}))
    assert "0.0.1" in load_calibration(cfg, path=path)[1]
    assert load_calibration(cfg, path=tmp_path / "missing.json") == (None, None)


def test_historical_line_wording():
    cal = {"horizon": 20, "display": {"label": "2016–2025", "holdout_only": False, "n_tickers": 50, "bands": [
        {"lo": -100, "hi": -15, "direction": -1, "n": 400, "sufficient": True, "hit": 0.56, "hit_ci": [0.52, 0.6],
         "mean": -0.01, "mean_ci": [-0.02, 0.0]},
        {"lo": -15, "hi": 15, "direction": 0, "n": 900, "sufficient": True, "hit": None, "hit_ci": None,
         "mean": 0.001, "mean_ci": [-0.002, 0.004]},
        {"lo": 15, "hi": 100, "direction": 1, "n": 12, "sufficient": False, "hit": 0.7, "hit_ci": [0.4, 0.9],
         "mean": 0.02, "mean_ci": [0.0, 0.04]}]}}
    line = historical_line(cal, -40)
    assert line.startswith("Historically (2016–2025, 50 tickers, n = 400)")
    assert "went this way 56% of the time (95% CI 52%–60%)" in line
    assert "averaged +0.1%" in historical_line(cal, 3)
    assert "insufficient sample" in historical_line(cal, 100)
    assert "probability" not in historical_line(cal, 100)
    cal["display"].update(label="2024–2025 holdout", holdout_only=True)
    assert historical_line(cal, -40).startswith("In the 2024–2025 holdout (50 tickers, n = 400)")


def test_rows_from_the_engine_are_causal_and_rescorable():
    p = DemoProvider()
    df = p.fetch("AAPL", "5y", "1d")
    spy = p.fetch("SPY", "5y", "1d")["Close"]
    cfg = small_cfg(start="2025-03-03", holdout_end="2025-06-30")
    rows = ticker_rows("AAPL", df, cfg, {"SPY": spy})
    assert len(rows) > 60
    # The stored category means reproduce the engine's score exactly.
    np.testing.assert_allclose(score_with(rows, cfg.scoring.weights, CATS), rows["score"], atol=1e-9)
    # Outcomes are strictly after the bar.
    i = df.index.get_loc(rows["date"].iloc[10])
    c, m = df["Close"], spy.reindex(df.index)
    assert rows["exc_5"].iloc[10] == pytest.approx(c.iloc[i + 5] / c.iloc[i] - m.iloc[i + 5] / m.iloc[i])
    assert rows["label_end"].iloc[10] == df.index[i + 20]
    # Features never use later bars: cutting the data after a date leaves earlier features unchanged.
    cut = df.index.get_loc(pd.Timestamp("2025-05-15"))
    short = ticker_rows("AAPL", df.iloc[: cut + 1], cfg, {"SPY": spy.iloc[: cut + 1]})
    cols = ["score", *[f"cat_{c}" for c in CATS]]
    pd.testing.assert_frame_equal(short[cols], rows[cols].iloc[: len(short)], check_dtype=False)


def test_bootstrap_keeps_dates_together_and_bh_controls_order():
    dates = np.repeat(pd.bdate_range("2020-01-01", periods=50).to_numpy(), 3)
    boot = BlockBootstrap(dates, 5, 10, 0)
    for idx in boot.draws():
        picked = pd.Series(dates[idx]).value_counts()
        assert (picked % 3 == 0).all()  # all three tickers of a date come together
        assert len(idx) == 150
    assert benjamini_hochberg([0.001, 0.04, 0.03, 0.9, float("nan")], 0.05) == [True, False, False, False, False]
    assert benjamini_hochberg([0.01, 0.02, 0.03], 0.05) == [True, True, True]


def test_calibrate_command_writes_result_and_report(tmp_path, monkeypatch):
    from monea.cli import main

    monkeypatch.setenv("MONEA_HOME", str(tmp_path / "home"))
    conf = tmp_path / "c.toml"
    conf.write_text('[calibration]\nstart = "2023-01-02"\ndevelopment_end = "2023-12-31"\n'
                    'selection_end = "2024-12-31"\nholdout_end = "2025-06-30"\nwalk_forward_from = 2024\n'
                    "fit_candidates = 10\n")
    html = tmp_path / "cal.html"
    assert main(["calibrate", "--demo", "AAPL", "KO", "XOM", "--runs", "50", "--jobs", "1", "--config",
                 str(conf), "--html", str(html)]) == 0
    saved = json.loads((tmp_path / "home" / "calibration-demo.json").read_text())
    assert saved["demo"] is True and saved["tickers_used"] == ["AAPL", "KO", "XOM"]
    assert not (tmp_path / "home" / "calibration.json").exists()
    assert "What happened after each score" in html.read_text()


def test_scan_attaches_the_record_only_when_settings_match():
    from monea.data import demo_loader
    from monea.reporting.html import render_dashboard
    from monea.services import scan_tickers

    cfg = MoneaConfig()
    band = {"lo": -100, "hi": 100, "direction": 1, "n": 500, "sufficient": True, "hit": 0.55,
            "hit_ci": [0.51, 0.59], "mean": 0.01, "mean_ci": [0.0, 0.02]}
    cal = {"horizon": 20, "display": {"label": "2016–2025", "holdout_only": False, "n_tickers": 50, "bands": [band]}}
    out = scan_tickers(["AAPL"], cfg, demo_loader, calibration=(cal, None))
    a = out.items[0].analysis
    assert a.history and "History, not a probability" in a.history
    assert json.dumps(a.history)[1:-1] in render_dashboard(out.items, config=cfg)
    hidden = scan_tickers(["AAPL"], cfg, demo_loader, calibration=(None, "made with different settings"))
    assert hidden.items[0].analysis.history is None
    assert hidden.items[0].analysis.history_note == "made with different settings"


def _spearman(a: pd.Series, b: pd.Series) -> float:
    """Reference: Pearson correlation of average ranks (no SciPy needed)."""
    return float(np.corrcoef(a.rank().to_numpy(), b.rank().to_numpy())[0, 1])


def test_bootstrap_ic_is_the_spearman_of_each_resample_reranked():
    rng = np.random.default_rng(11)
    x = np.round(rng.normal(size=300), 1)  # ties on purpose
    y = 0.3 * x + rng.normal(size=300)
    x[::17] = np.nan
    pair = SpearmanPair(x, y)
    for _ in range(5):
        idx = rng.integers(0, 300, 300)  # with replacement: repeated rows
        m = np.bincount(idx, minlength=300).astype(float)
        xs, ys = pd.Series(x[idx]), pd.Series(y[idx])
        ok = xs.notna()
        assert pair.ic(m) == pytest.approx(_spearman(xs[ok], ys[ok]), abs=1e-12)
    ok = np.isfinite(x)
    assert pair.ic() == pytest.approx(_spearman(pd.Series(x[ok]), pd.Series(y[ok])), abs=1e-12)


def test_rare_categories_are_not_pruned_for_lack_of_data():
    t = synthetic_table(edge=0.6, seed=6)
    t["cat_harmonic"] = np.nan
    t.loc[t.index[::4000], "cat_harmonic"] = 0.8  # a handful of readings: too few to judge
    r = run_calibration(t, small_cfg())
    assert not r["periods_summary"]["development"]["ic"]["harmonic"]["sufficient"]
    assert "harmonic" not in r["decision"]["indistinguishable"]
    assert "harmonic" not in r["decision"]["pruned"]


def test_calibration_measures_outcomes_against_the_market_with_relative_strength_off():
    from monea.data import demo_loader
    from monea.services import calibrate

    cfg = small_cfg(start="2023-01-02", development_end="2023-12-31", selection_end="2024-12-31",
                    holdout_end="2025-06-30", walk_forward_from=2024, fit_candidates=5, bootstrap_runs=30)
    cfg = replace(cfg, relative=replace(cfg.relative, enabled=False))
    r = calibrate(cfg, demo_loader, ["AAPL", "KO"], jobs=1, demo=True)
    assert r["display"]["n"] > 100
    assert r["periods_summary"]["development"]["n"] > 100


def test_universe_presets_resolve_and_unknown_names_fail():
    from monea.config import DOW30_2015, load_config, resolve_universe

    name, tickers, rule, bias = resolve_universe("dow30-2015")
    assert name == "dow30-2015" and tickers == DOW30_2015 and len(set(tickers)) == 30
    assert "2015-12-31" in rule and "no hindsight" in bias
    assert resolve_universe(MoneaConfig().calibration.universe)[0] == "handpicked-2026"
    assert resolve_universe(("AAA", "BBB"))[0] == "custom"
    with pytest.raises(ValueError, match="presets"):
        resolve_universe("sp500-1999")
    assert load_config(**{"calibration": {"universe": "dow30-2015"}}).calibration.universe == "dow30-2015"


def test_rule_based_universe_lists_the_members_it_lost(monkeypatch):
    from monea.config import UNIVERSE_PRESETS
    from monea.data import demo_loader
    from monea.exceptions import DataProviderError as DataError
    from monea.services import calibrate

    monkeypatch.setitem(UNIVERSE_PRESETS, "tiny-2015",
                        (("AAPL", "KO", "GONE", "LATE", "ENDED"), "a test rule", "bias"))

    def loader(t, period, interval):
        if t == "GONE":
            raise DataError("no data for GONE")
        df, rep = demo_loader({"LATE": "XOM", "ENDED": "CVX"}.get(t, t), period, interval)
        if t == "LATE":
            df = df[df.index >= "2023-06-01"]
        if t == "ENDED":  # merged away mid-evaluation
            df = df[df.index <= "2024-09-30"]
        return df, rep

    cfg = small_cfg(start="2023-01-02", development_end="2023-12-31", selection_end="2024-12-31",
                    holdout_end="2025-06-30", walk_forward_from=2024, fit_candidates=5, bootstrap_runs=30)
    r = calibrate(cfg, loader, jobs=1, demo=True, universe_name="tiny-2015")
    assert r["universe_name"] == "tiny-2015" and r["universe_rule"] == "a test rule"
    assert set(r["lost"]) == {"GONE", "LATE", "ENDED"} and "2023-06-01" in r["lost"]["LATE"]
    assert "ends 2024-09-30" in r["lost"]["ENDED"]
    assert r["survivorship"] == "bias"
    from monea.reporting.calibration_report import calibration_html, calibration_text

    assert "Missing or partial: GONE" in calibration_text(json_ready(r))
    assert "a test rule" in calibration_html(json_ready(r))

"""Relative strength (Phase 8.1): betas, sector choice, residuals, causality, evidence weight 0."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monea import MoneaConfig, analyze
from monea.config import RelativeConfig
from monea.data import demo_loader
from monea.engine import analyze_at, build_context
from monea.market.relative import benchmarks_for, compute_relative, snapshot
from monea.reporting import to_dict, to_text
from monea.services import load_benchmarks
from tests.conftest import ohlcv_from_close


def market_world(seed=0, n=700, beta_m=1.5, beta_s=0.8, plant=0.0, plant_bars=20):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    mkt = rng.normal(0.0003, 0.01, n)
    tech, energy = rng.normal(0, 0.008, n), rng.normal(0, 0.008, n)
    stock = beta_m * mkt + beta_s * tech + rng.normal(0, 0.006, n)
    stock[-plant_bars:] += plant
    px = lambda r: pd.Series(100 * np.exp(np.cumsum(r)), index=idx)  # noqa: E731
    return px(stock), px(mkt), {"XLK": px(mkt + tech), "XLE": px(0.9 * mkt + energy)}


def test_recovers_betas_and_picks_the_true_sector():
    stock, mkt, sectors = market_world()
    s = snapshot(compute_relative(stock, mkt, sectors, RelativeConfig(), "SPY"), len(stock) - 1)
    assert s.sector == "XLK" and "best fit" in s.sector_note
    assert s.beta_market == pytest.approx(1.5, abs=0.2)
    assert s.beta_sector == pytest.approx(0.8, abs=0.2)
    assert s.r2 > 0.8


def test_planted_outperformance_shows_as_positive_residual_and_large_z():
    stock, mkt, sectors = market_world(plant=0.006)
    s = snapshot(compute_relative(stock, mkt, sectors, RelativeConfig(), "SPY"), len(stock) - 1)
    assert s.resid_20 == pytest.approx(np.expm1(20 * 0.006), abs=0.05)
    assert s.z_20 > 3
    quiet = snapshot(compute_relative(*market_world()[:2], market_world()[2], RelativeConfig(), "SPY"),
                     len(stock) - 1)
    assert abs(quiet.z_20) < 3


def test_market_only_stock_has_no_sector_and_unit_beta():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2022-01-03", periods=500)
    mkt = rng.normal(0, 0.01, 500)
    px = lambda r: pd.Series(100 * np.exp(np.cumsum(r)), index=idx)  # noqa: E731
    rs = compute_relative(px(mkt + rng.normal(0, 0.004, 500)), px(mkt), {}, RelativeConfig(), "SPY", "configured")
    s = snapshot(rs, 499)
    assert s.sector is None and s.beta_sector is None and s.beta_market == pytest.approx(1.0, abs=0.1)


def test_values_at_bar_k_ignore_later_bars():
    stock, mkt, sectors = market_world(n=600)
    k = 450
    full = compute_relative(stock, mkt, sectors, RelativeConfig(), "SPY")
    cut = compute_relative(stock.iloc[: k + 1], mkt.iloc[: k + 1], {s: v.iloc[: k + 1] for s, v in sectors.items()},
                           RelativeConfig(), "SPY")
    a, b = snapshot(full, k), snapshot(cut, k)
    assert (a.beta_market, a.beta_sector, a.resid_20, a.z_20, a.sector) == (
        b.beta_market, b.beta_sector, b.resid_20, b.z_20, b.sector)


def test_needs_minimum_history():
    stock, mkt, sectors = market_world(n=100)
    rs = compute_relative(stock, mkt, sectors, RelativeConfig(), "SPY")
    assert snapshot(rs, 99) is None


@pytest.mark.parametrize("ticker, market, n_sectors, note", [
    ("PANW", "SPY", 11, "auto"),
    ("SAP.DE", "^GDAXI", 0, "exchange"),
    ("ENI.MI", "FTSEMIB.MI", 0, "exchange"),
    ("SPY", None, 0, "index"),
    ("^GSPC", None, 0, "index"),
    ("XLK", "SPY", 0, "sector ETF"),
])
def test_benchmark_plan(ticker, market, n_sectors, note):
    plan = benchmarks_for(ticker, RelativeConfig())
    assert plan.market == market and len(plan.sectors) == n_sectors
    assert note in plan.sector_reason or plan.sector_reason == note
    assert benchmarks_for("PANW", RelativeConfig(sector_map={"PANW": "xlk"})).sectors == ("XLK",)


def test_engine_integration_is_causal_and_weight_zero(random_walk_df):
    cfg = MoneaConfig()
    df, _ = demo_loader("CAUSAL", "2y", "1d")
    bench, _ = load_benchmarks(["CAUSAL"], cfg, demo_loader)
    a = analyze(df, cfg, ticker="CAUSAL", benchmarks=bench)
    assert a.relative is not None and a.relative.market == "SPY"
    # weight 0: shown as informational, never in the score or the supporting count
    assert all(e.category != "relative" for e in a.signal.supporting + a.signal.conflicting + a.signal.neutral)
    assert any(e.category == "relative" for e in a.signal.informational)
    assert "relative" not in a.signal.category_scores
    without = analyze(df, cfg, ticker="CAUSAL")
    assert without.signal.score == a.signal.score
    # analyze_at(full context, k) equals analysis on data cut at k (benchmarks cut too)
    k = 400
    ctx = build_context(df, cfg, "CAUSAL", bench)
    cut = {s: v[v.index <= df.index[k]] for s, v in bench.items()}
    assert to_dict(analyze_at(ctx, k, ticker="CAUSAL")) == to_dict(
        analyze(df.iloc[: k + 1], cfg, ticker="CAUSAL", benchmarks=cut))


def test_relative_weight_can_be_switched_on():
    cfg = MoneaConfig()
    on = MoneaConfig(scoring=cfg.scoring.__class__(weights={**cfg.scoring.weights, "relative": 0.2}))
    df, _ = demo_loader("SWITCH", "2y", "1d")
    bench, _ = load_benchmarks(["SWITCH"], cfg, demo_loader)
    a = analyze(df, on, ticker="SWITCH", benchmarks=bench)
    assert not any(e.category == "relative" for e in a.signal.informational)


def test_reports_and_missing_benchmark(random_walk_df):
    cfg = MoneaConfig()
    df, _ = demo_loader("REP", "2y", "1d")
    bench, _ = load_benchmarks(["REP"], cfg, demo_loader)
    a = analyze(df, cfg, ticker="REP", benchmarks=bench)
    assert "## Relative strength" in to_text(a) and to_dict(a)["relative"]["available"] is True
    b = analyze(df, cfg, ticker="REP", benchmarks={})
    assert b.relative is None and "SPY" in b.relative_note and "Not available" in to_text(b)
    c = analyze(ohlcv_from_close(np.linspace(10, 20, 300)), cfg, ticker="SPY", benchmarks=bench)
    assert c.relative is None and "market index" in c.relative_note


def test_load_benchmarks_reports_failures():
    from monea.exceptions import DataProviderError

    def loader(t, p, i):
        if t == "XLE":
            raise DataProviderError("down")
        return demo_loader(t, p, i)

    closes, errors = load_benchmarks(["PANW"], MoneaConfig(), loader)
    assert "SPY" in closes and "XLE" in errors and len(closes) == 11
    off = MoneaConfig(relative=RelativeConfig(enabled=False))
    assert load_benchmarks(["PANW"], off, loader) == ({}, {})


def test_lone_auto_sector_needs_a_positive_fit_but_configured_one_is_kept():
    rng = np.random.default_rng(7)
    n = 600
    idx = pd.bdate_range("2022-01-03", periods=n)
    mkt, f = rng.normal(0, 0.01, n), rng.normal(0, 0.008, n)
    px = lambda r: pd.Series(100 * np.exp(np.cumsum(r)), index=idx)  # noqa: E731
    stock = px(mkt - 0.8 * f + rng.normal(0, 0.005, n))  # negatively related to the only sector left
    only = {"XLE": px(mkt + f)}  # e.g. the other ten sector ETFs failed to load
    auto = snapshot(compute_relative(stock, px(mkt), only, RelativeConfig(), "SPY", "auto"), n - 1)
    assert auto.sector is None and auto.beta_sector is None  # falls back to market only
    fixed = snapshot(compute_relative(stock, px(mkt), only, RelativeConfig(), "SPY", "configured"), n - 1)
    assert fixed.sector == "XLE" and fixed.beta_sector < 0  # the user's explicit choice is respected


def _factor_world(load: float, n: int = 600, seed: int = 11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    mkt, f, g = rng.normal(0, 0.01, n), rng.normal(0, 0.008, n), rng.normal(0, 0.008, n)
    px = lambda r: pd.Series(100 * np.exp(np.cumsum(r)), index=idx)  # noqa: E731
    stock = px(mkt + load * f + rng.normal(0, 0.008, n))
    return stock, px(mkt), {"XLF": px(mkt + f), "XLE": px(mkt + g)}, n


def test_weak_best_sector_fit_falls_back_to_market_only_and_names_the_closest():
    stock, spy, sectors, n = _factor_world(load=0.15)  # a faint link: correlation around 0.15
    rs = snapshot(compute_relative(stock, spy, sectors, RelativeConfig(), "SPY", "auto"), n - 1)
    assert rs.sector is None and rs.beta_sector is None
    assert "closest: XLF" in rs.sector_note and "market alone" in rs.sector_note


def test_clear_sector_fit_is_used_and_threshold_is_configurable():
    stock, spy, sectors, n = _factor_world(load=1.0)
    rs = snapshot(compute_relative(stock, spy, sectors, RelativeConfig(), "SPY", "auto"), n - 1)
    assert rs.sector == "XLF" and "best fit" in rs.sector_note
    weak, spy, sectors, n = _factor_world(load=0.15)
    loose = RelativeConfig(sector_min_corr=0.0)
    assert snapshot(compute_relative(weak, spy, sectors, loose, "SPY", "auto"), n - 1).sector == "XLF"
    fixed = snapshot(compute_relative(weak, spy, sectors, RelativeConfig(), "SPY", "configured"), n - 1)
    assert fixed.sector == "XLF"  # a configured sector is used whatever its fit


def test_no_sector_result_is_kept_until_the_next_scheduled_reselection(monkeypatch):
    stock, spy, sectors, n = _factor_world(load=0.15)
    calls = []
    real = np.corrcoef
    monkeypatch.setattr(np, "corrcoef", lambda *a, **k: calls.append(1) or real(*a, **k))
    cfg = RelativeConfig()
    compute_relative(stock, spy, sectors, cfg, "SPY", "auto")
    searches = len(calls) / len(sectors)
    assert searches <= (n - cfg.min_obs) / cfg.reselect_every + 2  # ~8 searches, not one per bar (~480)

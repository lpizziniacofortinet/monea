"""Watchlist correlation (Phase 8.2)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import monea.cli as cli
from monea.market.correlation import cluster_order, effective_bets, watchlist_correlation

IDX = pd.bdate_range("2025-01-01", periods=300)


def px(r):
    return pd.Series(100 * np.exp(np.cumsum(r)), index=IDX)


def test_effective_bets_limits():
    assert effective_bets(np.ones((5, 5))) == pytest.approx(1.0)
    assert effective_bets(np.eye(5)) == pytest.approx(5.0)
    rng = np.random.default_rng(0)
    v = watchlist_correlation({f"T{i}": px(rng.normal(0, 0.01, 300)) for i in range(6)})
    assert v.effective_bets == pytest.approx(6, abs=0.8)
    same = px(rng.normal(0, 0.01, 300))
    v = watchlist_correlation({"A": same, "B": same * 2, "C": same * 3})
    assert v.effective_bets == pytest.approx(1.0, abs=0.01)


def test_residual_view_removes_the_shared_market():
    rng = np.random.default_rng(1)
    mkt = rng.normal(0, 0.01, 300)
    closes = {f"T{i}": px(mkt + rng.normal(0, 0.004, 300)) for i in range(5)}
    v = watchlist_correlation(closes, px(mkt), "SPY")
    assert v.effective_bets < 1.6  # prices all look alike...
    assert v.effective_bets_residual == pytest.approx(5, abs=0.8)  # ...but the bets are independent
    assert "SPY" in v.sentence() and v.top_pairs == []  # nothing genuinely alike after the market


def test_clusters_sit_together_and_top_pairs_found():
    rng = np.random.default_rng(2)
    mkt, tech, energy = (rng.normal(0, 0.01, 300) for _ in range(3))
    closes = {}
    for name in ("T1", "E1", "T2", "E2", "T3"):
        f = tech if name.startswith("T") else energy
        closes[name] = px(mkt + f + rng.normal(0, 0.003, 300))
    v = watchlist_correlation(closes, px(mkt), "SPY")
    groups = ["T" if t.startswith("T") else "E" for t in v.tickers]
    assert groups in (["T", "T", "T", "E", "E"], ["E", "E", "T", "T", "T"])  # contiguous blocks
    assert all(a[0] == b[0] for a, b, _ in v.top_pairs) and len(v.top_pairs) == 3
    order = cluster_order(np.array([[1, .9, 0], [.9, 1, 0], [0, 0, 1.]]))
    assert abs(order.index(0) - order.index(1)) == 1


def test_short_history_flat_and_market_itself():
    rng = np.random.default_rng(3)
    mkt = rng.normal(0, 0.01, 300)
    short = px(rng.normal(0, 0.01, 300)).iloc[-30:]
    flat = pd.Series(50.0, index=IDX)
    v = watchlist_correlation({"A": px(rng.normal(0, 0.01, 300)), "B": px(rng.normal(0, 0.01, 300)),
                               "SHORT": short, "FLAT": flat, "SPY": px(mkt)}, px(mkt), "SPY")
    assert set(v.tickers) == {"A", "B", "SPY"}
    assert "SHORT" in v.dropped and "FLAT" in v.dropped and "SPY" in v.dropped
    k = v.tickers.index("SPY")
    assert np.isnan(v.residual[k]).all() and np.isfinite(v.raw).all()
    assert watchlist_correlation({"A": px(mkt)}) is None
    assert watchlist_correlation({"A": px(mkt), "S": short}) is None


def test_scan_reports_correlation_in_text_json_and_dashboard(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("MONEA_HOME", str(tmp_path))
    out = tmp_path / "w.html"
    assert cli.main(["scan", "AAA", "BBB", "CCC", "--demo", "--html", str(out)]) == 0
    assert "independent bets" in capsys.readouterr().out
    html = out.read_text()
    data = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0].replace("<\\/", "</"))
    c = data["correlation"]
    assert sorted(c["tickers"]) == ["AAA", "BBB", "CCC"] and len(c["raw"]) == 3 and c["residual"] is not None
    assert cli.main(["scan", "AAA", "BBB", "--demo", "--json", "--no-html"]) == 0
    assert json.loads(capsys.readouterr().out)["correlation"]["effectiveBets"] > 1
    # filter chips are scoped: the correlation buttons must not count as filters
    assert 'querySelectorAll(".chip")' not in html

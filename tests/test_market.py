import numpy as np
import pytest

from monea.config import RegimeConfig, SwingConfig
from monea.market import analyze_structure, classify_regime, find_levels, nearest_levels
from monea.patterns import detect_swings
from tests.conftest import ohlcv_from_close, path_from_waypoints

SW = SwingConfig(method="percent", percent=0.05)


def _structure(points, bars=10):
    df = ohlcv_from_close(path_from_waypoints(points, bars))
    return df, analyze_structure(df, detect_swings(df, SW))


def test_uptrend_labels_and_bos():
    _, ms = _structure([100, 120, 110, 135, 122, 150, 140, 165])
    labels = [ls.label for ls in ms.swings]
    assert labels[-4:] == ["HH", "HL", "HH", "HL"]
    assert ms.trend == "bullish"
    assert all(e.direction == "bullish" for e in ms.events)
    assert ms.events[-1].kind == "BOS"


def test_choch_on_break_against_trend():
    _, ms = _structure([100, 120, 110, 135, 122, 150, 140, 148, 115])
    last = ms.last_event
    assert (last.kind, last.direction) == ("CHoCH", "bearish")
    assert last.level == pytest.approx(140)
    assert ms.trend == "bearish"


def test_structure_events_use_only_confirmed_swings():
    df, ms = _structure([100, 120, 110, 135, 122, 150, 140, 165])
    for e in ms.events:
        assert e.broken_swing.confirmed_at <= e.bar


def test_levels_cluster_and_nearest():
    _, ms = _structure([100, 120, 101, 121, 100.5, 119.5, 110])
    sw = [ls.swing for ls in ms.swings]
    levels = find_levels(sw, 110, tolerance=2.0)
    assert sorted(lv.touches for lv in levels) == [3, 3]
    sup, res = nearest_levels(levels, 110)
    assert sup.price == pytest.approx(100.5, abs=0.6) and sup.kind == "support"
    assert res.price == pytest.approx(120, abs=0.6) and res.kind == "resistance"


def test_regime_trending_and_ranging():
    rng = np.random.default_rng(1)
    up = np.linspace(100, 220, 300) + rng.normal(0, 0.5, 300)
    r = classify_regime(ohlcv_from_close(up, wick=0.5))
    assert r.trend == "trending_bullish" and r.reasons

    down = up[::-1]
    assert classify_regime(ohlcv_from_close(down, wick=0.5)).trend == "trending_bearish"

    t = np.arange(300)
    side = 100 + 3 * np.sin(t / 3) + rng.normal(0, 0.5, 300)
    assert classify_regime(ohlcv_from_close(side, wick=0.3)).trend == "ranging"


def test_volatility_regime():
    rng = np.random.default_rng(2)
    calm = 100 + np.cumsum(rng.normal(0, 0.2, 280))
    wild = calm[-1] + np.cumsum(rng.normal(0, 3, 20))
    r = classify_regime(ohlcv_from_close(np.concatenate([calm, wild]), wick=0.1))
    assert r.volatility == "high"
    calm2 = np.concatenate([100 + np.cumsum(rng.normal(0, 2, 280)), np.full(20, 100.0)])
    assert classify_regime(ohlcv_from_close(calm2, wick=0.01)).volatility == "low"


def test_regime_insufficient_history():
    r = classify_regime(ohlcv_from_close(np.linspace(100, 110, 20)), RegimeConfig())
    assert r.trend == "unknown" and r.volatility == "unknown"

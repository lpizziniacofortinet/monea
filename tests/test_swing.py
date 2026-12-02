import numpy as np

from monea.config import SwingConfig
from monea.patterns import detect_swings
from tests.conftest import ohlcv_from_close, path_from_waypoints

PCT = SwingConfig(method="percent", percent=0.05)


def test_swings_alternate_and_are_confirmed_after_extreme(random_walk_df):
    res = detect_swings(random_walk_df, SwingConfig())
    kinds = [s.kind for s in res.swings]
    assert len(kinds) > 5
    assert all(a != b for a, b in zip(kinds, kinds[1:], strict=False))
    assert all(s.confirmed_at > s.index for s in res.swings)
    if res.pending:
        assert res.pending.kind != res.swings[-1].kind


def test_waypoints_are_recovered():
    pts = [100, 130, 110, 150, 120, 140]
    df = ohlcv_from_close(path_from_waypoints(pts, 10))
    res = detect_swings(df, PCT)
    assert [round(s.price) for s in res.swings] == [100, 130, 110, 150, 120]
    assert res.pending.price == 140 and res.pending.kind == "high"


def test_small_moves_are_ignored():
    pts = [100, 102, 101, 103, 102, 120, 110]
    df = ohlcv_from_close(path_from_waypoints(pts, 5))
    res = detect_swings(df, PCT)
    assert [round(s.price) for s in res.swings] == [100, 120]


def test_no_lookahead_prefix_consistency(random_walk_df):
    """Swings known at bar k must be identical whether or not later bars exist."""
    full = detect_swings(random_walk_df, SwingConfig())
    for k in (120, 250, 400):
        prefix = detect_swings(random_walk_df.iloc[: k + 1], SwingConfig())
        assert prefix.swings == full.known_at(k)


def test_atr_method_uses_high_low():
    close = path_from_waypoints([100, 120, 100, 120], 15)
    df = ohlcv_from_close(close, wick=2.0)
    res = detect_swings(df, SwingConfig(method="atr", atr_period=5, atr_multiplier=2))
    assert np.isclose(res.swings[0].price, 98.0)  # Low, not Close
    assert np.isclose(res.swings[1].price, 122.0)  # High, not Close

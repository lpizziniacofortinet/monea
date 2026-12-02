import numpy as np
import pandas as pd
import pytest

from monea.indicators import (
    adx,
    atr,
    bollinger_bands,
    ema,
    macd,
    obv,
    relative_volume,
    rsi,
    sma,
    true_range,
)
from tests.conftest import ohlcv_from_close


def ref_rsi(close, n=14):
    """Straightforward loop implementation of Wilder's RSI."""
    d = np.diff(close)
    g, l_ = np.clip(d, 0, None), np.clip(-d, 0, None)
    ag, al = g[:n].mean(), l_[:n].mean()
    out = [np.nan] * n + [100 - 100 / (1 + ag / al)]
    for i in range(n, len(d)):
        ag = (ag * (n - 1) + g[i]) / n
        al = (al * (n - 1) + l_[i]) / n
        out.append(100 - 100 / (1 + ag / al))
    return np.array(out)


def test_rsi_matches_reference(random_walk_df):
    c = random_walk_df["Close"]
    np.testing.assert_allclose(rsi(c).to_numpy(), ref_rsi(c.to_numpy()), equal_nan=True)


def test_rsi_edge_cases():
    up = pd.Series(np.arange(1, 40, dtype=float))
    assert rsi(up).iloc[-1] == 100
    assert rsi(up[::-1].reset_index(drop=True)).iloc[-1] == 0
    assert rsi(pd.Series(np.full(30, 5.0))).iloc[-1] == 50
    r = rsi(up)
    assert r.iloc[:14].isna().all() and r.notna().iloc[14]
    assert rsi(pd.Series([1.0, 2.0, 3.0])).isna().all()  # insufficient history


def test_true_range_and_atr_by_hand():
    df = pd.DataFrame(
        {"Open": [10, 11, 12, 11], "High": [11, 13, 12.5, 12], "Low": [9, 10.5, 10, 9],
         "Close": [10.5, 12, 11, 11.5], "Volume": [1, 1, 1, 1]}, dtype=float)
    # TR: 2, max(2.5, 2.5, 0)=2.5, max(2.5, .5, 2)=2.5, max(3, 1, 2)=3
    np.testing.assert_allclose(true_range(df), [2, 2.5, 2.5, 3])
    a = atr(df, 3)
    assert np.isnan(a.iloc[1])
    assert a.iloc[2] == pytest.approx(7 / 3)
    assert a.iloc[3] == pytest.approx((7 / 3 * 2 + 3) / 3)


def test_sma_ema_macd(random_walk_df):
    c = random_walk_df["Close"]
    assert sma(c, 5).iloc[4] == pytest.approx(c.iloc[:5].mean())
    assert sma(c, 5).iloc[:4].isna().all()
    e = ema(c, 10)
    alpha = 2 / 11
    assert e.iloc[50] == pytest.approx(alpha * c.iloc[50] + (1 - alpha) * e.iloc[49])
    m = macd(c)
    np.testing.assert_allclose(m["macd"], ema(c, 12) - ema(c, 26), equal_nan=True)
    np.testing.assert_allclose(m["histogram"], m["macd"] - m["signal"], equal_nan=True)
    with pytest.raises(ValueError):
        macd(c, 26, 12)


def test_adx_trend_and_bounds(random_walk_df):
    trend = ohlcv_from_close(np.linspace(100, 200, 120), wick=0.5)
    d = adx(trend)
    assert d["adx"].iloc[-1] > 40
    assert d["plus_di"].iloc[-1] > d["minus_di"].iloc[-1]
    rw = adx(random_walk_df)["adx"].dropna()
    assert ((rw >= 0) & (rw <= 100)).all()
    assert adx(trend)["adx"].iloc[: 2 * 14 - 1].isna().all()


def test_bollinger():
    flat = pd.Series(np.full(30, 10.0))
    bb = bollinger_bands(flat)
    assert bb["bandwidth"].iloc[-1] == 0 and np.isnan(bb["percent_b"].iloc[-1])
    s = pd.Series(np.arange(20, dtype=float))
    bb = bollinger_bands(s)
    assert bb["upper"].iloc[-1] == pytest.approx(9.5 + 2 * np.std(np.arange(20)))


def test_obv_and_relative_volume():
    df = pd.DataFrame({"Close": [10, 11, 11, 10, 12.0], "Volume": [100, 200, 300, 400, 500.0]})
    np.testing.assert_allclose(obv(df), [0, 200, 200, -200, 300])
    v = pd.Series([100.0, 100, 100, 400])
    rv = relative_volume(v, 3)
    assert rv.iloc[3] == pytest.approx(4.0)  # baseline excludes the spike itself
    assert relative_volume(pd.Series([0.0, 0, 0, 10]), 3).isna().iloc[3]

"""Deterministic synthetic data helpers (no network access in tests)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def path_from_waypoints(points: list[float], bars_per_leg: int = 10) -> np.ndarray:
    """Piecewise-linear close series through ``points``."""
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:], strict=True):
        out.extend(np.linspace(a, b, bars_per_leg + 1)[1:])
    return np.asarray(out, dtype=float)


def ohlcv_from_close(
    close: np.ndarray,
    wick: float = 0.0,
    volume: float | np.ndarray = 1_000.0,
    start: str = "2024-01-01",
    freq: str = "D",
) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    vol = np.broadcast_to(np.asarray(volume, dtype=float), close.shape).copy()
    idx = pd.date_range(start, periods=len(close), freq=freq)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx
    )


def ideal_xabcd(xb: float, xd: float, cd_bc: float, bullish: bool = True,
                x: float = 100.0, xa: float = 100.0) -> list[float]:
    """Build X, A, B, C, D hitting the given AB/XA, AD/XA and CD/BC exactly."""
    s = 1.0 if bullish else -1.0
    a = x + s * xa
    b = a - s * xb * xa
    d = a - s * xd * xa
    ac = (xd - xb) / ((cd_bc - 1) * xb)  # solves CD/BC = cd_bc given B and D
    c = b + s * ac * xb * xa
    return [x, a, b, c, d]


@pytest.fixture
def random_walk_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, 500)))
    vol = rng.integers(800, 1200, 500).astype(float)
    df = ohlcv_from_close(close, volume=vol)
    span = np.abs(rng.normal(0, 0.006, 500)) * close
    df["High"] += span
    df["Low"] -= span
    return df


@pytest.fixture(autouse=True)
def _isolated_monea_home(tmp_path_factory, monkeypatch):
    """Every test gets its own Monea home, so nothing touches the developer's cache, calibration or journal."""
    monkeypatch.setenv("MONEA_HOME", str(tmp_path_factory.mktemp("monea-home")))


@pytest.fixture(autouse=True)
def _no_network_snapshots(request, monkeypatch):
    """Scans in tests never fetch company snapshots from Yahoo (test_fundamentals tests that code itself)."""
    if request.module.__name__.endswith("test_fundamentals"):
        return
    from monea.data import fundamentals

    monkeypatch.setattr(fundamentals, "fetch_snapshot", lambda ticker, today=None: None)

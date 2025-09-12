import numpy as np
import pytest

from patterns import detect_harmonic_pattern
from patterns import detect_key_points

@pytest.mark.parametrize("ratio", [0.786, 0.886])
def test_detect_butterfly_ratio_range(ratio):
    XA = 100.0
    AB = -ratio * XA
    BC = 0.5 * abs(AB)  # midway retracement of AB
    CD = -2.0 * BC      # extension of BC
    prices = np.array([0.0, XA, XA + AB, XA + AB + BC, XA + AB + BC + CD])

    pattern = detect_harmonic_pattern(prices)
    assert pattern == "Bullish Butterfly"


def test_detect_key_points_accepts_2d_arrays():
    """detect_key_points should handle column-vector inputs."""
    prices = np.array([0, 1] * 13, dtype=float)
    expected = detect_key_points(prices)
    result = detect_key_points(prices.reshape(-1, 1))
    assert result == expected

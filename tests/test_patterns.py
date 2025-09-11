import numpy as np
import pytest

from patterns import detect_harmonic_pattern

@pytest.mark.parametrize("ratio", [0.786, 0.886])
def test_detect_butterfly_ratio_range(ratio):
    XA = 100.0
    AB = -ratio * XA
    BC = 0.5 * abs(AB)  # midway retracement of AB
    CD = -2.0 * BC      # extension of BC
    prices = np.array([0.0, XA, XA + AB, XA + AB + BC, XA + AB + BC + CD])

    pattern = detect_harmonic_pattern(prices)
    assert pattern == "Bullish Butterfly"

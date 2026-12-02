"""Compatibility tests for the v0.1 ``patterns.py`` API."""

import numpy as np
import pytest

from patterns import detect_harmonic_pattern, detect_key_points
from tests.conftest import ideal_xabcd


@pytest.mark.parametrize("xd", [1.27, 1.30])
def test_detect_butterfly(xd):
    # v0.1's butterfly test omitted the defining D ratio (AD/XA = 1.27) and
    # accepted AB/XA up to 0.886; it now uses Carney's specification.
    prices = np.array(ideal_xabcd(0.786, xd, 1.9))
    assert detect_harmonic_pattern(prices) == "Bullish Butterfly"


def test_detect_harmonic_pattern_rejects_non_pattern():
    assert detect_harmonic_pattern(np.array([0.0, 100, 21.4, 60.7, -17.9])) is None
    assert detect_harmonic_pattern(np.array([1.0, 2.0])) is None


def test_detect_key_points_accepts_2d_arrays():
    """detect_key_points should handle column-vector inputs."""
    prices = np.array([10, 12] * 13, dtype=float)
    expected = detect_key_points(prices)
    result = detect_key_points(prices.reshape(-1, 1))
    assert result == expected
    assert len(result) > 10

import pytest

from monea.config import HarmonicConfig, SwingConfig
from monea.patterns import SPECS, check_xabcd, classify_points, detect_swings
from monea.patterns.harmonic import compute_prz, find_harmonic_patterns
from tests.conftest import ideal_xabcd, ohlcv_from_close, path_from_waypoints

TOL = 0.04
# (xb, xd, cd_bc) choices inside each Carney spec
IDEAL = {
    "Gartley": (0.618, 0.786, 1.45),
    "Bat": (0.45, 0.886, 2.1),
    "Butterfly": (0.786, 1.27, 1.9),
    "Crab": (0.618, 1.618, 3.1),
}


@pytest.mark.parametrize("name", list(IDEAL))
@pytest.mark.parametrize("bullish", [True, False])
def test_textbook_patterns_classified_with_direction(name, bullish):
    pts = ideal_xabcd(*IDEAL[name], bullish=bullish)
    matches = classify_points(pts, TOL)
    assert matches, f"{name} not detected"
    best = matches[0]
    assert best.spec == name
    assert best.direction == ("bullish" if bullish else "bearish")
    assert best.ratios["xd"] == pytest.approx(IDEAL[name][1])
    assert best.ratios["cd_bc"] == pytest.approx(IDEAL[name][2])
    assert best.quality > 95


def test_v01_regression_bullish_gartley_not_bearish():
    """v0.1 labelled this textbook bullish Gartley as bearish."""
    best = classify_points([100, 200, 138.2, 176.5, 121.4], TOL)[0]
    assert (best.direction, best.spec) == ("bullish", "Gartley")


@pytest.mark.parametrize("delta, valid", [(0.039, True), (-0.039, True), (0.041, False)])
def test_borderline_d_ratio(delta, valid):
    xb, xd, k = IDEAL["Gartley"]
    pts = ideal_xabcd(xb, xd + delta, k)
    chk = check_xabcd(pts, SPECS["Gartley"], TOL)
    assert chk.valid is valid
    if valid:
        assert chk.scores["xd"] == pytest.approx(1 - abs(delta) / TOL)
    else:
        assert any("AD/XA" in f for f in chk.failures)


def test_d_ratio_is_required_to_distinguish_patterns():
    # Valid Gartley B/C/CD geometry but D at the Bat level (0.886): not a Gartley.
    pts = ideal_xabcd(0.618, 0.886, 1.5)
    assert check_xabcd(pts, SPECS["Gartley"], TOL).valid is False


def test_inconsistent_leg_direction_rejected():
    pts = [100, 200, 138.2, 120, 110]  # BC goes down: legs don't alternate
    chk = check_xabcd(pts, SPECS["Gartley"], TOL)
    assert not chk.valid and any("BC leg" in f for f in chk.failures)
    assert classify_points([100, 100, 90, 95, 92], TOL) == []  # zero XA


def test_prz_brackets_ideal_d():
    x, a, b, c, d = ideal_xabcd(*IDEAL["Gartley"])
    prz = compute_prz(x, a, b, c, SPECS["Gartley"], TOL)
    assert prz.contains(d)
    assert prz.xd_level == pytest.approx(d)
    assert prz.high - prz.low == pytest.approx(2 * TOL * (a - x))


def _series(points, tail=None, bars=12):
    wp = [130, *points] + ([tail] if tail is not None else [])
    return ohlcv_from_close(path_from_waypoints(wp, bars))


SW = SwingConfig(method="percent", percent=0.05)
HC = HarmonicConfig(tolerance=TOL)


def test_completed_pattern_end_to_end_from_prices():
    pts = ideal_xabcd(*IDEAL["Gartley"])
    df = _series(pts, tail=150)  # reversal after D confirms it
    res = detect_swings(df, SW)
    found = [p for p in find_harmonic_patterns(res, len(df) - 1, HC) if p.status == "completed"]
    assert [p.label for p in found] == ["Bullish Gartley"]
    p = found[0]
    assert p.points["D"].price == pytest.approx(pts[4])
    assert p.known_at == p.points["D"].confirmed_at > p.points["D"].index
    assert "AD/XA" in p.ratio_report()


def test_forming_pattern_potential_active_and_overshoot():
    x, a, b, c, d = ideal_xabcd(*IDEAL["Gartley"])
    # CD leg en route, still above the PRZ
    df = _series([x, a, b, c, 150.0])
    pats = find_harmonic_patterns(detect_swings(df, SW), len(df) - 1, HC)
    g = [p for p in pats if p.name == "Gartley"]
    assert len(g) == 1 and g[0].status == "potential" and 0 < g[0].completion < 1
    assert "xd" not in g[0].ratios  # D-ratios not claimed before D exists

    df = _series([x, a, b, c, d])
    g = [p for p in find_harmonic_patterns(detect_swings(df, SW), len(df) - 1, HC)
         if p.name == "Gartley"]
    assert len(g) == 1 and g[0].status == "active" and g[0].completion == 1.0

    df = _series([x, a, b, c, 95.0])  # through X
    names = {p.name for p in find_harmonic_patterns(detect_swings(df, SW), len(df) - 1, HC)}
    assert "Gartley" not in names

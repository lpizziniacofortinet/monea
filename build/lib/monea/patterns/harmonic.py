"""Harmonic XABCD pattern engine.

Ratios follow Scott M. Carney's published specifications (*Harmonic Trading*,
Vols. 1-2). All ratios are leg-length magnitudes:

====================  ===========  ===========  ===========  =========
Pattern               B (AB/XA)    C (BC/AB)    CD/BC        D (AD/XA)
====================  ===========  ===========  ===========  =========
Gartley               0.618        0.382-0.886  1.272-1.618  0.786
Bat                   0.382-0.500  0.382-0.886  1.618-2.618  0.886
Butterfly             0.786        0.382-0.886  1.618-2.240  1.270
Crab                  0.382-0.618  0.382-0.886  2.618-3.618  1.618
====================  ===========  ===========  ===========  =========

The D ratio (``AD/XA``) is the defining measurement and carries the largest
weight in the quality score. Each ratio is validated independently with an
absolute tolerance (``HarmonicConfig.tolerance``). Point ratios score 1.0 when
hit exactly and fall linearly to 0 at the tolerance edge; range ratios score
1.0 anywhere inside the range.

The quality score is a heuristic measure of geometric fit, **not** a
probability of the pattern working.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from monea.config import HarmonicConfig
from monea.patterns.swing import Swing, SwingResult

Direction = Literal["bullish", "bearish"]
Status = Literal["completed", "active", "potential"]


@dataclass(frozen=True)
class RatioRule:
    low: float
    high: float

    @property
    def ideal(self) -> float:
        return (self.low + self.high) / 2

    @property
    def is_point(self) -> bool:
        return self.low == self.high

    def distance(self, value: float) -> float:
        if self.low <= value <= self.high:
            return 0.0
        return min(abs(value - self.low), abs(value - self.high))

    def score(self, value: float, tolerance: float) -> float:
        return max(0.0, 1.0 - self.distance(value) / tolerance) if tolerance > 0 else float(
            self.distance(value) == 0
        )

    def describe(self) -> str:
        return f"{self.low:.3f}" if self.is_point else f"{self.low:.3f}-{self.high:.3f}"


@dataclass(frozen=True)
class HarmonicSpec:
    name: str
    xb: RatioRule  # AB / XA
    ac: RatioRule  # BC / AB
    cd_bc: RatioRule  # CD / BC
    xd: RatioRule  # AD / XA


SPECS: dict[str, HarmonicSpec] = {
    "Gartley": HarmonicSpec(
        "Gartley", RatioRule(0.618, 0.618), RatioRule(0.382, 0.886),
        RatioRule(1.272, 1.618), RatioRule(0.786, 0.786),
    ),
    "Bat": HarmonicSpec(
        "Bat", RatioRule(0.382, 0.500), RatioRule(0.382, 0.886),
        RatioRule(1.618, 2.618), RatioRule(0.886, 0.886),
    ),
    "Butterfly": HarmonicSpec(
        "Butterfly", RatioRule(0.786, 0.786), RatioRule(0.382, 0.886),
        RatioRule(1.618, 2.240), RatioRule(1.270, 1.270),
    ),
    "Crab": HarmonicSpec(
        "Crab", RatioRule(0.382, 0.618), RatioRule(0.382, 0.886),
        RatioRule(2.618, 3.618), RatioRule(1.618, 1.618),
    ),
}

RATIO_WEIGHTS = {"xb": 1.5, "ac": 1.0, "cd_bc": 1.0, "xd": 2.0}
RATIO_LABELS = {"xb": "AB/XA", "ac": "BC/AB", "cd_bc": "CD/BC", "xd": "AD/XA"}


@dataclass
class PatternCheck:
    """Result of testing one set of points against one spec."""

    spec: str
    valid: bool
    direction: Direction | None
    ratios: dict[str, float] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    @property
    def quality(self) -> float:
        if not self.scores:
            return 0.0
        total = sum(RATIO_WEIGHTS[k] for k in self.scores)
        return 100.0 * sum(RATIO_WEIGHTS[k] * v for k, v in self.scores.items()) / total


def _legs(prices: np.ndarray) -> tuple[np.ndarray, list[str]]:
    legs = np.diff(prices)
    failures = []
    s = np.sign(legs[0])
    if s == 0:
        return legs, ["XA leg has zero length"]
    expected = [s, -s, s, -s][: len(legs)]
    for name, leg, exp in zip(["XA", "AB", "BC", "CD"], legs, expected, strict=False):
        if np.sign(leg) != exp:
            failures.append(f"{name} leg direction inconsistent (alternation required)")
    return legs, failures


def check_xabcd(
    prices: np.ndarray | list[float],
    spec: HarmonicSpec,
    tolerance: float,
    include_d: bool = True,
) -> PatternCheck:
    """Validate 5 points (or 4 when ``include_d`` is False) against ``spec``."""
    p = np.asarray(prices, dtype=float).ravel()
    need = 5 if include_d else 4
    if len(p) != need or not np.isfinite(p).all():
        return PatternCheck(spec.name, False, None, failures=[f"need {need} finite points"])
    legs, failures = _legs(p)
    direction: Direction | None = None
    if legs[0] != 0:
        direction = "bullish" if legs[0] > 0 else "bearish"
    if failures:
        return PatternCheck(spec.name, False, direction, failures=failures)

    xa, ab, bc = abs(legs[0]), abs(legs[1]), abs(legs[2])
    ratios = {"xb": ab / xa, "ac": bc / ab}
    if include_d:
        cd = abs(legs[3])
        ratios["cd_bc"] = cd / bc
        ratios["xd"] = abs(p[4] - p[1]) / xa
    rules = {"xb": spec.xb, "ac": spec.ac, "cd_bc": spec.cd_bc, "xd": spec.xd}
    scores = {}
    for key, value in ratios.items():
        rule = rules[key]
        scores[key] = rule.score(value, tolerance)
        if rule.distance(value) > tolerance:
            failures.append(
                f"{RATIO_LABELS[key]}={value:.3f} outside {rule.describe()} (±{tolerance})"
            )
    return PatternCheck(spec.name, not failures, direction, ratios, scores, failures)


@dataclass(frozen=True)
class PRZ:
    """Potential Reversal Zone derived from X, A, B, C."""

    low: float
    high: float
    xd_level: float  # level at the ideal AD/XA ratio
    bc_projection: tuple[float, float]  # CD/BC range projected from C
    ab_cd_level: float  # AB = CD
    confluence: list[str]  # which secondary levels fall inside the zone

    def contains(self, price: float) -> bool:
        return self.low <= price <= self.high


def compute_prz(x: float, a: float, b: float, c: float, spec: HarmonicSpec, tol: float) -> PRZ:
    s = 1.0 if a > x else -1.0  # +1 bullish (D expected below A)
    xa, ab, bc = abs(a - x), abs(b - a), abs(c - b)
    near = a - s * (spec.xd.low - tol) * xa
    far = a - s * (spec.xd.high + tol) * xa
    lo, hi = min(near, far), max(near, far)
    bc_proj = (c - s * spec.cd_bc.low * bc, c - s * spec.cd_bc.high * bc)
    abcd = c - s * ab
    confluence = []
    if min(bc_proj) <= hi and max(bc_proj) >= lo:
        confluence.append(f"CD/BC {spec.cd_bc.describe()} projection")
    if lo <= abcd <= hi:
        confluence.append("AB=CD")
    return PRZ(lo, hi, a - s * spec.xd.ideal * xa, bc_proj, abcd, confluence)


@dataclass
class HarmonicPattern:
    name: str
    direction: Direction
    status: Status  # completed: D confirmed; active: price inside PRZ; potential: CD leg en route
    points: dict[str, Swing]
    ratios: dict[str, float]
    ratio_scores: dict[str, float]
    quality: float
    prz: PRZ
    known_at: int  # first bar at which this reading was available
    completion: float  # CD progress toward the PRZ near edge (1.0 = reached)
    invalidation: float  # price beyond which the pattern is void

    @property
    def label(self) -> str:
        return f"{self.direction.title()} {self.name}"

    def ratio_report(self) -> dict[str, str]:
        spec = SPECS[self.name]
        rules = {"xb": spec.xb, "ac": spec.ac, "cd_bc": spec.cd_bc, "xd": spec.xd}
        return {
            RATIO_LABELS[k]: f"{v:.3f} (spec {rules[k].describe()})" for k, v in self.ratios.items()
        }


def _invalidation(x: float, prz: PRZ, direction: Direction, spec: HarmonicSpec) -> float:
    if spec.xd.high < 1.0:
        return x  # retracement patterns fail beyond X
    return prz.low if direction == "bullish" else prz.high


def scan_completed(
    swings: list[Swing], cfg: HarmonicConfig, specs: dict[str, HarmonicSpec] = SPECS
) -> list[HarmonicPattern]:
    """All patterns whose five points are confirmed swings."""
    out = []
    for i in range(len(swings) - 4):
        pts = swings[i : i + 5]
        prices = [s.price for s in pts]
        for spec in specs.values():
            chk = check_xabcd(prices, spec, cfg.tolerance)
            if not chk.valid or chk.quality < cfg.min_quality:
                continue
            prz = compute_prz(*prices[:4], spec, cfg.tolerance)
            out.append(
                HarmonicPattern(
                    spec.name, chk.direction, "completed", dict(zip("XABCD", pts, strict=True)),
                    chk.ratios, chk.scores, chk.quality, prz, pts[4].confirmed_at, 1.0,
                    _invalidation(prices[0], prz, chk.direction, spec),
                )
            )
    return out


def scan_forming(
    result: SwingResult,
    last_bar: int,
    cfg: HarmonicConfig,
    specs: dict[str, HarmonicSpec] = SPECS,
) -> list[HarmonicPattern]:
    """Patterns whose X, A, B, C are confirmed and whose CD leg is in progress."""
    if len(result.swings) < 4 or result.pending is None:
        return []
    xabc = result.swings[-4:]
    d = result.pending
    prices = [s.price for s in xabc]
    out = []
    for spec in specs.values():
        chk = check_xabcd(prices, spec, cfg.tolerance, include_d=False)
        if not chk.valid:
            continue
        prz = compute_prz(*prices, spec, cfg.tolerance)
        bullish = chk.direction == "bullish"
        near_edge = prz.high if bullish else prz.low
        c = prices[3]
        travelled = (c - d.price) if bullish else (d.price - c)
        needed = (c - near_edge) if bullish else (near_edge - c)
        completion = float(np.clip(travelled / needed, 0, None)) if needed > 0 else 0.0

        if prz.contains(d.price):
            full = check_xabcd([*prices, d.price], spec, cfg.tolerance)
            if not full.valid or full.quality < cfg.min_quality:
                continue
            status, ratios, scores, quality = "active", full.ratios, full.scores, full.quality
        elif completion < 1.0:
            if chk.quality < cfg.min_quality:
                continue
            status, ratios, scores, quality = "potential", chk.ratios, chk.scores, chk.quality
        else:
            continue  # D overshot the PRZ: pattern invalid
        out.append(
            HarmonicPattern(
                spec.name, chk.direction, status, dict(zip("XABCD", [*xabc, d], strict=True)),
                ratios, scores, quality, prz, last_bar, min(completion, 1.0),
                _invalidation(prices[0], prz, chk.direction, spec),
            )
        )
    return out


def find_harmonic_patterns(
    result: SwingResult, last_bar: int, cfg: HarmonicConfig | None = None
) -> list[HarmonicPattern]:
    """Completed and forming patterns, best quality first."""
    cfg = cfg or HarmonicConfig()
    pats = scan_completed(result.swings, cfg) + scan_forming(result, last_bar, cfg)
    return sorted(pats, key=lambda p: (-p.known_at, -p.quality))


def classify_points(
    prices: np.ndarray | list[float], tolerance: float = 0.04
) -> list[PatternCheck]:
    """Check five points against every spec; valid matches sorted by quality."""
    checks = [check_xabcd(prices, spec, tolerance) for spec in SPECS.values()]
    return sorted((c for c in checks if c.valid), key=lambda c: -c.quality)

"""Evidence collection and weighted confluence scoring.

Each piece of evidence has a direction (+1 bullish, -1 bearish, 0 neutral) and
a strength in [0, 1]. Evidence is averaged *within* a category first so that
several correlated readings (e.g. MACD and RSI) cannot outvote an independent
category. Categories are then combined with configurable weights.

``score`` lies in [-100, 100]. It is a heuristic agreement measure, **not** a
probability; it has not been calibrated against outcomes.

Categories marked opportunistic (harmonic, mean_reversion) only enter the
denominator when they produce evidence: the absence of a pattern is not
evidence against a direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from monea.analysis.risk import RiskPlan
from monea.config import ScoringConfig

OPPORTUNISTIC = {"harmonic", "mean_reversion"}


@dataclass(frozen=True)
class Evidence:
    category: str
    name: str
    direction: int  # +1, -1, 0
    strength: float  # 0..1
    detail: str


@dataclass
class Signal:
    direction: Literal["bullish", "bearish", "neutral"]
    score: float
    coverage: float
    actionable: bool
    verdict: str
    supporting: list[Evidence]
    conflicting: list[Evidence]
    neutral: list[Evidence]
    category_scores: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    bullish_score: float = 0.0  # weighted bullish evidence (0..100)
    bearish_score: float = 0.0  # weighted bearish evidence (0..100); score = bullish - bearish
    # Evidence from categories with weight 0: shown, never scored or counted (e.g. not yet calibrated).
    informational: list[Evidence] = field(default_factory=list)


def score_evidence(
    evidence: list[Evidence],
    cfg: ScoringConfig,
    high_volatility: bool,
    risk_plan_for: dict[str, RiskPlan | None],
    min_reward_risk: float,
) -> Signal:
    weights = cfg.weights
    for ev in evidence:
        if ev.category not in weights:
            raise ValueError(f"No weight configured for category {ev.category!r}")
    informational = [e for e in evidence if weights[e.category] <= 0]
    evidence = [e for e in evidence if weights[e.category] > 0]
    by_cat: dict[str, list[Evidence]] = {}
    for ev in evidence:
        by_cat.setdefault(ev.category, []).append(ev)

    cat_scores = {
        c: float(np.mean([e.direction * e.strength for e in evs])) for c, evs in by_cat.items()
    }
    used_w = sum(weights[c] for c in cat_scores)
    score = 100 * sum(weights[c] * s for c, s in cat_scores.items()) / used_w if used_w else 0.0

    def side(sign_: int) -> float:
        if not used_w:
            return 0.0
        total = 0.0
        for c, evs in by_cat.items():
            total += weights[c] * float(np.mean([max(sign_ * e.direction * e.strength, 0) for e in evs]))
        return 100 * total / used_w

    bull, bear = side(1), side(-1)

    core = {c: w for c, w in weights.items() if c not in OPPORTUNISTIC and w > 0}
    core_total = sum(core.values())
    coverage = sum(w for c, w in core.items() if c in by_cat) / core_total if core_total else 0.0

    sign = int(np.sign(round(score, 6)))
    direction = {1: "bullish", -1: "bearish", 0: "neutral"}[sign]
    active = [e for e in evidence if e.direction != 0 and e.strength > 0]
    supporting = [e for e in active if sign and e.direction == sign]
    conflicting = [e for e in active if sign and e.direction == -sign]
    neutral = [e for e in evidence if e not in supporting and e not in conflicting]

    threshold = cfg.actionable_score + (cfg.high_vol_penalty if high_volatility else 0.0)
    reasons = [f"Weighted confluence score {score:+.1f} (threshold ±{threshold:.0f})"]
    blockers = []
    if abs(score) < threshold:
        blockers.append(f"score magnitude below {threshold:.0f}")
    if coverage < cfg.min_coverage:
        blockers.append(f"evidence coverage {coverage:.0%} below {cfg.min_coverage:.0%}")
    if len(supporting) < cfg.min_supporting:
        blockers.append(f"only {len(supporting)} supporting signals (need {cfg.min_supporting})")
    plan = risk_plan_for.get(direction) if sign else None
    if sign and plan is None:
        blockers.append("no valid structural stop/target")
    elif plan is not None and plan.reward_risk < min_reward_risk:
        blockers.append(f"reward/risk {plan.reward_risk:.2f} below {min_reward_risk:g}")
    if high_volatility:
        reasons.append("High-volatility regime: threshold raised")

    actionable = not blockers and sign != 0
    if actionable:
        verdict = f"{direction.upper()} candidate - evidence sufficient for further review"
    elif sign == 0:
        verdict = "NO SIGNAL - evidence is balanced"
    else:
        verdict = f"NO ACTIONABLE SIGNAL - {direction} lean, insufficient evidence"
        reasons.append("Not actionable: " + "; ".join(blockers))
    return Signal(
        direction, score, coverage, actionable, verdict, supporting, conflicting, neutral,
        cat_scores, reasons, bull, bear, informational,
    )

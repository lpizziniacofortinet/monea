"""Human-readable and JSON reports for an :class:`~monea.engine.Analysis`."""

from __future__ import annotations

import math
from typing import Any

from monea.analysis.risk import _touches  # noqa: E402
from monea.engine import Analysis

DISCLAIMER = (
    "Monea is a decision-support tool. Scores are heuristic agreement measures, "
    "not calibrated probabilities, and nothing here is investment advice."
)


def _clean(v: Any) -> Any:
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 6)
    return v


def to_dict(a: Analysis) -> dict[str, Any]:
    s = a.signal
    return {
        "ticker": a.ticker,
        "interval": a.interval,
        "as_of": a.as_of.isoformat(),
        "close": _clean(a.close),
        "signal": {
            "direction": s.direction,
            "score": _clean(s.score),
            "coverage": _clean(s.coverage),
            "actionable": s.actionable,
            "verdict": s.verdict,
            "category_scores": {k: _clean(v) for k, v in s.category_scores.items()},
            "supporting": [vars(e) for e in s.supporting],
            "conflicting": [vars(e) for e in s.conflicting],
            "neutral": [vars(e) for e in s.neutral],
            "reasons": s.reasons,
        },
        "regime": {
            "trend": a.regime.trend,
            "volatility": a.regime.volatility,
            "adx": _clean(a.regime.adx),
            "atr_pct": _clean(a.regime.atr_pct),
            "atr_percentile": _clean(a.regime.atr_percentile),
            "reasons": a.regime.reasons,
        },
        "structure": {
            "trend": a.structure.trend,
            "reasons": a.structure.reasons,
            "recent_swings": [
                {"date": ls.swing.timestamp.isoformat(), "price": ls.swing.price,
                 "kind": ls.swing.kind, "label": ls.label}
                for ls in a.structure.swings[-6:]
            ],
            "events": [
                {"date": e.timestamp.isoformat(), "kind": e.kind, "direction": e.direction,
                 "level": e.level}
                for e in a.structure.events[-5:]
            ],
        },
        "levels": {
            "support": _clean(a.support.price) if a.support else None,
            "resistance": _clean(a.resistance.price) if a.resistance else None,
            "all": [{"price": lv.price, "touches": lv.touches, "kind": lv.kind} for lv in a.levels],
        },
        "patterns": [
            {
                "label": p.label,
                "status": p.status,
                "quality": _clean(p.quality),
                "completion": _clean(p.completion),
                "ratios": p.ratio_report(),
                "points": {k: {"date": v.timestamp.isoformat(), "price": v.price}
                           for k, v in p.points.items()},
                "prz": [p.prz.low, p.prz.high],
                "prz_confluence": p.prz.confluence,
                "invalidation": p.invalidation,
            }
            for p in a.patterns
        ],
        "risk": None if a.risk is None else {
            "entry": a.risk.entry, "stop": a.risk.stop, "target": a.risk.target,
            "reward_risk": _clean(a.risk.reward_risk), "stop_basis": a.risk.stop_basis,
            "target_basis": a.risk.target_basis,
        },
        "indicators": {k: _clean(v) for k, v in a.indicators.items()},
        "warnings": a.warnings,
        "data_issues": a.data_report.issues if a.data_report else [],
        "disclaimer": DISCLAIMER,
    }


def to_text(a: Analysis) -> str:
    s = a.signal
    ind = a.indicators
    lines = [
        f"# {a.ticker or 'Analysis'} — {a.interval} — as of {a.as_of:%Y-%m-%d %H:%M}",
        f"Close {a.close:.2f} | ATR {a.atr:.2f} ({a.atr / a.close:.2%})",
        "",
        f"## Verdict: {s.verdict}",
        f"Score {s.score:+.1f} / 100 (heuristic, not a probability) | coverage {s.coverage:.0%}",
    ]
    lines += [f"- {r}" for r in s.reasons]
    lines += ["", f"## Regime: {a.regime.label}"] + [f"- {r}" for r in a.regime.reasons]
    lines += ["", f"## Structure: {a.structure.trend}"] + [f"- {r}" for r in a.structure.reasons]
    lines += ["", "## Evidence"]
    for title, group in (("Supporting", s.supporting), ("Conflicting", s.conflicting),
                         ("Neutral", s.neutral)):
        if group:
            lines.append(f"{title}:")
            lines += [f"- [{e.category}] {e.name}: {e.detail}" for e in group]
    lines += ["", "## Levels"]
    lines.append(f"- Nearest support: {a.support.price:.2f} ({_touches(a.support.touches)})"
                 if a.support else "- Nearest support: none identified")
    lines.append(f"- Nearest resistance: {a.resistance.price:.2f} ({_touches(a.resistance.touches)})"
                 if a.resistance else "- Nearest resistance: none identified")
    lines += ["", "## Harmonic patterns"]
    if not a.patterns:
        lines.append("- None active, forming or recently completed")
    for p in a.patterns:
        lines.append(f"- {p.label} [{p.status}] quality {p.quality:.0f}, "
                     f"PRZ {p.prz.low:.2f}-{p.prz.high:.2f}, invalidation {p.invalidation:.2f}"
                     + (f", CD completion {p.completion:.0%}" if p.status == "potential" else ""))
        lines += [f"    {k}: {v}" for k, v in p.ratio_report().items()]
        if p.prz.confluence:
            lines.append(f"    PRZ confluence: {', '.join(p.prz.confluence)}")
    lines += ["", "## Risk reference"]
    if a.risk:
        r = a.risk
        lines.append(f"- Entry {r.entry:.2f}, stop {r.stop:.2f} ({r.stop_basis}), "
                     f"target {r.target:.2f} ({r.target_basis}), reward/risk {r.reward_risk:.2f}")
    else:
        lines.append("- No structural risk plan for the current lean")
    lines += ["", "## Indicators",
              f"RSI {ind['rsi']:.1f} | MACD hist {ind['macd_hist']:+.3f} | ADX {ind['adx']:.1f} | "
              f"EMA20/50/200 {ind['ema20']:.2f}/{ind['ema50']:.2f}/{ind['ema200']:.2f} | "
              f"RVOL {ind['rvol']:.2f}"]
    if a.warnings or (a.data_report and a.data_report.issues):
        lines += ["", "## Warnings"]
        lines += [f"- {w}" for w in a.warnings]
        if a.data_report:
            lines += [f"- data: {i}" for i in a.data_report.issues]
    lines += ["", f"_{DISCLAIMER}_"]
    return "\n".join(lines)

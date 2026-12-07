"""Structure-based risk/reward estimates.

Stops are placed beyond the nearest structural level (support for longs,
resistance for shorts) plus an ATR buffer; targets are the next opposing level,
falling back to an ATR multiple when no level exists. These are illustrative
reference levels for analysis, not orders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from monea.config import RiskConfig
from monea.market.support_resistance import Level


def _touches(n: int) -> str:
    return f"{n} touch" if n == 1 else f"{n} touches"


@dataclass(frozen=True)
class RiskPlan:
    direction: Literal["bullish", "bearish"]
    entry: float
    stop: float
    target: float
    reward_risk: float
    stop_basis: str
    target_basis: str

    @property
    def risk_pct(self) -> float:
        return abs(self.entry - self.stop) / self.entry


def build_risk_plan(
    direction: Literal["bullish", "bearish"],
    entry: float,
    atr: float,
    levels: list[Level],
    cfg: RiskConfig,
    structural_stop: float | None = None,
) -> RiskPlan | None:
    """``structural_stop`` (e.g. a harmonic invalidation level) overrides levels if valid."""
    if not atr or atr <= 0:
        return None
    buffer = cfg.stop_atr_buffer * atr
    min_dist = cfg.level_tolerance_atr * atr
    if direction == "bullish":
        below = [lv for lv in levels if lv.price < entry - min_dist]
        above = [lv for lv in levels if lv.price > entry + min_dist]
        if structural_stop is not None and structural_stop < entry:
            stop, stop_basis = structural_stop - buffer, "pattern invalidation level"
        elif below:
            lv = max(below, key=lambda x: x.price)
            stop, stop_basis = lv.price - buffer, f"support {lv.price:.2f} ({_touches(lv.touches)})"
        else:
            return None
        if above:
            lv = min(above, key=lambda x: x.price)
            target, target_basis = lv.price, f"resistance {lv.price:.2f} ({_touches(lv.touches)})"
        else:
            target = entry + cfg.fallback_target_atr * atr
            target_basis = f"{cfg.fallback_target_atr:g}x ATR (no resistance overhead)"
        risk, reward = entry - stop, target - entry
    else:
        above = [lv for lv in levels if lv.price > entry + min_dist]
        below = [lv for lv in levels if lv.price < entry - min_dist]
        if structural_stop is not None and structural_stop > entry:
            stop, stop_basis = structural_stop + buffer, "pattern invalidation level"
        elif above:
            lv = min(above, key=lambda x: x.price)
            stop, stop_basis = lv.price + buffer, f"resistance {lv.price:.2f} ({_touches(lv.touches)})"
        else:
            return None
        if below:
            lv = max(below, key=lambda x: x.price)
            target, target_basis = lv.price, f"support {lv.price:.2f} ({_touches(lv.touches)})"
        else:
            target = entry - cfg.fallback_target_atr * atr
            target_basis = f"{cfg.fallback_target_atr:g}x ATR (no support below)"
        risk, reward = stop - entry, entry - target
    if risk <= 0 or reward <= 0:
        return None
    return RiskPlan(direction, entry, stop, target, reward / risk, stop_basis, target_basis)

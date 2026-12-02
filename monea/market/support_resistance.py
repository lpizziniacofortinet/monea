"""Support and resistance levels from clustered swing prices.

Confirmed swing prices within ``tolerance`` (default: a fraction of ATR) of each
other are merged into one level. A level's strength is its number of touches;
recency is kept so stale levels can be discounted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from monea.patterns.swing import Swing


@dataclass(frozen=True)
class Level:
    price: float
    touches: int
    last_bar: int
    kind: Literal["support", "resistance"]


def find_levels(swings: list[Swing], current_price: float, tolerance: float) -> list[Level]:
    if not swings or tolerance <= 0:
        return []
    ordered = sorted(swings, key=lambda s: s.price)
    clusters: list[list[Swing]] = [[ordered[0]]]
    for s in ordered[1:]:
        centre = sum(x.price for x in clusters[-1]) / len(clusters[-1])
        if abs(s.price - centre) <= tolerance:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    levels = []
    for cl in clusters:
        price = sum(s.price for s in cl) / len(cl)
        kind = "support" if price < current_price else "resistance"
        levels.append(Level(price, len(cl), max(s.index for s in cl), kind))
    return levels


def nearest_levels(levels: list[Level], price: float) -> tuple[Level | None, Level | None]:
    """Closest support below and resistance above ``price``."""
    below = [lv for lv in levels if lv.price < price]
    above = [lv for lv in levels if lv.price > price]
    sup = max(below, key=lambda lv: lv.price) if below else None
    res = min(above, key=lambda lv: lv.price) if above else None
    return sup, res

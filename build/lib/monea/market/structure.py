"""Market structure from confirmed swings: HH/HL/LH/LL, BOS and CHoCH.

Definitions used:
* Each swing high is labelled HH or LH versus the previous swing high; each
  swing low HL or LL versus the previous swing low.
* A **Break of Structure (BOS)** is a close beyond the most recent confirmed
  swing level *in the direction of the prevailing structure* (continuation).
* A **Change of Character (CHoCH)** is the first close beyond the most recent
  confirmed swing level *against* the prevailing structure (potential reversal).

Only swings confirmed at or before a bar are used to evaluate that bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from monea.patterns.swing import Swing, SwingResult

Trend = Literal["bullish", "bearish", "neutral"]


@dataclass(frozen=True)
class LabelledSwing:
    swing: Swing
    label: Literal["HH", "LH", "HL", "LL", "first"]


@dataclass(frozen=True)
class StructureEvent:
    bar: int
    timestamp: pd.Timestamp
    kind: Literal["BOS", "CHoCH"]
    direction: Literal["bullish", "bearish"]
    level: float
    broken_swing: Swing


@dataclass
class MarketStructure:
    swings: list[LabelledSwing]
    events: list[StructureEvent]
    trend: Trend
    reasons: list[str]

    @property
    def last_event(self) -> StructureEvent | None:
        return self.events[-1] if self.events else None


def label_swings(swings: list[Swing]) -> list[LabelledSwing]:
    out: list[LabelledSwing] = []
    last: dict[str, float] = {}
    for s in swings:
        prev = last.get(s.kind)
        if prev is None:
            label = "first"
        elif s.kind == "high":
            label = "HH" if s.price > prev else "LH"
        else:
            label = "HL" if s.price > prev else "LL"
        out.append(LabelledSwing(s, label))
        last[s.kind] = s.price
    return out


def _trend_from_labels(labelled: list[LabelledSwing]) -> tuple[Trend, str]:
    hi = next((ls.label for ls in reversed(labelled) if ls.swing.kind == "high"), None)
    lo = next((ls.label for ls in reversed(labelled) if ls.swing.kind == "low"), None)
    if hi == "HH" and lo == "HL":
        return "bullish", "last swing high is HH and last swing low is HL"
    if hi == "LH" and lo == "LL":
        return "bearish", "last swing high is LH and last swing low is LL"
    return "neutral", f"mixed swing sequence (last high {hi}, last low {lo})"


def detect_structure_events(df: pd.DataFrame, swing_result: SwingResult) -> list[StructureEvent]:
    """Walk the bars once and record every BOS/CHoCH, using only swings confirmed so far."""
    close = df["Close"].to_numpy(dtype=float)
    swings = swing_result.swings
    events: list[StructureEvent] = []
    state: Trend = "neutral"
    last_high: Swing | None = None
    last_low: Swing | None = None
    broken: set[int] = set()
    k = 0  # next swing to reveal
    for i in range(len(close)):
        while k < len(swings) and swings[k].confirmed_at <= i:
            if swings[k].kind == "high":
                last_high = swings[k]
            else:
                last_low = swings[k]
            k += 1
        if last_high is not None and last_high.index not in broken and close[i] > last_high.price:
            kind = "CHoCH" if state == "bearish" else "BOS"
            events.append(StructureEvent(i, df.index[i], kind, "bullish", last_high.price, last_high))
            broken.add(last_high.index)
            state = "bullish"
        elif last_low is not None and last_low.index not in broken and close[i] < last_low.price:
            kind = "CHoCH" if state == "bullish" else "BOS"
            events.append(StructureEvent(i, df.index[i], kind, "bearish", last_low.price, last_low))
            broken.add(last_low.index)
            state = "bearish"
    return events


def structure_snapshot(swings: list[Swing], events: list[StructureEvent]) -> MarketStructure:
    """Combine labelled swings and the events seen so far into a structure reading."""
    state: Trend = events[-1].direction if events else "neutral"
    labelled = label_swings(swings)
    seq_trend, why = _trend_from_labels(labelled)
    reasons = [f"Swing sequence: {why}"]
    if events:
        e = events[-1]
        reasons.append(
            f"Last structural event: {e.direction} {e.kind} at {e.level:.2f} ({e.timestamp:%Y-%m-%d})"
        )
    # Combine: agreement -> that trend; disagreement -> the most recent break wins.
    if seq_trend == state or state == "neutral":
        trend = seq_trend
    elif seq_trend == "neutral":
        trend = state
    else:
        trend = state
        reasons.append("Swing sequence and latest break disagree; latest break takes precedence")
    return MarketStructure(labelled, list(events), trend, reasons)


def analyze_structure(df: pd.DataFrame, swing_result: SwingResult) -> MarketStructure:
    """Structure as of the last bar of ``df``."""
    return structure_snapshot(swing_result.swings, detect_structure_events(df, swing_result))

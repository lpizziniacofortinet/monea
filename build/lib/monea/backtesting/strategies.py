"""Built-in strategies.

Both strategies build their state with :func:`monea.engine.build_context`,
whose per-bar view is tested to be identical to re-running the analysis on
data truncated at that bar, so they cannot see the future.

* :class:`ConfluenceStrategy` trades the engine's own confluence verdicts,
  using the structural stop and target from the risk plan.
* :class:`HarmonicStrategy` trades completed harmonic patterns at the bar
  their D point is confirmed: stop at the invalidation level, target at a
  retracement of the AD leg. Its per-pattern results are the "historical
  performance of detected patterns".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from monea.backtesting.engine import Order
from monea.config import MoneaConfig
from monea.engine import MIN_BARS, AnalysisContext, analyze_at, build_context
from monea.patterns.harmonic import HarmonicPattern, scan_completed


@dataclass(frozen=True)
class BarSignal:
    direction: str  # bullish / bearish / neutral
    score: float
    coverage: float
    supporting: int
    stop: float | None
    target: float | None
    reward_risk: float | None
    high_volatility: bool = False


class ConfluenceSignals:
    """Lazily evaluated, cached per-bar confluence readings for one frame and config.

    Share one instance between strategies that differ only in thresholds so
    the expensive analysis runs once per bar.
    """

    def __init__(self, config: MoneaConfig | None = None) -> None:
        self.config = config or MoneaConfig()
        self._df_id: int | None = None
        self._ctx: AnalysisContext | None = None
        self._cache: dict[int, BarSignal | None] = {}

    def prepare(self, df: pd.DataFrame) -> None:
        if self._df_id == id(df) and self._ctx is not None:
            return
        self._df_id = id(df)
        self._ctx = build_context(df, self.config)
        self._cache.clear()

    def at(self, i: int) -> BarSignal | None:
        if i in self._cache:
            return self._cache[i]
        assert self._ctx is not None, "call prepare() first"
        out = None
        if i + 1 >= MIN_BARS:
            a = analyze_at(self._ctx, i)
            s = a.signal
            r = a.risk
            out = BarSignal(s.direction, s.score, s.coverage, len(s.supporting),
                            r.stop if r else None, r.target if r else None, r.reward_risk if r else None,
                            a.regime.volatility == "high")
        self._cache[i] = out
        return out


class ConfluenceStrategy:
    """Enter when the confluence score and its supporting gates pass the given thresholds."""

    def __init__(
        self,
        signals: ConfluenceSignals | None = None,
        min_score: float | None = None,
        min_reward_risk: float | None = None,
    ) -> None:
        self.signals = signals or ConfluenceSignals()
        cfg = self.signals.config
        self.min_score = cfg.scoring.actionable_score if min_score is None else min_score
        self.min_rr = cfg.risk.min_reward_risk if min_reward_risk is None else min_reward_risk
        self.name = f"confluence(min_score={self.min_score:g}, min_rr={self.min_rr:g})"

    def prepare(self, df: pd.DataFrame) -> None:
        self.signals.prepare(df)

    def signal(self, i: int) -> Order | None:
        b = self.signals.at(i)
        cfg = self.signals.config.scoring
        if b is None or b.direction == "neutral" or b.stop is None:
            return None
        # Same high-volatility penalty the analysis applies to its actionable threshold.
        threshold = self.min_score + (cfg.high_vol_penalty if b.high_volatility else 0.0)
        if abs(b.score) < threshold or b.coverage < cfg.min_coverage:
            return None
        if b.supporting < cfg.min_supporting or (b.reward_risk or 0) < self.min_rr:
            return None
        side = "long" if b.direction == "bullish" else "short"
        return Order(side, b.stop, b.target, f"confluence {b.score:+.0f}", "confluence", b.score)


class HarmonicStrategy:
    """Trade each completed harmonic pattern at the close of its confirmation bar."""

    def __init__(
        self,
        config: MoneaConfig | None = None,
        min_quality: float = 60.0,
        target_retracement: float = 0.618,
        patterns: tuple[str, ...] | None = None,
    ) -> None:
        self.config = config or MoneaConfig()
        self.min_quality = min_quality
        self.target_retracement = target_retracement
        self.patterns = patterns
        self.name = f"harmonic(min_quality={min_quality:g}, target={target_retracement:g}AD)"
        self._by_bar: dict[int, list[HarmonicPattern]] = {}

    def prepare(self, df: pd.DataFrame) -> None:
        from monea.patterns import detect_swings

        swings = detect_swings(df, self.config.swing)
        self._by_bar = {}
        for p in scan_completed(swings.swings, self.config.harmonic):
            # known_at is D's confirmation bar: the pattern is visible from that close onward
            self._by_bar.setdefault(p.known_at, []).append(p)

    def signal(self, i: int) -> Order | None:
        cands = [
            p for p in self._by_bar.get(i, [])
            if p.quality >= self.min_quality and (self.patterns is None or p.name in self.patterns)
        ]
        if not cands:
            return None
        p = max(cands, key=lambda x: x.quality)
        a, d = p.points["A"].price, p.points["D"].price
        target = d + self.target_retracement * (a - d)
        side = "long" if p.direction == "bullish" else "short"
        return Order(side, p.invalidation, target, f"{p.label} q={p.quality:.0f}", p.label, p.quality)


STRATEGIES = {"confluence", "harmonic"}

DEFAULT_GRIDS: dict[str, dict[str, list[Any]]] = {
    "confluence": {"min_score": [25.0, 35.0, 45.0], "min_reward_risk": [1.5, 2.0]},
    "harmonic": {"min_quality": [50.0, 70.0], "target_retracement": [0.382, 0.618]},
}


def make_factory(kind: str, config: MoneaConfig):
    """Return ``params -> Strategy`` sharing expensive per-bar state across parameter sets."""
    if kind == "confluence":
        shared = ConfluenceSignals(config)
        return lambda params: ConfluenceStrategy(shared, **params)
    if kind == "harmonic":
        return lambda params: HarmonicStrategy(config, **params)
    raise ValueError(f"Unknown strategy {kind!r}; choose from {sorted(STRATEGIES)}")

"""Monea: an explainable quantitative market analysis engine.

Monea is a decision-support tool. It describes market state and the evidence
behind it; it does not place trades and its scores are heuristics, not
calibrated probabilities.
"""

from typing import Any

__all__ = ["Analysis", "MoneaConfig", "analyze", "load_config"]
__version__ = "0.5.0"


def __getattr__(name: str) -> Any:  # lazy: keep subpackages importable on their own
    if name in ("Analysis", "analyze"):
        from monea import engine

        return getattr(engine, name)
    if name in ("MoneaConfig", "load_config"):
        from monea import config

        return getattr(config, name)
    raise AttributeError(name)

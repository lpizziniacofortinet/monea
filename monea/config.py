"""Configuration objects.

Every tunable threshold lives here so that analysis code contains no magic
numbers. Configs can be loaded from a TOML file whose tables mirror the
dataclass names (``[swing]``, ``[harmonic]``, ``[regime]``, ``[scoring]``,
``[risk]``, ``[data]``, ``[backtest]``).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class DataConfig:
    period: str = "2y"
    interval: Literal["1h", "4h", "1d", "1wk"] = "1d"
    cache: bool = True  # keep downloads in <monea home>/cache (see monea.data.cache)


@dataclass(frozen=True)
class SwingConfig:
    """Swing (ZigZag) detection.

    A swing is confirmed once price reverses from the running extreme by at
    least the threshold. The threshold is either ``atr_multiplier * ATR`` or
    ``percent * price``; there is no fixed bar-count window.
    """

    method: Literal["atr", "percent"] = "atr"
    atr_period: int = 14
    atr_multiplier: float = 2.5
    percent: float = 0.05


@dataclass(frozen=True)
class HarmonicConfig:
    # Absolute tolerance in ratio units applied around every spec ratio.
    tolerance: float = 0.04
    # Minimum quality (0-100) for a pattern to be reported.
    min_quality: float = 40.0
    # Only completed patterns whose D was confirmed within this many bars are
    # considered "recent" by the confluence engine.
    recent_bars: int = 10


@dataclass(frozen=True)
class RegimeConfig:
    adx_period: int = 14
    adx_trending: float = 25.0
    adx_ranging: float = 20.0
    trend_ema: int = 50
    slope_bars: int = 10
    vol_lookback: int = 252
    vol_high_percentile: float = 80.0
    vol_low_percentile: float = 20.0


@dataclass(frozen=True)
class ScoringConfig:
    # Relative weights per evidence category; they need not sum to 1.
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "trend": 0.25,
            "structure": 0.20,
            "momentum": 0.20,
            "harmonic": 0.15,
            "volume": 0.10,
            "mean_reversion": 0.10,
            # Weight 0: shown, but not scored until calibration (Phase 8.3) measures it.
            "relative": 0.0,
        }
    )
    # |score| (0-100) needed before a directional bias is considered actionable.
    actionable_score: float = 35.0
    # Extra |score| required in a high-volatility regime.
    high_vol_penalty: float = 10.0
    # Fraction of total weight that must have produced evidence.
    min_coverage: float = 0.6
    # Minimum number of independent supporting evidence items.
    min_supporting: int = 3


@dataclass(frozen=True)
class RiskConfig:
    atr_period: int = 14
    stop_atr_buffer: float = 0.5
    fallback_target_atr: float = 3.0
    min_reward_risk: float = 1.5
    level_tolerance_atr: float = 0.5
    level_lookback_bars: int = 250  # only swings this recent form support/resistance


SPDR_SECTORS = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
EXCHANGE_MARKETS = {
    ".DE": "^GDAXI", ".MI": "FTSEMIB.MI", ".PA": "^FCHI", ".L": "^FTSE", ".MC": "^IBEX",
    ".AS": "^AEX", ".SW": "^SSMI", ".TO": "^GSPTSE", ".HK": "^HSI", ".T": "^N225",
}


@dataclass(frozen=True)
class RelativeConfig:
    """Relative strength: how much of a stock's move its market and sector explain (Phase 8.1)."""

    enabled: bool = True
    market: str = "SPY"
    # Candidate sector ETFs for US tickers; the best fit is picked from the data.
    sectors: tuple[str, ...] = SPDR_SECTORS
    sector_map: dict[str, str] = field(default_factory=dict)  # e.g. {"PANW": "XLK"}
    exchange_markets: dict[str, str] = field(default_factory=lambda: dict(EXCHANGE_MARKETS))
    window: int = 252  # bars in the rolling regression
    min_obs: int = 120  # fewer usable bars -> not computed
    reselect_every: int = 63  # bars between automatic sector re-selection
    z_threshold: float = 1.0  # |z| of the 20-bar residual needed to count as evidence


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    commission_bps: float = 5.0  # per side, on traded notional
    slippage_bps: float = 5.0  # adverse, applied to every fill
    sizing: Literal["risk", "fixed_fraction"] = "risk"
    risk_per_trade: float = 0.01  # fraction of equity lost if the stop is hit
    fraction: float = 1.0  # fixed_fraction: notional as a fraction of equity
    max_leverage: float = 1.0  # cap on notional / equity
    allow_short: bool = True
    max_holding_bars: int = 40  # 0 disables the time exit
    exit_on_opposite: bool = True
    min_trades: int = 5  # fewer trades than this -> objective is undefined
    objective: str = "sharpe"
    # Walk-forward: sit a fold out if even the best parameters scored below this in-sample
    # (None disables). "Don't deploy what didn't work on the data it was tuned on."
    min_train_objective: float | None = 0.0
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    wf_train_bars: int = 500
    wf_test_bars: int = 125
    mc_runs: int = 1000
    seed: int = 7
    risk_free_rate: float = 0.0  # annual


@dataclass(frozen=True)
class MoneaConfig:
    data: DataConfig = field(default_factory=DataConfig)
    swing: SwingConfig = field(default_factory=SwingConfig)
    harmonic: HarmonicConfig = field(default_factory=HarmonicConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    relative: RelativeConfig = field(default_factory=RelativeConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def _merge(obj: Any, overrides: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(obj)}
    changes: dict[str, Any] = {}
    for key, value in overrides.items():
        if key not in known:
            raise ValueError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            changes[key] = _merge(current, value)
        elif isinstance(current, dict) and isinstance(value, dict):
            changes[key] = {**current, **value}
        else:
            changes[key] = value
    return replace(obj, **changes)


def load_config(path: str | Path | None = None, **overrides: Any) -> MoneaConfig:
    """Load defaults, optionally overlaid with a TOML file and keyword overrides."""
    cfg = MoneaConfig()
    if path is not None:
        with open(path, "rb") as fh:
            cfg = _merge(cfg, tomllib.load(fh))
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg

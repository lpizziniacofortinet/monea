"""Configuration objects.

Every tunable threshold lives here so that analysis code contains no magic
numbers. Configs can be loaded from a TOML file whose tables mirror the
dataclass names (``[swing]``, ``[harmonic]``, ``[regime]``, ``[scoring]``,
``[risk]``, ``[data]``, ``[relative]``, ``[backtest]``, ``[calibration]``).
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
    # An automatically chosen sector ETF must correlate at least this much with the stock once the market
    # is removed; otherwise the stock is compared with the market alone. Configured sectors are always used.
    sector_min_corr: float = 0.3
    z_threshold: float = 1.0  # |z| of the 20-bar residual needed to count as evidence


@dataclass(frozen=True)
class JournalConfig:
    """Forward-test journal (``monea journal``): log actionable signals, score them later."""

    enabled: bool = True  # each scan appends its actionable signals
    horizon: int = 20  # bars after the signal at which the outcome is measured


@dataclass(frozen=True)
class FundamentalsConfig:
    """Company snapshot in scans (#28): current figures for display, never part of the score."""

    enabled: bool = True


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


# 55 US large caps (about five per sector, all listed before 2015) plus three index ETFs.
# Picked by hand in 2026, not by a rule applied as of 2016: they are survivors chosen with hindsight,
# which flatters long-only and buy-the-dip results (stated in every output).
CALIBRATION_UNIVERSE = (
    "AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "ADBE", "INTC", "TXN",  # technology
    "GOOGL", "META", "DIS", "VZ", "CMCSA", "NFLX",  # communication
    "AMZN", "HD", "MCD", "NKE", "SBUX", "LOW",  # consumer discretionary
    "PG", "KO", "PEP", "WMT", "COST",  # consumer staples
    "XOM", "CVX", "COP", "SLB",  # energy
    "JPM", "BAC", "WFC", "GS", "BRK-B", "V",  # financials
    "JNJ", "UNH", "PFE", "MRK", "ABT", "LLY",  # health care
    "CAT", "HON", "UPS", "GE", "BA", "LMT",  # industrials
    "APD", "SHW", "NEM",  # materials
    "NEE", "DUK", "SO",  # utilities
    "PLD", "AMT",  # real estate
    "QQQ", "IWM", "DIA",  # index ETFs
)


# The 30 Dow Jones Industrial Average members on 2015-12-31 (after Apple replaced AT&T on 2015-03-19,
# before DowDuPont replaced DuPont on 2017-09-01), fixed by a rule known at the start of the test
# rather than chosen with hindsight. Source: Wikipedia, "Historical components of the Dow Jones
# Industrial Average". United Technologies is RTX on Yahoo (renamed Raytheon Technologies in 2020).
# E.I. du Pont merged into DowDuPont in 2017; Yahoo's DD history may not reach back to 2015, in which
# case it drops out and the report lists it.
DOW30_2015 = (
    "MMM", "AXP", "AAPL", "BA", "CAT", "CVX", "CSCO", "KO", "DD", "XOM", "GE", "GS", "HD", "IBM", "INTC",
    "JNJ", "JPM", "MCD", "MRK", "MSFT", "NKE", "PFE", "PG", "TRV", "UNH", "RTX", "VZ", "V", "WMT", "DIS",
)

# Named universes for ``[calibration] universe = "<name>"`` or ``monea calibrate --universe <name>``.
UNIVERSE_PRESETS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "handpicked-2026": (
        CALIBRATION_UNIVERSE,
        "55 US large caps hand-picked in 2026 plus QQQ, IWM and DIA",
        "The universe was picked by hand in 2026 from companies that still exist and are still large, not by "
        "a rule applied as of the start date. It leaves out the ones that were delisted, acquired or shrank, "
        "which flatters long-only and buy-the-dip results.",
    ),
    "dow30-2015": (
        DOW30_2015,
        "the 30 Dow Jones Industrial Average members on 2015-12-31, fixed",
        "The universe is the Dow Jones Industrial Average as it stood on 2015-12-31, fixed by a rule known at "
        "the start, so the choice uses no hindsight: it keeps the members that later lagged or left the index "
        "(such as GE, IBM, Intel and Boeing). Members whose price history Yahoo no longer carries "
        "drop out and are listed, so some survivorship bias remains.",
    ),
}


def resolve_universe(value: str | tuple[str, ...] | list[str]) -> tuple[str, tuple[str, ...], str, str | None]:
    """``(name, tickers, description, bias note)`` for a preset name or an explicit ticker list."""
    if isinstance(value, str):
        if value not in UNIVERSE_PRESETS:
            raise ValueError(f"unknown universe '{value}'; presets: {', '.join(UNIVERSE_PRESETS)}")
        tickers, desc, note = UNIVERSE_PRESETS[value]
        return value, tickers, desc, note
    tickers = tuple(value)
    if tickers == CALIBRATION_UNIVERSE:
        return "handpicked-2026", *UNIVERSE_PRESETS["handpicked-2026"]
    return "custom", tickers, f"{len(tickers)} tickers chosen by the user", None


@dataclass(frozen=True)
class CalibrationConfig:
    """Phase 8.3: what happened after Monea showed a given score, measured without look-ahead."""

    universe: tuple[str, ...] | str = CALIBRATION_UNIVERSE  # tickers, or a preset name (UNIVERSE_PRESETS)
    start: str = "2016-01-01"  # first bar evaluated (earlier bars only warm the indicators up)
    development_end: str = "2021-12-31"  # weights are fitted on development only
    selection_end: str = "2023-12-31"  # selection decides whether fitted weights are adopted
    holdout_end: str = "2025-12-31"  # holdout is measured once, after every decision
    walk_forward_from: int = 2018  # first development year scored out-of-sample by walk-forward
    horizons: tuple[int, ...] = (5, 10, 20)  # forward returns recorded, in bars
    horizon: int = 20  # the horizon every statistic and decision uses
    embargo_bars: int = 20  # a row's label must end this many bars before the next period starts
    band_edges: tuple[float, ...] = (-100.0, -60.0, -35.0, -15.0, 15.0, 35.0, 60.0, 100.0)
    block_bars: int = 20  # block bootstrap: consecutive dates resampled together
    bootstrap_runs: int = 1000
    min_n: int = 30  # fewer cases -> "insufficient sample"
    fdr: float = 0.05  # Benjamini-Hochberg false discovery rate
    fit_candidates: int = 300  # random weight vectors tried before local refinement
    seed: int = 7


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
    journal: JournalConfig = field(default_factory=JournalConfig)
    fundamentals: FundamentalsConfig = field(default_factory=FundamentalsConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)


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

"""Backtesting and statistical validation."""

from monea.backtesting.engine import BacktestResult, Order, Strategy, Trade, run_backtest
from monea.backtesting.metrics import compute_metrics, max_drawdown, periods_per_year, stats_by, trade_stats
from monea.backtesting.strategies import (
    DEFAULT_GRIDS,
    ConfluenceSignals,
    ConfluenceStrategy,
    HarmonicStrategy,
    make_factory,
)
from monea.backtesting.validation import (
    MonteCarloReport,
    SplitReport,
    WalkForwardReport,
    chronological_split,
    expand_grid,
    lookahead_check,
    monte_carlo,
    optimize,
    train_validate_test,
    walk_forward,
)

__all__ = [
    "DEFAULT_GRIDS",
    "BacktestResult",
    "ConfluenceSignals",
    "ConfluenceStrategy",
    "HarmonicStrategy",
    "MonteCarloReport",
    "Order",
    "SplitReport",
    "Strategy",
    "Trade",
    "WalkForwardReport",
    "chronological_split",
    "compute_metrics",
    "expand_grid",
    "lookahead_check",
    "make_factory",
    "max_drawdown",
    "monte_carlo",
    "optimize",
    "periods_per_year",
    "run_backtest",
    "stats_by",
    "trade_stats",
    "train_validate_test",
    "walk_forward",
]

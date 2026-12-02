"""Exception hierarchy. Catch :class:`MoneaError` to handle any expected failure."""

from __future__ import annotations


class MoneaError(Exception):
    """Base class for all errors Monea raises deliberately."""


class DataProviderError(MoneaError, RuntimeError):
    """A provider could not deliver data (network, API, unknown symbol)."""


class DataValidationError(MoneaError, ValueError):
    """Data could not be turned into a usable OHLCV frame."""


class InsufficientDataError(MoneaError, ValueError):
    """Not enough bars for the requested analysis."""


class BacktestError(MoneaError, ValueError):
    """Invalid backtest configuration or impossible request."""

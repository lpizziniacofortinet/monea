"""Phase 8.3 calibration: what happened after Monea showed a given kind of signal.

The pipeline has three steps, each in its own module:

* :mod:`~monea.calibration.dataset` replays the analysis bar by bar
  (``analyze_at``, the same causal view the backtester uses) and attaches
  outcomes that lie strictly after each bar.
* :mod:`~monea.calibration.pipeline` splits the rows into development,
  selection and holdout periods with an embargo between them, fits weights on
  development only, decides on selection only and measures the holdout once.
* :mod:`~monea.calibration.store` saves the result with a hash of the settings
  it describes, and turns it into the one-line historical record shown next to
  a score, only when those settings still match.

Everything here describes the past. None of it is a probability for the next move.
"""

from monea.calibration.dataset import build_rows, ticker_rows
from monea.calibration.pipeline import DateAudit, run_calibration
from monea.calibration.store import (
    calibration_path,
    config_hash,
    historical_line,
    load_calibration,
    save_calibration,
)

__all__ = [
    "DateAudit",
    "build_rows",
    "calibration_path",
    "config_hash",
    "historical_line",
    "load_calibration",
    "run_calibration",
    "save_calibration",
    "ticker_rows",
]

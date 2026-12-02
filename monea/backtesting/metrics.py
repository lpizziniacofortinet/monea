"""Performance metrics.

Conventions:
* Returns are per-bar simple returns of the marked-to-market equity curve,
  starting from the initial capital.
* Sharpe = mean(excess) / std(excess, ddof=1) * sqrt(periods_per_year).
* Sortino = mean(excess) / downside deviation * sqrt(periods_per_year), where
  downside deviation = sqrt(mean(min(excess, 0)^2)) over all periods.
* Max drawdown is reported as a negative fraction (e.g. -0.23).
* Undefined values (no trades, zero variance, no losing trades for profit
  factor) are ``None`` rather than infinities, so results stay JSON-safe.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from monea.backtesting.engine import Trade


def periods_per_year(index: pd.Index) -> float:
    """Infer the annualisation factor from bar spacing (252 trading days a year)."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return 252.0
    step = pd.Series(index).diff().median()
    if step >= pd.Timedelta(days=5):
        return 52.0
    if step >= pd.Timedelta(hours=20):
        return 252.0
    bars_per_day = pd.Series(1, index=index).groupby(index.normalize()).sum().median()
    return float(252.0 * bars_per_day)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 or not np.isfinite(den) else float(num / den)


def trade_stats(trades: list[Trade]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": None, "avg_trade_return": None, "profit_factor": None,
                "avg_r": None, "avg_bars_held": None}
    pnl = np.array([t.pnl for t in trades])
    gross_win = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl < 0].sum()
    rs = [t.r_multiple for t in trades if t.r_multiple is not None]
    return {
        "trades": n,
        "win_rate": float((pnl > 0).mean()),
        "avg_trade_return": float(np.mean([t.return_pct for t in trades])),
        "profit_factor": _ratio(gross_win, gross_loss),
        "avg_r": float(np.mean(rs)) if rs else None,
        "avg_bars_held": float(np.mean([t.bars_held for t in trades])),
    }


def compute_metrics(
    equity: pd.Series,
    trades: list[Trade],
    bars_in_market: int,
    ppy: float,
    initial_capital: float,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    n = len(equity)
    curve = pd.concat([pd.Series([initial_capital]), equity.reset_index(drop=True)], ignore_index=True)
    rets = curve.pct_change().dropna()
    excess = rets - risk_free_rate / ppy
    total = float(curve.iloc[-1] / initial_capital - 1)
    years = n / ppy
    annual = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else None
    sd = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2))) if len(excess) else 0.0
    out: dict[str, Any] = {
        "total_return": total,
        "annualized_return": annual,
        "max_drawdown": max_drawdown(curve),
        "sharpe": _ratio(float(excess.mean()) * np.sqrt(ppy), sd) if sd > 1e-15 else None,
        "sortino": _ratio(float(excess.mean()) * np.sqrt(ppy), downside) if downside > 1e-15 else None,
        "exposure": bars_in_market / n if n else 0.0,
        "bars": n,
    }
    out.update(trade_stats(trades))
    return out


def stats_by(trades: Iterable[Trade], key: Callable[[Trade], str]) -> dict[str, dict[str, Any]]:
    """Trade statistics grouped by ``key`` (e.g. pattern label or exit reason)."""
    groups: dict[str, list[Trade]] = {}
    for t in trades:
        groups.setdefault(key(t), []).append(t)
    return {k: trade_stats(v) for k, v in sorted(groups.items())}

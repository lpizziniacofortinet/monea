"""Event-driven, bar-by-bar backtesting engine.

Execution model (deliberately conservative):

* A strategy decides at the **close** of bar ``i`` using only data up to ``i``.
* Entries and signal-driven exits fill at the **open** of bar ``i + 1``.
* Stops and targets are checked intrabar from the entry bar onward. If both
  could have been hit in the same bar, the **stop** is assumed first. A gap
  through a level fills at the open, not at the level.
* Every fill pays adverse slippage (``slippage_bps``) and commission
  (``commission_bps`` of notional, each side).
* One position at a time. Quantities may be fractional.
* Time exits (``max_holding_bars``) fill at the close of the last allowed bar;
  any open position is closed at the close of the final bar of the window.

Equity is marked to market at every close. Cash accounting uses a margin
model: equity = initial capital + realised P&L - costs + open P&L.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from monea.backtesting.metrics import compute_metrics, periods_per_year
from monea.config import BacktestConfig
from monea.exceptions import BacktestError

log = logging.getLogger(__name__)

Side = Literal["long", "short"]


@dataclass(frozen=True)
class Order:
    """An entry request produced by a strategy at the close of a bar."""

    direction: Side
    stop: float | None = None
    target: float | None = None
    reason: str = ""
    tag: str = ""  # grouping key for statistics, e.g. "Bullish Gartley"
    score: float | None = None


class Strategy(Protocol):
    """A strategy turns bar ``i`` (and only bars ``<= i``) into an optional :class:`Order`."""

    name: str

    def prepare(self, df: pd.DataFrame) -> None:
        """Precompute causal state for ``df``. Must not let bar ``i`` see bars ``> i``."""

    def signal(self, i: int) -> Order | None:
        """Decision at the close of bar ``i``."""


@dataclass
class Trade:
    direction: Side
    signal_bar: int
    entry_bar: int
    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    stop: float | None
    target: float | None
    tag: str
    score: float | None
    equity_at_entry: float
    exit_bar: int = -1
    exit_time: pd.Timestamp | None = None
    exit_price: float = float("nan")
    exit_reason: str = ""
    commission: float = 0.0
    pnl: float = 0.0  # net of commission; slippage is already in the fill prices

    @property
    def sign(self) -> int:
        return 1 if self.direction == "long" else -1

    @property
    def return_pct(self) -> float:
        """Net P&L as a fraction of account equity at entry."""
        return self.pnl / self.equity_at_entry

    @property
    def r_multiple(self) -> float | None:
        if self.stop is None:
            return None
        risk = self.qty * abs(self.entry_price - self.stop)
        return self.pnl / risk if risk > 0 else None

    @property
    def bars_held(self) -> int:
        return self.exit_bar - self.entry_bar + 1

    def bars_held_at(self, i: int) -> int:
        return i - self.entry_bar + 1


@dataclass
class BacktestResult:
    strategy: str
    start: int
    end: int
    equity: pd.Series
    trades: list[Trade]
    metrics: dict[str, float | int | None]
    benchmark_return: float
    skipped: list[str] = field(default_factory=list)


def _size(cfg: BacktestConfig, equity: float, fill: float, stop: float | None) -> float:
    cap = equity * cfg.max_leverage / fill
    if cfg.sizing == "risk" and stop is not None:
        per_unit = abs(fill - stop)
        if per_unit <= 0:
            return 0.0
        return min(equity * cfg.risk_per_trade / per_unit, cap)
    return min(equity * cfg.fraction / fill, cap)


def run_backtest(
    df: pd.DataFrame,
    strategy: Strategy,
    cfg: BacktestConfig | None = None,
    start: int = 0,
    end: int | None = None,
    prepared: bool = False,
) -> BacktestResult:
    """Simulate ``strategy`` on bars ``[start, end)`` of ``df``.

    Bars before ``start`` are available to the strategy as history (indicator
    warm-up) but no trades are opened before ``start``. Set ``prepared=True``
    if ``strategy.prepare(df)`` has already been called.
    """
    cfg = cfg or BacktestConfig()
    n = len(df)
    end = n if end is None else end
    if not 0 <= start < end <= n:
        raise BacktestError(f"Invalid window [{start}, {end}) for {n} bars")
    if cfg.sizing not in ("risk", "fixed_fraction"):
        raise BacktestError(f"Unknown sizing {cfg.sizing!r}")
    if not prepared:
        strategy.prepare(df)

    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    idx = df.index
    slip = cfg.slippage_bps / 1e4
    comm = cfg.commission_bps / 1e4

    realised = cfg.initial_capital
    pos: Trade | None = None
    pending: tuple[Order, int] | None = None
    pending_exit = False
    trades: list[Trade] = []
    skipped: list[str] = []
    equity = np.full(end - start, np.nan)
    in_market = 0

    def close_pos(i: int, raw_price: float, reason: str) -> None:
        nonlocal pos, realised
        assert pos is not None
        fill = raw_price * (1 - slip * pos.sign)  # adverse: sell lower / buy back higher
        fee = abs(pos.qty) * fill * comm
        gross = pos.sign * pos.qty * (fill - pos.entry_price)
        pos.commission += fee
        pos.pnl = gross - pos.commission
        realised += gross - fee
        pos.exit_bar, pos.exit_time, pos.exit_price, pos.exit_reason = i, idx[i], fill, reason
        trades.append(pos)
        pos = None

    for i in range(start, end):
        held = pos is not None  # open at any point during this bar (incl. its exit bar)
        # 1. orders decided at the previous close execute at this open
        if pending_exit and pos is not None:
            close_pos(i, o[i], "signal_exit")
        pending_exit = False
        if pending is not None and pos is None:
            order, sig_bar = pending
            sign = 1 if order.direction == "long" else -1
            fill = o[i] * (1 + slip * sign)
            bad_stop = order.stop is not None and sign * (fill - order.stop) <= 0
            bad_target = order.target is not None and sign * (order.target - fill) <= 0
            if bad_stop or bad_target:
                skipped.append(f"bar {i}: open {o[i]:.4f} already beyond {'stop' if bad_stop else 'target'}")
            else:
                qty = _size(cfg, realised, fill, order.stop)
                if qty > 0:
                    fee = qty * fill * comm
                    realised -= fee
                    pos = Trade(order.direction, sig_bar, i, idx[i], fill, qty, order.stop, order.target,
                                order.tag, order.score, realised + fee, commission=fee)
                    held = True
                    log.debug("entry", extra={"ctx": {"bar": i, "dir": order.direction, "price": fill}})
        pending = None

        # 2. intrabar stop / target (stop first when ambiguous)
        if pos is not None:
            s, t = pos.stop, pos.target
            gap_ok = i > pos.entry_bar  # on the entry bar the open *is* the fill
            if pos.sign > 0:
                if s is not None and gap_ok and o[i] <= s:
                    close_pos(i, o[i], "stop_gap")
                elif s is not None and lo[i] <= s:
                    close_pos(i, s, "stop")
                elif t is not None and gap_ok and o[i] >= t:
                    close_pos(i, o[i], "target_gap")
                elif t is not None and h[i] >= t:
                    close_pos(i, t, "target")
            else:
                if s is not None and gap_ok and o[i] >= s:
                    close_pos(i, o[i], "stop_gap")
                elif s is not None and h[i] >= s:
                    close_pos(i, s, "stop")
                elif t is not None and gap_ok and o[i] <= t:
                    close_pos(i, o[i], "target_gap")
                elif t is not None and lo[i] <= t:
                    close_pos(i, t, "target")

        # 3. decisions at the close
        last = i == end - 1
        sig = None if last else strategy.signal(i)
        if sig is not None and sig.direction == "short" and not cfg.allow_short:
            sig = None
        if pos is not None:
            if last:
                close_pos(i, c[i], "end_of_window")
            elif cfg.max_holding_bars and pos.bars_held_at(i) >= cfg.max_holding_bars:
                close_pos(i, c[i], "time")
            elif cfg.exit_on_opposite and sig is not None and sig.direction != pos.direction:
                pending_exit = True
        if sig is not None and (pos is None or pending_exit):
            pending = (sig, i)

        if held:
            in_market += 1
        if pos is not None:
            equity[i - start] = realised + pos.sign * pos.qty * (c[i] - pos.entry_price)
        else:
            equity[i - start] = realised

    eq = pd.Series(equity, index=idx[start:end], name="equity")
    ppy = periods_per_year(idx)
    metrics = compute_metrics(eq, trades, in_market, ppy, cfg.initial_capital, cfg.risk_free_rate)
    bench = float(c[end - 1] / c[start] - 1)
    log.info("backtest complete", extra={"ctx": {"strategy": strategy.name, "start": start, "end": end,
                                                 "trades": len(trades)}})
    return BacktestResult(strategy.name, start, end, eq, trades, metrics, bench, skipped)


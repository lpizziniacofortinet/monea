"""Charts (optional; requires matplotlib).

* :func:`plot_analysis` - candlesticks, EMAs, swing points, harmonic patterns
  with PRZ, support/resistance, plus volume, RSI and MACD panels.
* :func:`plot_backtest` - equity curve vs buy-and-hold, drawdown, and trade
  markers on price.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from monea.engine import Analysis
from monea.indicators import ema, macd, rsi

if TYPE_CHECKING:
    from monea.backtesting.engine import BacktestResult

UP, DOWN = "#257de0", "#f47230"  # validated categorical slots (blue / orange)
ACCENT, INK, MUTED, GRID = "#6a4ce2", "#191919", "#666666", "#e6e6e6"
SUPPORT, RESIST = "#00b894", "#ec4647"


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED,
    })
    return plt


def _candles(ax, df: pd.DataFrame, x: np.ndarray) -> None:
    up = df["Close"] >= df["Open"]
    w = 0.6
    for mask, col in ((up, UP), (~up, DOWN)):
        sub = df[mask]
        xs = x[mask.to_numpy()]
        ax.vlines(xs, sub["Low"], sub["High"], color=col, lw=0.8)
        body = (sub["Close"] - sub["Open"]).abs().clip(lower=(df["High"] - df["Low"]).median() * 0.02)
        ax.bar(xs, body, w, bottom=sub[["Open", "Close"]].min(axis=1), color=col, lw=0)


def plot_analysis(df: pd.DataFrame, a: Analysis, path: str | Path, bars: int = 250) -> Path | None:
    """Multi-panel analysis chart of the last ``bars`` bars. Returns the path, or None without matplotlib."""
    plt = _plt()
    if plt is None:
        return None
    full = df
    df = full.iloc[-bars:]
    off = len(full) - len(df)
    x = np.arange(len(df))
    pos = {ts: i for i, ts in enumerate(df.index)}

    fig, (ax, axv, axr, axm) = plt.subplots(
        4, 1, sharex=True, figsize=(14, 10), gridspec_kw={"height_ratios": [5, 1.2, 1.5, 1.5]}
    )
    _candles(ax, df, x)
    for n, col, style in ((20, "#9c9c9c", ":"), (50, "#00a888", "-"), (200, "#d28e05", "-")):
        ax.plot(x, ema(full["Close"], n).iloc[off:], color=col, lw=1.1, ls=style, label=f"EMA{n}")

    lo, hi = df["Low"].min(), df["High"].max()
    pad = (hi - lo) * 0.08
    below = sorted((lv for lv in a.levels if lv.price < a.close), key=lambda lv: -lv.price)[:3]
    above = sorted((lv for lv in a.levels if lv.price >= a.close), key=lambda lv: lv.price)[:3]
    labelled: list[float] = []
    for lv in sorted(below + above, key=lambda lv: lv.price):  # the three nearest on each side
        if lo - pad <= lv.price <= hi + pad:
            col = SUPPORT if lv.kind == "support" else RESIST
            ax.axhline(lv.price, color=col, lw=0.6 + 0.35 * min(lv.touches, 4), alpha=0.55)
            if all(abs(lv.price - y) > (hi - lo) * 0.025 for y in labelled):  # avoid overlapping labels
                ax.text(x[-1] + 1, lv.price, f"{lv.price:.2f} ×{lv.touches}", color=col, fontsize=7,
                        va="center")
                labelled.append(lv.price)

    sw = [s for s in a.swings.swings if s.timestamp in pos]
    for s in sw:
        mk, col, dy = ("v", DOWN, 1) if s.kind == "high" else ("^", UP, -1)
        ax.scatter(pos[s.timestamp], s.price + dy * pad * 0.15, marker=mk, color=col, s=28, zorder=5,
                   edgecolor="white", lw=0.6)
    if sw:
        ax.plot([pos[s.timestamp] for s in sw], [s.price for s in sw], color=MUTED, lw=0.7, ls="--",
                alpha=0.7, label="Swings")

    for p in a.patterns:
        pts = [q for q in p.points.values() if q.timestamp in pos]
        if len(pts) < 5:
            continue
        xs_, ys_ = [pos[q.timestamp] for q in pts], [q.price for q in pts]
        ax.plot(xs_, ys_, color=ACCENT, lw=1.8, zorder=6)
        ax.fill_between([xs_[2] if len(xs_) > 2 else xs_[0], x[-1] + 3], p.prz.low, p.prz.high,
                        color=ACCENT, alpha=0.13, lw=0)
        for lbl, xx, yy in zip("XABCD", xs_, ys_, strict=True):
            ax.annotate(lbl, (xx, yy), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=8, fontweight="bold", color=ACCENT)
        ax.annotate(f"{p.label} [{p.status}] q={p.quality:.0f}", (xs_[-1], ys_[-1]),
                    xytext=(-6, -16), textcoords="offset points", fontsize=8, color=ACCENT, ha="right",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

    s = a.signal
    ax.set_title(f"{a.ticker} · {a.interval} · {a.as_of:%Y-%m-%d} · close {a.close:.2f}\n"
                 f"{s.verdict}  (score {s.score:+.0f}, regime: {a.regime.label})", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
    ax.set_ylabel("price")

    vol = df["Volume"]
    axv.bar(x, vol, color=np.where(df["Close"] >= df["Open"], UP, DOWN), width=0.7, alpha=0.6)
    axv.plot(x, full["Volume"].rolling(20).mean().iloc[off:], color=INK, lw=0.9, label="20-bar avg")
    axv.set_ylabel("volume")
    axv.legend(loc="upper left", fontsize=7, frameon=False)

    r = rsi(full["Close"]).iloc[off:]
    axr.plot(x, r, color=ACCENT, lw=1)
    axr.axhspan(70, 100, color=DOWN, alpha=0.07, lw=0)
    axr.axhspan(0, 30, color=UP, alpha=0.07, lw=0)
    axr.set_ylim(0, 100)
    axr.set_yticks([30, 50, 70])
    axr.set_ylabel("RSI 14")

    m = macd(full["Close"]).iloc[off:]
    axm.bar(x, m["histogram"], color=np.where(m["histogram"] >= 0, UP, DOWN), width=0.7, alpha=0.6)
    axm.plot(x, m["macd"], color=INK, lw=1, label="MACD")
    axm.plot(x, m["signal"], color=DOWN, lw=1, label="signal")
    axm.axhline(0, color=MUTED, lw=0.6)
    axm.set_ylabel("MACD 12/26/9")
    axm.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)

    ticks = np.linspace(0, len(df) - 1, min(8, len(df))).astype(int)
    axm.set_xticks(ticks)
    fmt = "%Y-%m-%d %H:%M" if a.interval in ("1h", "4h") else "%Y-%m-%d"
    axm.set_xticklabels([df.index[t].strftime(fmt) for t in ticks], fontsize=8)
    axm.set_xlim(-1, len(df) + 8)
    fig.tight_layout()
    out = Path(path)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_backtest(
    df: pd.DataFrame, res: BacktestResult, path: str | Path, title: str = ""
) -> Path | None:
    """Equity vs buy-and-hold, drawdown, and trades on price for one backtest window."""
    plt = _plt()
    if plt is None:
        return None
    win = df.iloc[res.start : res.end]
    eq = res.equity
    bh = win["Close"] / win["Close"].iloc[0] * eq.iloc[0] if len(eq) else eq
    fig, (axp, axe, axd) = plt.subplots(3, 1, sharex=True, figsize=(13, 8.5),
                                        gridspec_kw={"height_ratios": [2.2, 2, 1]})
    axp.plot(win.index, win["Close"], color=INK, lw=0.9)
    for t in res.trades:
        col = UP if t.pnl > 0 else DOWN
        axp.plot([t.entry_time, t.exit_time], [t.entry_price, t.exit_price], color=col, lw=1.6)
        axp.scatter(t.entry_time, t.entry_price, marker="^" if t.direction == "long" else "v", color=col,
                    s=30, zorder=5, edgecolor="white", lw=0.5)
    axp.set_ylabel("price")
    axp.set_title(title or f"{res.strategy}: {len(res.trades)} trades "
                  "(blue = winner, orange = loser; ▲ long, ▼ short)", loc="left", fontsize=10)

    axe.plot(eq.index, eq, color=UP, lw=1.4, label="strategy")
    axe.plot(bh.index, bh, color=MUTED, lw=1, ls="--", label="buy & hold")
    axe.set_ylabel("equity")
    axe.legend(loc="upper left", frameon=False, fontsize=8)

    dd = eq / eq.cummax() - 1
    axd.fill_between(dd.index, dd, 0, color=DOWN, alpha=0.35, lw=0)
    axd.set_ylabel("drawdown")
    axd.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    out = Path(path)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out

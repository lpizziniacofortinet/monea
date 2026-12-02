"""Optional chart output (requires matplotlib)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from monea.engine import Analysis
from monea.indicators import ema, rsi


def plot_analysis(df: pd.DataFrame, a: Analysis, path: str | Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, (ax, ax_rsi) = plt.subplots(
        2, 1, sharex=True, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot(df.index, df["Close"], color="#333", lw=1.2, label="Close")
    for n, col in ((50, "#2a9d8f"), (200, "#e76f51")):
        ax.plot(df.index, ema(df["Close"], n), color=col, lw=1, label=f"EMA{n}")
    sw = a.swings.swings
    if sw:
        ax.plot([s.timestamp for s in sw], [s.price for s in sw], color="#8d99ae", lw=0.8,
                ls="--", label="Swings")
    for lv in a.levels:
        ax.axhline(lv.price, color="#90be6d" if lv.kind == "support" else "#f94144",
                   lw=0.6 + 0.3 * min(lv.touches, 4), alpha=0.5)
    for p in a.patterns:
        pts = list(p.points.values())
        ax.plot([q.timestamp for q in pts], [q.price for q in pts], color="#7209b7", lw=1.5)
        ax.axhspan(p.prz.low, p.prz.high, color="#7209b7", alpha=0.12)
        ax.annotate(f"{p.label} ({p.status})", (pts[-1].timestamp, pts[-1].price),
                    fontsize=8, color="#7209b7")
    ax.set_title(f"{a.ticker} {a.interval} — {a.signal.verdict}")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    ax_rsi.plot(df.index, rsi(df["Close"]), color="#6a4c93", lw=1)
    ax_rsi.axhline(70, color="#f94144", ls="--", lw=0.8)
    ax_rsi.axhline(30, color="#90be6d", ls="--", lw=0.8)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI")
    ax_rsi.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(path)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out

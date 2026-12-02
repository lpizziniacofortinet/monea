"""Regenerate the figures in docs/images from the engine itself.

    python docs/scripts/make_figures.py

Everything is drawn from deterministic synthetic data, so the figures are
reproducible and do not need network access.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from monea import analyze  # noqa: E402
from monea.config import SwingConfig  # noqa: E402
from monea.market import analyze_structure, classify_regime  # noqa: E402
from monea.patterns import SPECS, compute_prz, detect_swings  # noqa: E402
from monea.reporting import to_text  # noqa: E402
from monea.reporting.plot import plot_analysis  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette (validated categorical slots) + text inks.
BULL = "#257de0"  # slot 1 blue
BEAR = "#f47230"  # slot 2 orange
ACCENT = "#6a4ce2"  # slot 7 violet
PRICE = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": MUTED,
    "axes.titlecolor": PRICE,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# --------------------------------------------------------------------------- helpers
def path(points, bars=10):
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:], strict=True):
        out.extend(np.linspace(a, b, bars + 1)[1:])
    return np.asarray(out, float)


def ohlcv(close, wick=0.0, volume=1000.0, seed=None):
    close = np.asarray(close, float)
    open_ = np.concatenate([[close[0]], close[:-1]])
    df = pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close) + wick,
        "Low": np.minimum(open_, close) - wick, "Close": close,
        "Volume": np.broadcast_to(volume, close.shape).astype(float),
    }, index=pd.date_range("2024-01-01", periods=len(close), freq="D"))
    return df


def ideal(xb, xd, k, x=100.0, xa=100.0):
    a = x + xa
    b = a - xb * xa
    d = a - xd * xa
    c = b + (xd - xb) / ((k - 1) * xb) * xb * xa
    return [x, a, b, c, d]


def save(fig, name):
    fig.savefig(OUT / name, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# --------------------------------------------------------------------------- 1. patterns
def fig_harmonic_patterns():
    shapes = {
        "Gartley": (0.618, 0.786, 1.45),
        "Bat": (0.45, 0.886, 2.1),
        "Butterfly": (0.786, 1.27, 1.9),
        "Crab": (0.618, 1.618, 3.1),
    }
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for ax, (name, (xb, xd, k)) in zip(axes, shapes.items(), strict=True):
        spec = SPECS[name]
        x, a, b, c, d = pts = ideal(xb, xd, k)
        prz = compute_prz(x, a, b, c, spec, 0.04)
        xs = np.arange(5)
        ax.axhspan(prz.low, prz.high, color=ACCENT, alpha=0.14, lw=0)
        ax.text(4.15, (prz.low + prz.high) / 2, "PRZ", color=ACCENT, va="center", fontsize=9,
                fontweight="bold")
        ax.axhline(x, color=MUTED, lw=0.8, ls=":")
        ax.plot(xs, pts, color=BULL, lw=2, marker="o", ms=7, mec="white", mew=2)
        for i, (lbl, p) in enumerate(zip("XABCD", pts, strict=True)):
            off = 8 if lbl in "AC" else -14
            ax.annotate(lbl, (i, p), xytext=(0, off), textcoords="offset points", ha="center",
                        fontweight="bold", color=PRICE)
        rules = (f"B = {spec.xb.describe()} XA\nC = {spec.ac.describe()} AB\n"
                 f"CD = {spec.cd_bc.describe()} BC\nD = {spec.xd.describe()} XA")
        ax.text(0.0, -0.03, rules, transform=ax.transAxes, va="top", fontsize=8.5, color=MUTED,
                family="monospace")
        ax.set_title(f"Bullish {name}")
        ax.set_xticks([])
        ax.set_xlim(-0.4, 4.7)
    axes[0].set_ylabel("price")
    fig.suptitle("Harmonic patterns (bullish shown; bearish is the mirror image). "
                 "D in the PRZ = potential reversal up.", color=MUTED, y=1.02)
    save(fig, "harmonic_patterns.png")


# --------------------------------------------------------------------------- 2. swings
def fig_swings():
    rng = np.random.default_rng(4)
    close = path([100, 118, 106, 125, 112, 121], 14) + rng.normal(0, 0.8, 71)
    df = ohlcv(close, wick=0.6)
    res = detect_swings(df, SwingConfig(method="percent", percent=0.05))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(df.index, df["Close"], color=MUTED, lw=1.2, label="Close")
    sw = res.swings
    ax.plot([s.timestamp for s in sw] + [res.pending.timestamp],
            [s.price for s in sw] + [res.pending.price], color=BULL, lw=1.6, label="ZigZag")
    for s in sw:
        col = BULL if s.kind == "low" else BEAR
        ax.plot(s.timestamp, s.price, "o", color=col, ms=8, mec="white", mew=2, zorder=5)
        conf = df.index[s.confirmed_at]
        ax.annotate("", xy=(conf, df["Close"].iloc[s.confirmed_at]), xytext=(s.timestamp, s.price),
                    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1, ls="--"))
        ax.plot(conf, df["Close"].iloc[s.confirmed_at], "s", color=ACCENT, ms=6, zorder=5)
    p = res.pending
    ax.plot(p.timestamp, p.price, "o", mfc="white", mec=BULL, ms=9, mew=2, zorder=6)
    ax.annotate("pending (unconfirmed)", (p.timestamp, p.price), xytext=(-150, -22),
                textcoords="offset points", color=MUTED, fontsize=9)
    s = sw[2]
    ax.annotate("swing extreme", (s.timestamp, s.price), xytext=(-95, -4), textcoords="offset points",
                color=PRICE, fontsize=9)
    ax.annotate(f"confirmed {s.confirmed_at - s.index} bars later\n(price reversed ≥ threshold)",
                (df.index[s.confirmed_at], df["Close"].iloc[s.confirmed_at]), xytext=(10, -30),
                textcoords="offset points", color=ACCENT, fontsize=9)
    ax.set_title("Swing detection: a swing only exists once price has reversed by the threshold")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "swings.png")


# --------------------------------------------------------------------------- 3. structure
def fig_structure():
    rng = np.random.default_rng(5)
    pts = [100, 115, 106, 124, 114, 133, 123, 128, 104]
    close = path(pts, 10) + rng.normal(0, 0.5, 81)
    df = ohlcv(close, wick=0.4)
    res = detect_swings(df, SwingConfig(method="percent", percent=0.04))
    ms = analyze_structure(df, res)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(df.index, df["Close"], color=MUTED, lw=1.2)
    for ls in ms.swings:
        s = ls.swing
        col = BULL if ls.label in ("HH", "HL") else BEAR if ls.label in ("LH", "LL") else MUTED
        ax.plot(s.timestamp, s.price, "o", color=col, ms=7, mec="white", mew=1.5, zorder=5)
        if ls.label != "first":
            ax.annotate(ls.label, (s.timestamp, s.price), xytext=(0, 9 if s.kind == "high" else -16),
                        textcoords="offset points", ha="center", fontweight="bold", color=col)
    for e in ms.events:
        col = BULL if e.direction == "bullish" else BEAR
        ax.hlines(e.level, e.broken_swing.timestamp, e.timestamp, color=col, lw=1.2, ls="--")
        ax.annotate(e.kind, (e.timestamp, e.level), xytext=(4, 4 if e.direction == "bullish" else -12),
                    textcoords="offset points", color=col, fontweight="bold", fontsize=9)
    ax.set_title("Market structure: HH/HL = uptrend, BOS = continuation break, CHoCH = first break against trend")
    save(fig, "structure.png")


# --------------------------------------------------------------------------- 4. regime
def ar1(rng, n, phi=0.92, sigma=0.6):
    x = [0.0]
    for _ in range(n - 1):
        x.append(phi * x[-1] + rng.normal(0, sigma))
    return np.asarray(x)


def fig_regime():
    rng = np.random.default_rng(1)
    n = 300
    t = np.arange(n)
    cases = {
        "Trending": np.linspace(100, 190, n) + 3 * np.sin(t / 9) + rng.normal(0, 0.6, n),
        "Ranging": 100 + ar1(np.random.default_rng(1), n),
        "Volatility spike": np.concatenate([100 + np.cumsum(rng.normal(0, 0.25, 270)),
                                            np.full(30, np.nan)]),
    }
    v = cases["Volatility spike"]
    v[270:] = v[269] + np.cumsum(rng.normal(0, 2.5, 30))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, (name, c) in zip(axes, cases.items(), strict=True):
        df = ohlcv(c, wick=0.3)
        r = classify_regime(df)
        ax.plot(df.index, c, color=PRICE, lw=1)
        ax.set_title(name)
        ax.text(0.02, 0.96, f"trend: {r.trend}\nvolatility: {r.volatility}\nADX {r.adx:.0f} · "
                f"ATR pct-ile {r.atr_percentile:.0f}", transform=ax.transAxes, va="top",
                family="monospace", fontsize=8.5, color=MUTED,
                bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.4"))
        ax.set_xticks([])
    fig.suptitle("Regime = trend axis (ADX, DI, EMA slope) × volatility axis (ATR% percentile)",
                 color=MUTED, y=1.03)
    save(fig, "regime.png")


# --------------------------------------------------------------------------- 5/6/7 example
def example_df():
    rng = np.random.default_rng(7)
    r = np.concatenate([rng.normal(0.002, 0.012, 200), rng.normal(-0.0015, 0.02, 150),
                        rng.normal(0.0005, 0.01, 150)])
    c = 100 * np.exp(np.cumsum(r))
    df = ohlcv(c, volume=rng.integers(500_000, 1_500_000, 500))
    sp = np.abs(rng.normal(0, 0.008, 500)) * c
    df["High"] += sp
    df["Low"] -= sp
    return df.iloc[:388]


def fig_confluence(a):
    s = a.signal
    from monea.config import ScoringConfig

    w = ScoringConfig().weights
    used = sum(w[c] for c in s.category_scores)
    cats = sorted(s.category_scores, key=lambda c: s.category_scores[c] * w[c])
    contrib = [100 * w[c] * s.category_scores[c] / used for c in cats]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    cols = [BULL if v > 0 else BEAR for v in contrib]
    ax.barh(cats, contrib, color=cols, height=0.55)
    ax.axvline(0, color=MUTED, lw=0.8)
    thr = 35
    for x in (thr, -thr):
        ax.axvline(x, color=ACCENT, lw=1, ls="--")
    ax.text(-thr - 1, -0.45, "bearish threshold −35", color=ACCENT, ha="right", fontsize=8.5)
    ax.text(thr + 1, -0.45, "bullish threshold +35", color=ACCENT, ha="left", fontsize=8.5)
    for i, v in enumerate(contrib):
        ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", color=PRICE, fontsize=8.5)
    ax.set_xlim(-50, 50)
    ax.set_xlabel("contribution to score (bearish ← → bullish)")
    ax.set_title(f"Confluence: weighted category contributions sum to {s.score:+.1f}\n{s.verdict}",
                 fontsize=10.5, loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "confluence.png")


def fig_report(a):
    terminal(to_text(a).replace("_Monea", "Monea").rstrip("_"), "$ monea SYNTH --period 2y",
             "report_screenshot.png")


def terminal(txt, prompt, name):
    import textwrap

    lines = []
    for raw in txt.splitlines():
        lines += textwrap.wrap(raw, 140, subsequent_indent="    ") or [""]
    h = 0.17 * len(lines) + 0.4
    fig = plt.figure(figsize=(12.5, h))
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.01, 0.995, prompt, family="monospace", fontsize=9,
             color="#7fd1a8", va="top")
    for i, line in enumerate(lines):
        col = "#e6e6e6"
        if line.startswith("#"):
            col = "#8ab4f8"
        elif line.startswith("- [") or line.startswith("    "):
            col = "#c8c8c8"
        fig.text(0.01, 0.995 - (i + 1.5) / (len(lines) + 2), line, family="monospace",
                 fontsize=8.6, color=col, va="top")
    fig.savefig(OUT / name, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", OUT / name)


# --------------------------------------------------------------------------- 8-11 backtesting
def backtest_df():
    """Regime-switching synthetic market (seed chosen as a typical, not best, outcome)."""
    rng = np.random.default_rng(24)
    n = 2000
    mu = np.repeat(rng.choice([0.002, -0.002, 0.0], size=n // 250), 250)
    c = 100 * np.exp(np.cumsum(mu + rng.normal(0, 0.011, n)))
    df = ohlcv(c, volume=rng.integers(500_000, 1_500_000, n))
    sp = np.abs(rng.normal(0, 0.005, n)) * c
    df["High"] += sp
    df["Low"] -= sp
    return df


def fig_walk_forward_timeline(df, wf):
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(wf.folds) + 1.3))
    for k, f in enumerate(wf.folds):
        y = len(wf.folds) - k
        tr0, tr1 = df.index[f.train[0]], df.index[f.train[1] - 1]
        te0, te1 = df.index[f.test[0]], df.index[f.test[1] - 1]
        ax.barh(y, tr1 - tr0, left=tr0, height=0.6, color=BULL, alpha=0.25)
        ax.barh(y, te1 - te0, left=te0, height=0.6, color=BEAR if f.sat_out else BULL)
        r = f.result.metrics["total_return"]
        ax.text(te1, y, f"  {'sat out' if f.sat_out else f'{r:+.1%}'}", va="center", fontsize=8,
                color=MUTED)
    ax.set_yticks(range(1, len(wf.folds) + 1))
    ax.set_yticklabels([f"fold {len(wf.folds) - i}" for i in range(len(wf.folds))], fontsize=8)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=BULL, alpha=0.25, label="train: parameters chosen here"),
                       Patch(color=BULL, label="test: out-of-sample, reported"),
                       Patch(color=BEAR, label="test: sat out (training failed)")],
              loc="lower left", fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0, 1.0))
    ax.set_title("Walk-forward: optimise on each window, then trade the next unseen window", loc="left",
                 pad=24)
    save(fig, "walk_forward.png")


def fig_monte_carlo(mc):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(mc.samples, bins=50, color=BULL, alpha=0.8, edgecolor="white", linewidth=0.5)
    for k, ls in (("p5", ":"), ("p50", "-"), ("p95", ":")):
        v = mc.total_return[k]
        ax.axvline(v, color=PRICE, ls=ls, lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.92, f" {k} {v:+.0%}", fontsize=8, color=PRICE)
    ax.axvline(mc.observed_total_return, color=BEAR, lw=2)
    ax.annotate(f"observed {mc.observed_total_return:+.0%}", (mc.observed_total_return, ax.get_ylim()[1] * 0.6),
                xytext=(40, 0), textcoords="offset points", color=BEAR, fontsize=8.5, fontweight="bold",
                va="center", bbox=dict(fc="white", ec="none", pad=1),
                arrowprops=dict(arrowstyle="-", color=BEAR, lw=1))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("total return across bootstrap resamples of the out-of-sample trades")
    ax.set_title(f"Monte Carlo: {mc.runs} resamples · probability of loss {mc.prob_loss:.0%}", loc="left")
    save(fig, "monte_carlo.png")


def backtest_figures():
    from monea.backtesting import DEFAULT_GRIDS, make_factory, monte_carlo, walk_forward
    from monea.backtesting.engine import BacktestResult
    from monea.config import MoneaConfig
    from monea.reporting.backtest_report import monte_carlo_text, walk_forward_text
    from monea.reporting.plot import plot_backtest

    df = backtest_df()
    cfg = MoneaConfig()
    wf = walk_forward(df, make_factory("confluence", cfg), DEFAULT_GRIDS["confluence"], cfg.backtest)
    fig_walk_forward_timeline(df, wf)
    res = BacktestResult("walk-forward", wf.folds[0].test[0], wf.folds[-1].test[1], wf.equity,
                         wf.trades, wf.metrics, wf.benchmark_return)
    plot_backtest(df, res, OUT / "backtest_equity.png",
                  "SYNTH · confluence · walk-forward out-of-sample (blue = winner, orange = loser)")
    print("wrote", OUT / "backtest_equity.png")
    mc = monte_carlo(wf.trades, 2000, 7)
    fig_monte_carlo(mc)
    terminal(walk_forward_text(wf, df.index) + "\n\n" + monte_carlo_text(mc),
             "$ monea backtest SYNTH --strategy confluence --monte-carlo 2000", "backtest_report.png")


def main():
    fig_harmonic_patterns()
    fig_swings()
    fig_structure()
    fig_regime()
    df = example_df()
    a = analyze(df, ticker="SYNTH")
    plot_analysis(df, a, OUT / "example_chart.png")
    print("wrote", OUT / "example_chart.png")
    fig_confluence(a)
    fig_report(a)
    backtest_figures()


if __name__ == "__main__":
    main()

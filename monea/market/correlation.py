"""How a watchlist moves together (Phase 8.2).

Correlations of log returns per bar (daily by default) over a trailing window, computed two ways:

* **raw**: as the prices move;
* **residual**: after removing each ticker's market component (a simple beta to
  the market over the same window), which shows the bets that genuinely overlap
  rather than "everything fell because the market fell".

The **effective number of independent bets** summarises a correlation matrix C
with eigenvalues λ as ``(Σλ)² / Σλ²``: N for N uncorrelated tickers, 1 for N copies
of the same one. It describes the watchlist; it is not a recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CorrelationView:
    tickers: list[str]  # ordered so similar names sit together
    raw: np.ndarray
    residual: np.ndarray | None
    effective_bets: float
    effective_bets_residual: float | None
    window: int
    n_obs: int
    market: str | None
    top_pairs: list[tuple[str, str, float]]  # most alike (residual if available)
    dropped: dict[str, str] = field(default_factory=dict)

    def sentence(self) -> str:
        n = len(self.tickers)
        s = f"These {n} tickers behave like about {self.effective_bets:.1f} independent bets"
        if self.effective_bets_residual is not None:
            s += f" ({self.effective_bets_residual:.1f} once the shared {self.market} move is removed)"
        s += "."
        if self.top_pairs:
            s += " Most alike: " + ", ".join(f"{a} and {b} ({c:.2f})" for a, b, c in self.top_pairs) + "."
        return s


def effective_bets(corr: np.ndarray) -> float:
    """``(Σλ)² / Σλ²`` over the eigenvalues of a correlation matrix (negatives clipped)."""
    lam = np.clip(np.linalg.eigvalsh((corr + corr.T) / 2), 0, None)
    denom = float((lam**2).sum())
    return float(lam.sum() ** 2 / denom) if denom > 0 else 1.0


def cluster_order(corr: np.ndarray) -> list[int]:
    """Leaf order of average-linkage clustering on distance 1 - ρ (similar names adjacent)."""
    n = len(corr)
    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best, pair = -np.inf, (0, 1)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                sim = float(np.mean(corr[np.ix_(clusters[a], clusters[b])]))
                if sim > best:
                    best, pair = sim, (a, b)
        a, b = pair
        merged = clusters[a] + clusters[b]
        clusters = [c for k, c in enumerate(clusters) if k not in (a, b)] + [merged]
    return clusters[0]


def watchlist_correlation(
    closes: dict[str, pd.Series],
    market_close: pd.Series | None = None,
    market: str | None = None,
    window: int = 120,
    min_obs: int = 60,
) -> CorrelationView | None:
    """Correlation view of the watchlist, or ``None`` with fewer than two usable tickers."""
    return correlation_or_reason(closes, market_close, market, window, min_obs)[0]


def _left_out(dropped: dict[str, str]) -> str:
    return f" Left out: {'; '.join(f'{t} ({why})' for t, why in dropped.items())}." if dropped else ""


def correlation_or_reason(
    closes: dict[str, pd.Series],
    market_close: pd.Series | None = None,
    market: str | None = None,
    window: int = 120,
    min_obs: int = 60,
) -> tuple[CorrelationView | None, str | None]:
    """``(view, None)``, or ``(None, why the view can't be shown)``."""
    if len(closes) < 2:
        return None, "Correlation needs at least two tickers."
    # Each ticker's returns over its own previous bar, then put side by side. Differencing the
    # merged frame instead would turn every bar next to another ticker's extra timestamp into NaN.
    rets = pd.concat({t: np.log(c.astype(float)).diff() for t, c in closes.items()}, axis=1, sort=True)
    # The shared timeline: bar times at least half the tickers have. A ticker whose bars sit at other
    # times (e.g. intraday data on different boundaries) then shows up as poorly covered, and is
    # dropped with a note, instead of breaking the view for everyone.
    need = max(2, -(-rets.shape[1] // 2))
    rets = rets[rets.notna().sum(axis=1) >= need].iloc[-window:]
    dropped: dict[str, str] = {}
    for t in list(rets.columns):
        have = int(rets[t].notna().sum())
        if have < min_obs:
            dropped[t] = f"only {have} of the last {len(rets)} shared bars available"
    rets = rets.drop(columns=list(dropped)).dropna()
    if rets.shape[1] < 2 or len(rets) < min_obs:
        return None, (f"Correlation not shown: fewer than two tickers have at least {min_obs} of the last "
                      f"{window} bars at the same times.{_left_out(dropped)}")

    flat = [t for t in rets.columns if rets[t].std() == 0]
    for t in flat:
        dropped[t] = "price did not move in the window"
    rets = rets.drop(columns=flat)
    if rets.shape[1] < 2:
        return None, f"Correlation not shown: fewer than two tickers moved in the window.{_left_out(dropped)}"

    raw = np.corrcoef(rets.to_numpy().T)
    residual = eff_res = None
    if market_close is not None and not market_close.empty:
        m = np.log(market_close.reindex(rets.index.union(market_close.index)).sort_index()).diff()
        m = m.reindex(rets.index)
        ok = m.notna().to_numpy()
        if ok.sum() >= min_obs:
            x = m.to_numpy()[ok]
            xc = x - x.mean()
            cols = list(rets.columns)
            res_cols: dict[str, np.ndarray] = {}
            for t in cols:
                y = rets[t].to_numpy()[ok]
                beta = float(xc @ (y - y.mean()) / (xc @ xc)) if xc @ xc > 0 else 0.0
                e = y - beta * x
                if e.std() > 1e-12:  # the market itself (or a perfect tracker) has no residual
                    res_cols[t] = e
            if len(res_cols) >= 2:
                sub = np.corrcoef(np.vstack(list(res_cols.values())))
                residual = np.full((len(cols), len(cols)), np.nan)  # NaN = no residual (e.g. the market itself)
                pos = [cols.index(t) for t in res_cols]
                residual[np.ix_(pos, pos)] = sub
                eff_res = effective_bets(sub)
                for t in cols:
                    if t not in res_cols:
                        dropped.setdefault(t, "moves with the market itself, so it has no residual")

    order = cluster_order(raw)
    tickers = [list(rets.columns)[k] for k in order]
    raw = raw[np.ix_(order, order)]
    if residual is not None:
        residual = residual[np.ix_(order, order)]
    ref = residual if residual is not None else raw
    pairs = sorted(
        ((tickers[a], tickers[b], float(ref[a, b])) for a in range(len(tickers)) for b in range(a + 1, len(tickers))
         if np.isfinite(ref[a, b])),
        key=lambda p: -p[2],
    )
    return CorrelationView(
        tickers=tickers, raw=raw, residual=residual, effective_bets=effective_bets(raw),
        effective_bets_residual=eff_res, window=window, n_obs=len(rets),
        market=market if residual is not None else None,
        top_pairs=[p for p in pairs[:3] if p[2] > 0.3], dropped=dropped,
    ), None

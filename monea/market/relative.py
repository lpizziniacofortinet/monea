"""Relative strength: is it the stock, or the market? (Phase 8.1)

For every bar, a rolling least-squares regression over the previous ``window``
bars (strictly before the bar) explains the stock's daily log return with its
market and, for US tickers, a sector ETF:

    r_stock = α + β_m · r_market + β_s · r_sector⊥ + ε

``r_sector⊥`` is the sector return with its own market component removed
(estimated on the same window), so the two betas do not compete for the same
variance. The **residual** at a bar is ``r_stock − β_m·r_market − β_s·r_sector⊥``
using the betas estimated *before* that bar: an out-of-sample measure of how
much the stock did beyond what its market and sector implied. The intercept is
deliberately kept in the residual, so a stock that keeps outperforming shows up
as positive relative strength instead of being absorbed into α.

The sector ETF is chosen from the data (highest correlation between the stock's
and the sector's market-adjusted returns) and re-chosen every
``reselect_every`` bars, always using only past data, unless a mapping is
configured. The best candidate is used only if that correlation reaches
``sector_min_corr``: the best of eleven weak fits is usually noise (a
cybersecurity stock "matching" financials at 0.2), so the stock is then
compared with the market alone, and the note says which ETF came closest.
Everything here is causal: values at bar ``i`` use bars ``<= i``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from monea.config import RelativeConfig


@dataclass(frozen=True)
class Benchmarks:
    market: str | None
    sectors: tuple[str, ...]
    sector_reason: str  # "configured", "auto", or why none


def benchmarks_for(ticker: str, cfg: RelativeConfig) -> Benchmarks:
    """Which market index and sector candidates apply to ``ticker``."""
    t = ticker.upper()
    market = cfg.market
    for suffix, index in cfg.exchange_markets.items():
        if t.endswith(suffix.upper()):
            market = index
            if t not in cfg.sector_map:
                return Benchmarks(market, (), "US sector ETFs don't apply to this exchange")
    if t == market.upper() or t.startswith("^"):
        return Benchmarks(None, (), "this is a market index")
    if t in cfg.sector_map:
        return Benchmarks(market, (cfg.sector_map[t].upper(),), "configured")
    if t in {s.upper() for s in cfg.sectors}:
        return Benchmarks(market, (), "this is a sector ETF")
    return Benchmarks(market, tuple(s.upper() for s in cfg.sectors), "auto")


def _log_returns(close: pd.Series, index: pd.Index) -> np.ndarray:
    aligned = close.reindex(index)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(aligned.to_numpy(dtype=float)).astype(float) - np.log(aligned.shift(1).to_numpy(dtype=float))


def _beta(y: np.ndarray, x: np.ndarray) -> float:
    xc = x - x.mean()
    den = float(xc @ xc)
    return float(xc @ (y - y.mean()) / den) if den > 0 else 0.0


@dataclass
class RelativeSeries:
    """Per-bar results for one stock, aligned to its index (NaN where unavailable)."""

    index: pd.Index
    market: str
    beta_market: np.ndarray
    beta_sector: np.ndarray
    r2: np.ndarray
    resid: np.ndarray  # out-of-sample daily log residual
    resid_std: np.ndarray  # std of in-window residuals (daily, log)
    n_obs: np.ndarray
    sector: list[str | None]
    sector_corr: np.ndarray
    sector_reason: str
    periods_per_year: float
    # When no sector was used: the closest automatic candidate and its correlation (too weak to use).
    rejected: list[str | None] = field(default_factory=list)
    rejected_corr: np.ndarray | None = None


def compute_relative(
    close: pd.Series,
    market_close: pd.Series,
    sector_closes: dict[str, pd.Series],
    cfg: RelativeConfig,
    market_symbol: str,
    sector_reason: str = "auto",
    periods_per_year: float = 252.0,
) -> RelativeSeries:
    idx = close.index
    n = len(idx)
    r = _log_returns(close, idx)
    m = _log_returns(market_close, idx)
    sectors = {k: _log_returns(v, idx) for k, v in sector_closes.items()}
    nan = np.full(n, np.nan)
    beta_m, beta_s, r2, resid, rstd, nobs, scorr = (nan.copy() for _ in range(7))
    chosen_by_bar: list[str | None] = [None] * n
    chosen: str | None = None
    corr_val = np.nan
    weak: str | None = None  # best automatic candidate rejected as too weak
    weak_c = np.nan
    rejected_by_bar: list[str | None] = [None] * n
    rcorr = nan.copy()
    last_sel = -10**9
    w = cfg.window

    for i in range(1, n):
        lo = max(1, i - w)
        y, x = r[lo:i], m[lo:i]
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < cfg.min_obs:
            continue
        # (re)select the sector on this past window only
        # Selection runs on a fixed cadence, also when the last one found no sector: "none fits" is a
        # result to keep until the next scheduled check, not a reason to search again every bar.
        if sectors and i - last_sel >= cfg.reselect_every:
            best, best_c = None, -np.inf
            e = y[ok] - _beta(y[ok], x[ok]) * x[ok]
            for name, s_all in sectors.items():
                s = s_all[lo:i]
                ok2 = ok & np.isfinite(s)
                if ok2.sum() < cfg.min_obs:
                    continue
                s_perp = s[ok2] - _beta(s[ok2], x[ok2]) * x[ok2]
                e2 = y[ok2] - _beta(y[ok2], x[ok2]) * x[ok2]
                if s_perp.std() == 0 or e2.std() == 0:
                    continue
                c = float(np.corrcoef(e2, s_perp)[0, 1])
                if c > best_c:
                    best, best_c = name, c
            del e
            # An automatically chosen sector must fit clearly (sector_min_corr), even when only one
            # candidate loaded; only an explicitly configured sector is used regardless of its fit.
            if best is not None and (sector_reason == "configured" or best_c >= max(cfg.sector_min_corr, 1e-12)):
                chosen, corr_val, weak, weak_c = best, best_c, None, np.nan
            else:
                chosen, corr_val = None, np.nan
                weak, weak_c = (best, best_c) if best is not None and np.isfinite(best_c) else (None, np.nan)
            last_sel = i

        cols = [np.ones(int(ok.sum())), x[ok]]
        s_beta = 0.0
        mask = ok
        if chosen is not None:
            s = sectors[chosen][lo:i]
            mask = ok & np.isfinite(s)
            if mask.sum() >= cfg.min_obs:
                s_beta = _beta(s[mask], x[mask])
                cols = [np.ones(int(mask.sum())), x[mask], s[mask] - s_beta * x[mask]]
            else:
                mask = ok
        X = np.column_stack(cols)
        yy = y[mask]
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        fitted = X @ coef
        ss_res = float(((yy - fitted) ** 2).sum())
        ss_tot = float(((yy - yy.mean()) ** 2).sum())
        beta_m[i] = coef[1]
        beta_s[i] = coef[2] if len(coef) > 2 else np.nan
        r2[i] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rstd[i] = float(np.std(yy - X[:, 1:] @ coef[1:], ddof=1))  # spread of residual incl. alpha
        nobs[i] = mask.sum()
        chosen_by_bar[i] = chosen if len(coef) > 2 else None
        scorr[i] = corr_val if len(coef) > 2 else np.nan
        if len(coef) <= 2 and weak is not None:
            rejected_by_bar[i], rcorr[i] = weak, weak_c
        # out-of-sample residual for bar i, with betas estimated strictly before it
        if np.isfinite(r[i]) and np.isfinite(m[i]):
            implied = coef[1] * m[i]
            if len(coef) > 2:
                si = sectors[chosen][i]
                if not np.isfinite(si):
                    continue
                implied += coef[2] * (si - s_beta * m[i])
            resid[i] = r[i] - implied

    return RelativeSeries(idx, market_symbol, beta_m, beta_s, r2, resid, rstd, nobs, chosen_by_bar, scorr,
                          sector_reason, periods_per_year, rejected_by_bar, rcorr)


@dataclass(frozen=True)
class RelativeStrength:
    """Relative-strength reading at one bar."""

    market: str
    sector: str | None
    sector_note: str
    beta_market: float
    beta_sector: float | None
    r2: float
    resid_1: float  # simple return beyond what market/sector implied, last bar
    resid_5: float | None
    resid_20: float | None
    resid_60: float | None
    z_20: float | None
    idio_vol: float  # annualised
    n_obs: int
    resid_path: pd.Series  # cumulative simple residual return (for charts), up to this bar

    def sentence(self, ticker: str) -> str:
        bench = self.market + (f" and {self.sector}" if self.sector else "")
        parts = [f"{self.r2:.0%} of {ticker}'s daily movement is explained by {bench} "
                 f"(beta {self.beta_market:.2f} to {self.market}"
                 + (f", {self.beta_sector:.2f} to {self.sector}" if self.sector and self.beta_sector is not None
                    else "") + ")."]
        if self.resid_20 is not None:
            verb = "better" if self.resid_20 >= 0 else "worse"
            z = f" (z {self.z_20:+.1f})" if self.z_20 is not None else ""
            parts.append(f"Over the last 20 bars it did {abs(self.resid_20):.1%} {verb} than that implied{z}.")
        return " ".join(parts)


def snapshot(rs: RelativeSeries, i: int) -> RelativeStrength | None:
    """Reading at bar ``i`` (uses only bars ``<= i``)."""
    if not np.isfinite(rs.beta_market[i]) or not np.isfinite(rs.resid[i]):
        return None

    def cum(k: int) -> float | None:
        window = rs.resid[max(0, i - k + 1): i + 1]
        if len(window) < k or not np.isfinite(window).all():
            return None
        return float(math.expm1(window.sum()))

    r20 = rs.resid[max(0, i - 19): i + 1]
    z = None
    if len(r20) == 20 and np.isfinite(r20).all() and rs.resid_std[i] > 0:
        z = float(r20.sum() / (rs.resid_std[i] * math.sqrt(20)))
    sector = rs.sector[i]
    if sector is None:
        weak = rs.rejected[i] if i < len(rs.rejected) else None
        if rs.sector_reason != "auto":
            note = rs.sector_reason
        elif weak is not None and rs.rejected_corr is not None and np.isfinite(rs.rejected_corr[i]):
            note = (f"no sector ETF fits clearly (closest: {weak}, correlation {rs.rejected_corr[i]:.2f} after "
                    "removing the market); compared with the market alone")
        else:
            note = "no sector ETF fitted better than the market alone"
    elif rs.sector_reason == "configured":
        note = "configured"
    else:
        note = f"best fit among sector ETFs (correlation {rs.sector_corr[i]:.2f} after removing the market)"
    path_vals = np.nan_to_num(rs.resid[: i + 1], nan=0.0)
    path = pd.Series(np.expm1(np.cumsum(path_vals)), index=rs.index[: i + 1])
    return RelativeStrength(
        market=rs.market,
        sector=sector,
        sector_note=note,
        beta_market=float(rs.beta_market[i]),
        beta_sector=None if sector is None else float(rs.beta_sector[i]),
        r2=float(rs.r2[i]),
        resid_1=float(math.expm1(rs.resid[i])),
        resid_5=cum(5),
        resid_20=cum(20),
        resid_60=cum(60),
        z_20=z,
        idio_vol=float(rs.resid_std[i] * math.sqrt(rs.periods_per_year)),
        n_obs=int(rs.n_obs[i]),
        resid_path=path,
    )

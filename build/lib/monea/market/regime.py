"""Explainable market regime classifier.

Two independent axes are classified and both reported with their reasons:

* **Trend**: ``trending_bullish`` / ``trending_bearish`` / ``ranging``
  - ADX >= ``adx_trending`` and the DI spread, EMA slope and price-vs-EMA agree
    -> trending in that direction.
  - ADX < ``adx_ranging`` -> ranging.
  - Otherwise (transition zone or disagreement) -> ranging, flagged as weak.
* **Volatility**: ``high`` / ``normal`` / ``low`` from the percentile of the
  current ATR% (ATR / close) within its own trailing history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from monea.config import RegimeConfig
from monea.indicators import adx as adx_fn
from monea.indicators import atr as atr_fn
from monea.indicators import ema

TrendRegime = Literal["trending_bullish", "trending_bearish", "ranging", "unknown"]
VolRegime = Literal["high", "normal", "low", "unknown"]


@dataclass
class Regime:
    trend: TrendRegime
    volatility: VolRegime
    adx: float
    atr_pct: float
    atr_percentile: float
    reasons: list[str]

    @property
    def label(self) -> str:
        return f"{self.trend.replace('_', ' ')}, {self.volatility} volatility"


@dataclass
class RegimeInputs:
    """Causal indicator series the classifier reads; computed once per frame."""

    close: pd.Series
    dmi: pd.DataFrame
    trend_ema: pd.Series
    atr: pd.Series
    atr_pct: pd.Series


def regime_inputs(df: pd.DataFrame, cfg: RegimeConfig) -> RegimeInputs:
    atr_ = atr_fn(df, cfg.adx_period)
    return RegimeInputs(
        df["Close"], adx_fn(df, cfg.adx_period), ema(df["Close"], cfg.trend_ema), atr_, atr_ / df["Close"]
    )


def classify_regime(df: pd.DataFrame, cfg: RegimeConfig | None = None, at: int = -1) -> Regime:
    """Classify the regime at bar ``at`` (default: the last bar)."""
    cfg = cfg or RegimeConfig()
    return classify_regime_at(regime_inputs(df, cfg), cfg, at)


def classify_regime_at(inp: RegimeInputs, cfg: RegimeConfig, at: int) -> Regime:
    close, dmi, trend_ema, atr_, atr_pct = inp.close, inp.dmi, inp.trend_ema, inp.atr, inp.atr_pct
    reasons: list[str] = []
    i = at if at >= 0 else len(close) + at
    adx_v = float(dmi["adx"].iloc[i])
    pdi, mdi = float(dmi["plus_di"].iloc[i]), float(dmi["minus_di"].iloc[i])
    e_now = float(trend_ema.iloc[i])
    e_prev = float(trend_ema.iloc[i - cfg.slope_bars]) if i - cfg.slope_bars >= 0 else np.nan
    c = float(close.iloc[i])

    if np.isnan(adx_v) or np.isnan(e_now) or np.isnan(e_prev):
        trend: TrendRegime = "unknown"
        need = max(cfg.trend_ema, 2 * cfg.adx_period) + cfg.slope_bars
        reasons.append(f"Insufficient history for trend regime (need ~{need} bars)")
    else:
        slope = (e_now - e_prev) / float(atr_.iloc[i]) if atr_.iloc[i] > 0 else 0.0
        votes_up = [pdi > mdi, slope > 0, c > e_now]
        votes_dn = [mdi > pdi, slope < 0, c < e_now]
        detail = (
            f"ADX {adx_v:.1f}, +DI {pdi:.1f} / -DI {mdi:.1f}, "
            f"EMA{cfg.trend_ema} slope {slope:+.2f} ATR over {cfg.slope_bars} bars, "
            f"close {'above' if c > e_now else 'below'} EMA{cfg.trend_ema}"
        )
        if adx_v >= cfg.adx_trending and all(votes_up):
            trend = "trending_bullish"
            reasons.append(f"Trending up: {detail}")
        elif adx_v >= cfg.adx_trending and all(votes_dn):
            trend = "trending_bearish"
            reasons.append(f"Trending down: {detail}")
        elif adx_v < cfg.adx_ranging:
            trend = "ranging"
            reasons.append(f"Ranging: ADX below {cfg.adx_ranging} ({detail})")
        else:
            trend = "ranging"
            reasons.append(f"Weak/transitional trend, treated as ranging: {detail}")

    hist = atr_pct.iloc[max(0, i - cfg.vol_lookback + 1) : i + 1].dropna()
    cur = float(atr_pct.iloc[i])
    if len(hist) < 30 or np.isnan(cur):
        vol: VolRegime = "unknown"
        pct = float("nan")
        reasons.append("Insufficient history for volatility regime (need 30+ ATR values)")
    else:
        pct = float((hist <= cur).mean() * 100)
        if pct >= cfg.vol_high_percentile:
            vol = "high"
        elif pct <= cfg.vol_low_percentile:
            vol = "low"
        else:
            vol = "normal"
        reasons.append(
            f"Volatility {vol}: ATR is {cur:.2%} of price, {pct:.0f}th percentile of last {len(hist)} bars"
        )
    return Regime(trend, vol, adx_v, cur, pct, reasons)

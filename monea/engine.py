"""Analysis pipeline: OHLCV frame in, explainable :class:`Analysis` out.

Every computation uses only bars up to and including the last row of ``df``,
so calling :func:`analyze` on ``df.iloc[:k]`` reproduces exactly what would
have been reported at bar ``k - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from monea.analysis.confluence import Evidence, Signal, score_evidence
from monea.analysis.risk import RiskPlan, build_risk_plan
from monea.config import MoneaConfig
from monea.data.validation import ValidationReport
from monea.indicators import adx, atr, bollinger_bands, ema, macd, obv, relative_volume, rsi
from monea.market import (
    Level,
    MarketStructure,
    Regime,
    analyze_structure,
    classify_regime,
    find_levels,
    nearest_levels,
)
from monea.patterns import HarmonicPattern, SwingResult, detect_swings, find_harmonic_patterns

MIN_BARS = 60


@dataclass
class Analysis:
    ticker: str
    interval: str
    as_of: pd.Timestamp
    close: float
    atr: float
    indicators: dict[str, float]
    regime: Regime
    structure: MarketStructure
    swings: SwingResult
    levels: list[Level]
    support: Level | None
    resistance: Level | None
    patterns: list[HarmonicPattern]  # relevant now: active, potential, recently completed
    signal: Signal
    risk: RiskPlan | None
    data_report: ValidationReport | None = None
    warnings: list[str] = field(default_factory=list)


def _last(s: pd.Series) -> float:
    return float(s.iloc[-1]) if len(s) else float("nan")


def _collect_evidence(
    df: pd.DataFrame,
    ind: dict[str, float],
    regime: Regime,
    structure: MarketStructure,
    patterns: list[HarmonicPattern],
) -> list[Evidence]:
    ev: list[Evidence] = []
    c = ind["close"]

    # --- trend ------------------------------------------------------------
    e50, e200 = ind["ema50"], ind["ema200"]
    if not np.isnan(e50) and not np.isnan(e200):
        d = 1 if e50 > e200 else -1
        agrees = (c > e50) == (d > 0)
        ev.append(Evidence("trend", "EMA50 vs EMA200", d, 1.0 if agrees else 0.5,
                           f"EMA50 {e50:.2f} {'>' if d > 0 else '<'} EMA200 {e200:.2f}, close "
                           f"{'confirms' if agrees else 'does not confirm'}"))
    elif not np.isnan(e50):
        d = 1 if c > e50 else -1
        ev.append(Evidence("trend", "Close vs EMA50", d, 0.5,
                           f"close {'above' if d > 0 else 'below'} EMA50 (EMA200 unavailable)"))
    if not np.isnan(ind["adx"]):
        d = int(np.sign(ind["plus_di"] - ind["minus_di"]))
        strength = float(np.clip((ind["adx"] - 15) / 25, 0, 1))
        ev.append(Evidence("trend", "DMI", d, strength,
                           f"+DI {ind['plus_di']:.1f} vs -DI {ind['minus_di']:.1f}, ADX {ind['adx']:.1f}"))

    # --- structure ----------------------------------------------------------
    if structure.swings:
        d = {"bullish": 1, "bearish": -1, "neutral": 0}[structure.trend]
        last = structure.last_event
        strength = 0.5 if last is None else (1.0 if last.kind == "BOS" else 0.7)
        ev.append(Evidence("structure", "Market structure", d, strength, "; ".join(structure.reasons)))

    # --- momentum -----------------------------------------------------------
    if not np.isnan(ind["macd_hist"]):
        d = int(np.sign(ind["macd_hist"]))
        same = np.sign(ind["macd"]) == d
        ev.append(Evidence("momentum", "MACD", d, 1.0 if same else 0.5,
                           f"MACD {ind['macd']:.3f}, signal {ind['macd_signal']:.3f}, "
                           f"histogram {ind['macd_hist']:+.3f}"))
    r = ind["rsi"]
    if not np.isnan(r):
        d = 1 if r > 55 else -1 if r < 45 else 0
        ev.append(Evidence("momentum", "RSI(14)", d, float(min(1.0, abs(r - 50) / 20)),
                           f"RSI {r:.1f}"))

    # --- mean reversion (only meaningful in ranges) -------------------------
    if regime.trend == "ranging" and not np.isnan(r):
        pb = ind["bb_percent_b"]
        if r >= 70 or (not np.isnan(pb) and pb > 1):
            ev.append(Evidence("mean_reversion", "Overbought in range", -1, 0.8,
                               f"RSI {r:.1f}, %B {pb:.2f} in a ranging regime"))
        elif r <= 30 or (not np.isnan(pb) and pb < 0):
            ev.append(Evidence("mean_reversion", "Oversold in range", 1, 0.8,
                               f"RSI {r:.1f}, %B {pb:.2f} in a ranging regime"))

    # --- volume -------------------------------------------------------------
    if df["Volume"].tail(40).sum() > 0 and len(df) > 21:
        price_chg = df["Close"].iloc[-1] - df["Close"].iloc[-21]
        obv_chg = ind["obv_change_20"]
        if price_chg != 0 and obv_chg != 0:
            if np.sign(price_chg) == np.sign(obv_chg):
                ev.append(Evidence("volume", "OBV confirmation", int(np.sign(price_chg)), 0.6,
                                   "OBV and price moved in the same direction over 20 bars"))
            else:
                ev.append(Evidence("volume", "OBV divergence", int(np.sign(obv_chg)), 0.5,
                                   "OBV diverges from price over 20 bars"))
        rv = ind["rvol"]
        if not np.isnan(rv) and rv >= 1.5:
            bar_dir = int(np.sign(df["Close"].iloc[-1] - df["Open"].iloc[-1]))
            if bar_dir:
                ev.append(Evidence("volume", "Relative volume", bar_dir, float(min(1.0, (rv - 1) / 2)),
                                   f"last bar volume {rv:.1f}x its 20-bar average"))

    # --- harmonic -----------------------------------------------------------
    for p in patterns:
        if p.status not in ("active", "completed"):
            continue
        d = 1 if p.direction == "bullish" else -1
        ev.append(Evidence("harmonic", p.label, d, p.quality / 100,
                           f"{p.status} {p.label}, quality {p.quality:.0f}, "
                           f"PRZ {p.prz.low:.2f}-{p.prz.high:.2f}"))
    return ev


def analyze(
    df: pd.DataFrame,
    config: MoneaConfig | None = None,
    ticker: str = "",
    data_report: ValidationReport | None = None,
) -> Analysis:
    cfg = config or MoneaConfig()
    if len(df) < MIN_BARS:
        raise ValueError(f"Need at least {MIN_BARS} bars, got {len(df)}")
    warnings: list[str] = []
    close = df["Close"]
    last_bar = len(df) - 1

    atr_s = atr(df, cfg.risk.atr_period)
    dmi = adx(df, cfg.regime.adx_period)
    m = macd(close)
    bb = bollinger_bands(close)
    obv_s = obv(df)
    ind = {
        "close": _last(close),
        "ema20": _last(ema(close, 20)),
        "ema50": _last(ema(close, 50)),
        "ema200": _last(ema(close, 200)),
        "rsi": _last(rsi(close)),
        "macd": _last(m["macd"]),
        "macd_signal": _last(m["signal"]),
        "macd_hist": _last(m["histogram"]),
        "atr": _last(atr_s),
        "adx": _last(dmi["adx"]),
        "plus_di": _last(dmi["plus_di"]),
        "minus_di": _last(dmi["minus_di"]),
        "bb_upper": _last(bb["upper"]),
        "bb_lower": _last(bb["lower"]),
        "bb_percent_b": _last(bb["percent_b"]),
        "obv_change_20": float(obv_s.iloc[-1] - obv_s.iloc[-21]) if len(df) > 21 else float("nan"),
        "rvol": _last(relative_volume(df["Volume"])),
    }
    if np.isnan(ind["ema200"]):
        warnings.append("Fewer than 200 bars: long-term trend evidence is limited")

    swings = detect_swings(df, cfg.swing)
    if len(swings.swings) < 5:
        warnings.append(f"Only {len(swings.swings)} confirmed swings: structure/pattern evidence is thin")
    structure = analyze_structure(df, swings)
    regime = classify_regime(df, cfg.regime)

    cur_atr = ind["atr"]
    tol = cfg.risk.level_tolerance_atr * cur_atr if cur_atr > 0 else 0.0
    levels = find_levels(swings.swings, ind["close"], tol)
    support, resistance = nearest_levels(levels, ind["close"])

    all_patterns = find_harmonic_patterns(swings, last_bar, cfg.harmonic)
    relevant = []
    for p in all_patterns:
        if p.status == "completed":
            if last_bar - p.known_at > cfg.harmonic.recent_bars:
                continue
            # Discard if price has since moved through the invalidation level.
            post = df.iloc[p.points["D"].index :]
            broken = (post["Low"].min() < p.invalidation) if p.direction == "bullish" else (
                post["High"].max() > p.invalidation)
            if broken:
                continue
        relevant.append(p)

    evidence = _collect_evidence(df, ind, regime, structure, relevant)

    def plan(direction: str) -> RiskPlan | None:
        pats = [p for p in relevant if p.direction == direction and p.status != "potential"]
        stop = pats[0].invalidation if pats else None
        return build_risk_plan(direction, ind["close"], cur_atr, levels, cfg.risk, stop)

    plans = {"bullish": plan("bullish"), "bearish": plan("bearish")}
    signal = score_evidence(
        evidence, cfg.scoring, regime.volatility == "high", plans, cfg.risk.min_reward_risk
    )
    risk = plans.get(signal.direction) if signal.direction != "neutral" else None

    return Analysis(
        ticker=ticker,
        interval=cfg.data.interval,
        as_of=df.index[-1],
        close=ind["close"],
        atr=cur_atr,
        indicators=ind,
        regime=regime,
        structure=structure,
        swings=swings,
        levels=levels,
        support=support,
        resistance=resistance,
        patterns=relevant,
        signal=signal,
        risk=risk,
        data_report=data_report,
        warnings=warnings,
    )

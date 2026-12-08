"""Analysis pipeline: OHLCV frame in, explainable :class:`Analysis` out.

Two entry points:

* :func:`analyze` - the report as of the last bar of ``df``.
* :func:`build_context` + :func:`analyze_at` - compute every causal series once,
  then read the report as it would have stood at any bar ``i``. The backtester
  uses this; ``analyze_at(build_context(df), i)`` is verified by the test suite
  to equal ``analyze(df.iloc[:i + 1])``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from monea.analysis.confluence import Evidence, Signal, score_evidence
from monea.analysis.risk import RiskPlan, build_risk_plan
from monea.config import MoneaConfig
from monea.data.validation import ValidationReport
from monea.exceptions import InsufficientDataError
from monea.indicators import adx, atr, bollinger_bands, ema, macd, obv, relative_volume, rsi, sma
from monea.market import (
    Level,
    MarketStructure,
    Regime,
    RegimeInputs,
    StructureEvent,
    classify_regime_at,
    detect_structure_events,
    find_levels,
    nearest_levels,
    regime_inputs,
    structure_snapshot,
)
from monea.market.relative import RelativeSeries, RelativeStrength, benchmarks_for, compute_relative, snapshot
from monea.patterns import HarmonicPattern, SwingResult, detect_swings
from monea.patterns.harmonic import scan_completed, scan_forming

log = logging.getLogger(__name__)

MIN_BARS = 60
MA_CROSS_LOOKBACK = 10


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
    relative: RelativeStrength | None = None  # Phase 8.1
    relative_note: str | None = None  # why relative strength is missing, if it is
    history: str | None = None  # Phase 8.3: what followed similar scores in the past (see services.attach_history)
    history_note: str | None = None  # why the historical record is not shown, if a calibration exists


@dataclass
class AnalysisContext:
    """Causal series computed once for a frame; read at any bar with :func:`analyze_at`."""

    df: pd.DataFrame
    cfg: MoneaConfig
    series: pd.DataFrame  # indicator values per bar
    swings: SwingResult
    events: list[StructureEvent]
    regime: RegimeInputs
    relative: RelativeSeries | None = None
    relative_note: str | None = None
    _completed: list[HarmonicPattern] | None = field(default=None, repr=False)

    def completed_patterns(self) -> list[HarmonicPattern]:
        """Every completed pattern over the whole frame, scanned once.

        Confirmed swings form a prefix that only grows, so the patterns knowable at bar ``i``
        are exactly those whose D was confirmed by ``i`` (``known_at <= i``). Filtering this
        list is equivalent to rescanning the swings known at ``i``, without the quadratic cost.
        """
        if self._completed is None:
            self._completed = scan_completed(self.swings.swings, self.cfg.harmonic)
        return self._completed


def _relative_context(
    df: pd.DataFrame, cfg: MoneaConfig, ticker: str, benchmarks: dict[str, pd.Series] | None
) -> tuple[RelativeSeries | None, str | None]:
    if not cfg.relative.enabled:
        return None, "relative strength is turned off"
    if not ticker:
        return None, None
    plan = benchmarks_for(ticker, cfg.relative)
    if plan.market is None:
        return None, f"not computed: {plan.sector_reason}"
    if benchmarks is None:
        return None, None
    market = benchmarks.get(plan.market)
    if market is None or market.empty:
        return None, f"market benchmark {plan.market} unavailable"
    sectors = {s: benchmarks[s] for s in plan.sectors if s in benchmarks and not benchmarks[s].empty}
    from monea.backtesting.metrics import periods_per_year

    rs = compute_relative(df["Close"], market, sectors, cfg.relative, plan.market,
                          plan.sector_reason if not (plan.sectors and not sectors) else "sector ETFs unavailable",
                          periods_per_year(df.index))
    return rs, None


def build_context(
    df: pd.DataFrame,
    config: MoneaConfig | None = None,
    ticker: str = "",
    benchmarks: dict[str, pd.Series] | None = None,
) -> AnalysisContext:
    """Compute every causal series once. ``benchmarks`` maps symbols (e.g. SPY, XLK) to close prices."""
    cfg = config or MoneaConfig()
    close = df["Close"]
    m = macd(close)
    bb = bollinger_bands(close)
    dmi = adx(df, cfg.regime.adx_period)
    obv_s = obv(df)
    sma50, sma200 = sma(close, 50), sma(close, 200)
    above = (sma50 > sma200).astype(float).where(sma50.notna() & sma200.notna())
    series = pd.DataFrame(
        {
            "close": close,
            "ema20": ema(close, 20),
            "ema50": ema(close, 50),
            "ema200": ema(close, 200),
            "rsi": rsi(close),
            "macd": m["macd"],
            "macd_signal": m["signal"],
            "macd_hist": m["histogram"],
            "atr": atr(df, cfg.risk.atr_period),
            "adx": dmi["adx"],
            "plus_di": dmi["plus_di"],
            "minus_di": dmi["minus_di"],
            "bb_upper": bb["upper"],
            "bb_lower": bb["lower"],
            "bb_percent_b": bb["percent_b"],
            "obv": obv_s,
            "obv_change_20": obv_s - obv_s.shift(20),
            "rvol": relative_volume(df["Volume"]),
            "sma_cross": above.diff(),  # +1 golden cross, -1 death cross on that bar
        },
        index=df.index,
    )
    swings = detect_swings(df, cfg.swing)
    rel, rel_note = _relative_context(df, cfg, ticker, benchmarks)
    return AnalysisContext(
        df, cfg, series, swings, detect_structure_events(df, swings), regime_inputs(df, cfg.regime),
        rel, rel_note,
    )


def _bars_since_cross(cross: pd.Series, i: int, lookback: int) -> tuple[int, int] | None:
    window = cross.iloc[max(0, i - lookback + 1) : i + 1].to_numpy()
    hits = np.flatnonzero(np.nan_to_num(window) != 0)
    if not len(hits):
        return None
    j = hits[-1]
    return int(np.sign(window[j])), len(window) - 1 - j


def _collect_evidence(
    df: pd.DataFrame,
    ind: dict[str, float],
    regime: Regime,
    structure: MarketStructure,
    patterns: list[HarmonicPattern],
    relative: RelativeStrength | None = None,
    z_threshold: float = 1.0,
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

    cross = ind.get("sma_cross_recent")
    if cross is not None:
        d, ago = cross
        ev.append(Evidence("trend", "SMA50/200 crossover", d, 0.7,
                           f"{'golden' if d > 0 else 'death'} cross {ago} bars ago"))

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

    # --- relative strength (weight 0 until calibrated) ----------------------
    if relative is not None and relative.resid_20 is not None and relative.z_20 is not None:
        z = relative.z_20
        d = int(np.sign(relative.resid_20)) if abs(z) >= z_threshold else 0
        ev.append(Evidence("relative", "Relative strength vs market", d, float(min(1.0, abs(z) / 2)),
                           f"20-bar return {relative.resid_20:+.1%} beyond what {relative.market}"
                           + (f" and {relative.sector}" if relative.sector else "")
                           + f" implied (z {z:+.1f})"))
    return ev


def analyze(
    df: pd.DataFrame,
    config: MoneaConfig | None = None,
    ticker: str = "",
    data_report: ValidationReport | None = None,
    benchmarks: dict[str, pd.Series] | None = None,
) -> Analysis:
    """Analyse ``df`` as of its last bar. Pass ``benchmarks`` (symbol -> close) for relative strength."""
    if len(df) < MIN_BARS:
        raise InsufficientDataError(f"Need at least {MIN_BARS} bars, got {len(df)}")
    ctx = build_context(df, config, ticker, benchmarks)
    return analyze_at(ctx, len(df) - 1, ticker=ticker, data_report=data_report)


def analyze_at(
    ctx: AnalysisContext,
    i: int,
    ticker: str = "",
    data_report: ValidationReport | None = None,
) -> Analysis:
    """The analysis exactly as it would have been produced at the close of bar ``i``."""
    cfg = ctx.cfg
    if i < 0:
        i += len(ctx.df)
    if i + 1 < MIN_BARS:
        raise InsufficientDataError(f"Need at least {MIN_BARS} bars, got {i + 1}")
    view = ctx.df.iloc[: i + 1]
    warnings: list[str] = []
    row = ctx.series.iloc[i]
    ind = {k: float(row[k]) for k in ctx.series.columns if k not in ("obv", "sma_cross")}
    if i < 20:
        ind["obv_change_20"] = float("nan")
    ind["sma_cross_recent"] = _bars_since_cross(ctx.series["sma_cross"], i, MA_CROSS_LOOKBACK)
    if np.isnan(ind["ema200"]):
        warnings.append("Fewer than 200 bars: long-term trend evidence is limited")

    swings = ctx.swings.at(i)
    if len(swings.swings) < 5:
        warnings.append(f"Only {len(swings.swings)} confirmed swings: structure/pattern evidence is thin")
    structure = structure_snapshot(swings.swings, [e for e in ctx.events if e.bar <= i])
    regime = classify_regime_at(ctx.regime, cfg.regime, i)

    cur_atr = ind["atr"]
    tol = cfg.risk.level_tolerance_atr * cur_atr if cur_atr > 0 else 0.0
    recent = [s for s in swings.swings if i - s.index <= cfg.risk.level_lookback_bars]
    levels = find_levels(recent, ind["close"], tol)
    support, resistance = nearest_levels(levels, ind["close"])

    recent_done = [p for p in ctx.completed_patterns()
              if p.known_at <= i and i - p.known_at <= cfg.harmonic.recent_bars]
    found = sorted(recent_done + scan_forming(swings, i, cfg.harmonic), key=lambda p: (-p.known_at, -p.quality))
    relevant = []
    for p in found:
        if p.status == "completed":
            if i - p.known_at > cfg.harmonic.recent_bars:
                continue
            # Discard if price has since moved through the invalidation level.
            post = view.iloc[p.points["D"].index :]
            broken = (post["Low"].min() < p.invalidation) if p.direction == "bullish" else (
                post["High"].max() > p.invalidation)
            if broken:
                continue
        relevant.append(p)

    relative = snapshot(ctx.relative, i) if ctx.relative is not None else None
    relative_note = ctx.relative_note
    if ctx.relative is not None and relative is None:
        relative_note = f"not enough overlapping history with {ctx.relative.market} yet"
    evidence = _collect_evidence(view, ind, regime, structure, relevant, relative, cfg.relative.z_threshold)

    def plan(direction: str) -> RiskPlan | None:
        pats = [p for p in relevant if p.direction == direction and p.status != "potential"]
        stop = pats[0].invalidation if pats else None
        return build_risk_plan(direction, ind["close"], cur_atr, levels, cfg.risk, stop)

    plans = {"bullish": plan("bullish"), "bearish": plan("bearish")}
    signal = score_evidence(
        evidence, cfg.scoring, regime.volatility == "high", plans, cfg.risk.min_reward_risk
    )
    risk = plans.get(signal.direction) if signal.direction != "neutral" else None
    ind.pop("sma_cross_recent")

    return Analysis(
        ticker=ticker,
        interval=cfg.data.interval,
        as_of=view.index[-1],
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
        relative=relative,
        relative_note=relative_note,
    )

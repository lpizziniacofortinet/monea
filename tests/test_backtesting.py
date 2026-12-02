"""Backtest correctness with hand-computed expectations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monea.backtesting import (
    ConfluenceStrategy,
    HarmonicStrategy,
    Order,
    chronological_split,
    compute_metrics,
    lookahead_check,
    make_factory,
    max_drawdown,
    monte_carlo,
    optimize,
    periods_per_year,
    run_backtest,
    stats_by,
    train_validate_test,
    walk_forward,
)
from monea.backtesting.engine import Trade
from monea.config import BacktestConfig, MoneaConfig
from monea.exceptions import BacktestError

FREE = BacktestConfig(commission_bps=0, slippage_bps=0, sizing="fixed_fraction", fraction=1.0,
                      max_holding_bars=0, exit_on_opposite=False)


class Scripted:
    """Emits pre-defined orders at given bars."""

    name = "scripted"

    def __init__(self, orders: dict[int, Order]):
        self.orders = orders

    def prepare(self, df):
        pass

    def signal(self, i):
        return self.orders.get(i)


def bars(rows):
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], dtype=float)
    df["Volume"] = 1000.0
    df.index = pd.date_range("2024-01-01", periods=len(df), freq="D")
    return df


FLAT = [100, 101, 99, 100]


def test_long_hits_target_exact_pnl():
    df = bars([FLAT, FLAT, FLAT, [100, 104, 98, 103], [103, 111, 102, 108], FLAT])
    res = run_backtest(df, Scripted({2: Order("long", 95, 110)}), FREE)
    (t,) = res.trades
    assert (t.signal_bar, t.entry_bar, t.exit_bar) == (2, 3, 4)  # fills next open, never same bar
    assert t.entry_price == 100 and t.exit_price == 110 and t.exit_reason == "target"
    assert t.qty == pytest.approx(1000)
    assert t.pnl == pytest.approx(10_000)
    assert res.metrics["total_return"] == pytest.approx(0.10)
    assert res.equity.iloc[3] == pytest.approx(100_000 + 3 * 1000)  # marked at close 103


def test_costs_and_slippage():
    cfg = BacktestConfig(commission_bps=10, slippage_bps=10, sizing="fixed_fraction", fraction=1.0,
                         max_holding_bars=0, exit_on_opposite=False)
    df = bars([FLAT, FLAT, FLAT, [100, 104, 98, 103], [103, 111, 102, 108], FLAT])
    (t,) = run_backtest(df, Scripted({2: Order("long", 95, 110)}), cfg).trades
    fill_in, fill_out = 100 * 1.001, 110 * 0.999
    qty = 100_000 / fill_in
    fees = qty * fill_in * 0.001 + qty * fill_out * 0.001
    assert t.entry_price == pytest.approx(fill_in) and t.exit_price == pytest.approx(fill_out)
    assert t.pnl == pytest.approx(qty * (fill_out - fill_in) - fees)
    assert t.commission == pytest.approx(fees)


def test_stop_assumed_first_when_both_hit():
    df = bars([FLAT, FLAT, FLAT, [100, 112, 94, 100], FLAT])
    (t,) = run_backtest(df, Scripted({2: Order("long", 95, 110)}), FREE).trades
    assert t.exit_reason == "stop" and t.exit_price == 95


def test_gap_through_stop_fills_at_open():
    df = bars([FLAT, FLAT, FLAT, FLAT, [90, 91, 88, 89], FLAT])
    (t,) = run_backtest(df, Scripted({2: Order("long", 95, 110)}), FREE).trades
    assert t.exit_reason == "stop_gap" and t.exit_price == 90


def test_short_mirror():
    df = bars([FLAT, FLAT, FLAT, FLAT, [99, 100, 89, 90], FLAT])
    (t,) = run_backtest(df, Scripted({2: Order("short", 105, 90)}), FREE).trades
    assert t.exit_reason == "target" and t.pnl == pytest.approx(1000 * 10)
    cfg = BacktestConfig(**{**FREE.__dict__, "allow_short": False})
    assert run_backtest(df, Scripted({2: Order("short", 105, 90)}), cfg).trades == []


def test_risk_based_sizing_and_leverage_cap():
    cfg = BacktestConfig(**{**FREE.__dict__, "sizing": "risk", "risk_per_trade": 0.01})
    df = bars([FLAT, FLAT, FLAT, [100, 101, 94, 96], FLAT])
    (t,) = run_backtest(df, Scripted({2: Order("long", 95, 110)}), cfg).trades
    assert t.qty == pytest.approx(1000 / 5)  # 1% of 100k over a 5-point stop
    assert t.pnl == pytest.approx(-1000)  # loses exactly the risk budget
    assert t.r_multiple == pytest.approx(-1.0)
    (t,) = run_backtest(df, Scripted({2: Order("long", 99.9, 110)}), cfg).trades
    assert t.qty == pytest.approx(1000)  # capped at 1x notional


def test_time_exit_end_of_window_and_last_bar_signal():
    cfg = BacktestConfig(**{**FREE.__dict__, "max_holding_bars": 2})
    df = bars([FLAT] * 8)
    res = run_backtest(df, Scripted({1: Order("long"), 7: Order("long")}), cfg)
    (t,) = res.trades
    assert (t.entry_bar, t.exit_bar, t.exit_reason) == (2, 3, "time")
    res = run_backtest(df, Scripted({4: Order("long")}), FREE)
    assert res.trades[0].exit_reason == "end_of_window" and res.trades[0].exit_bar == 7


def test_opposite_signal_exits_and_reverses_at_next_open():
    cfg = BacktestConfig(**{**FREE.__dict__, "exit_on_opposite": True})
    df = bars([FLAT, FLAT, [100, 101, 99, 100], [102, 103, 101, 102], [104, 105, 103, 104], FLAT])
    res = run_backtest(df, Scripted({1: Order("long"), 3: Order("short")}), cfg)
    a, b = res.trades[:2]
    assert (a.direction, a.exit_bar, a.exit_price, a.exit_reason) == ("long", 4, 104, "signal_exit")
    assert (b.direction, b.entry_bar, b.entry_price) == ("short", 4, 104)


def test_entry_skipped_when_open_beyond_stop():
    df = bars([FLAT, FLAT, FLAT, [94, 96, 93, 95], FLAT])
    res = run_backtest(df, Scripted({2: Order("long", 95, 110)}), FREE)
    assert res.trades == [] and len(res.skipped) == 1


def test_window_respected_and_invalid_window():
    df = bars([FLAT] * 10)
    res = run_backtest(df, Scripted({1: Order("long"), 5: Order("long")}), FREE, start=4, end=9)
    assert [t.entry_bar for t in res.trades] == [6]
    assert len(res.equity) == 5
    with pytest.raises(BacktestError):
        run_backtest(df, Scripted({}), FREE, start=5, end=3)


def test_metrics_by_hand():
    eq = pd.Series([120.0, 90.0, 135.0], index=pd.date_range("2024-01-01", periods=3))
    m = compute_metrics(eq, [], 2, 252, 100.0)
    assert m["total_return"] == pytest.approx(0.35)
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["exposure"] == pytest.approx(2 / 3)
    rets = np.array([0.2, -0.25, 0.5])
    assert m["sharpe"] == pytest.approx(rets.mean() / rets.std(ddof=1) * np.sqrt(252))
    assert m["sortino"] == pytest.approx(rets.mean() / np.sqrt(np.mean(np.minimum(rets, 0) ** 2)) * np.sqrt(252))
    assert m["annualized_return"] == pytest.approx(1.35 ** (252 / 3) - 1)
    flat = compute_metrics(pd.Series([100.0] * 5), [], 0, 252, 100.0)
    assert flat["sharpe"] is None and flat["sortino"] is None and flat["trades"] == 0
    assert max_drawdown(pd.Series([1.0, 2.0, 3.0])) == 0


def _trade(pnl, tag="x"):
    t = Trade("long", 0, 1, pd.Timestamp("2024-01-01"), 100, 1, 90, None, tag, None, 1000)
    t.pnl, t.exit_bar = pnl, 3
    return t


def test_trade_stats_profit_factor_and_grouping():
    trades = [_trade(30, "a"), _trade(-10, "a"), _trade(20, "b")]
    m = compute_metrics(pd.Series([1000.0, 1040.0]), trades, 1, 252, 1000.0)
    assert m["profit_factor"] == pytest.approx(5.0)
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["avg_trade_return"] == pytest.approx(40 / 3 / 1000)
    by = stats_by(trades, lambda t: t.tag)
    assert by["a"]["trades"] == 2 and by["b"]["profit_factor"] is None  # no losses: undefined


@pytest.mark.parametrize("freq, expected", [("D", 252), ("W", 52)])
def test_periods_per_year(freq, expected):
    assert periods_per_year(pd.date_range("2024-01-01", periods=50, freq=freq)) == expected


def test_periods_per_year_intraday():
    days = pd.bdate_range("2024-01-01", periods=10)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9 + h) for d in days for h in range(7)])
    assert periods_per_year(idx) == 252 * 7


def test_monte_carlo_deterministic_and_ordered():
    trades = [_trade(p) for p in (50, -20, 30, -10, 40)]
    a, b = monte_carlo(trades, 500, seed=1), monte_carlo(trades, 500, seed=1)
    assert a == b
    v = list(a.total_return.values())
    assert v == sorted(v)
    assert 0 <= a.prob_loss <= 1
    assert a.observed_total_return == pytest.approx(np.prod([1.05, 0.98, 1.03, 0.99, 1.04]) - 1)
    with pytest.raises(BacktestError):
        monte_carlo([])


class Recorder:
    """Records which bars it is asked about; enters long every 10 bars."""

    name = "recorder"
    seen: list[int] = []

    def __init__(self, params):
        self.params = params

    def prepare(self, df):
        pass

    def signal(self, i):
        Recorder.seen.append(i)
        return Order("long") if i % 10 == 0 else None


def test_optimization_only_sees_training_window(random_walk_df):
    Recorder.seen = []
    optimize(random_walk_df, Recorder, {"p": [1, 2]}, 100, 200, FREE)
    assert min(Recorder.seen) >= 100 and max(Recorder.seen) < 200


def test_walk_forward_windows(random_walk_df):
    Recorder.seen = []
    cfg = BacktestConfig(**{**FREE.__dict__, "min_trades": 1})
    wf = walk_forward(random_walk_df, Recorder, {"p": [1, 2]}, cfg, train_bars=150, test_bars=60)
    assert len(wf.folds) >= 3
    for f in wf.folds:
        assert f.train[1] == f.test[0]  # test strictly after train
    for a, b in zip(wf.folds, wf.folds[1:], strict=False):
        assert a.test[1] == b.test[0]  # contiguous, non-overlapping OOS
    assert len(wf.equity) == sum(f.test[1] - f.test[0] for f in wf.folds)
    anchored = walk_forward(random_walk_df, Recorder, {"p": [1]}, cfg, 150, 60, anchored=True)
    assert all(f.train[0] == anchored.folds[0].train[0] for f in anchored.folds)
    with pytest.raises(BacktestError):
        walk_forward(random_walk_df.iloc[:200], Recorder, {"p": [1]}, cfg, 150, 60)


def test_split_windows_are_disjoint(random_walk_df):
    w = chronological_split(len(random_walk_df), BacktestConfig())
    assert w["train"][1] == w["validation"][0] and w["validation"][1] == w["test"][0]
    assert w["test"][1] == len(random_walk_df)
    cfg = BacktestConfig(**{**FREE.__dict__, "min_trades": 1})
    rep = train_validate_test(random_walk_df, Recorder, {"p": [1, 2, 3]}, cfg)
    assert set(rep.results) == {"train", "validation", "test"}
    assert rep.results["test"].start == w["test"][0]


class Peeker:
    """Deliberately cheats: decides using the next bar's close."""

    name = "peeker"

    def prepare(self, df):
        self.c = df["Close"].to_numpy()

    def signal(self, i):
        return Order("long") if i + 1 < len(self.c) and self.c[i + 1] > self.c[i] else None


def test_lookahead_check_catches_cheater_and_passes_builtins(random_walk_df):
    probes = [120, 200, 310, 450]
    assert lookahead_check(Peeker, random_walk_df, probes) != []
    cfg = MoneaConfig()
    assert lookahead_check(lambda: ConfluenceStrategy(min_score=10, min_reward_risk=0.5),
                           random_walk_df, probes) == []
    assert lookahead_check(lambda: HarmonicStrategy(cfg, min_quality=0), random_walk_df, probes) == []


def test_future_perturbation_does_not_change_past_trades(random_walk_df):
    """Rewriting prices after bar k must not alter any trade closed before k."""
    k = 380
    alt = random_walk_df.copy()
    alt.iloc[k:, :4] *= 1.25
    f = make_factory("confluence", MoneaConfig())
    params = {"min_score": 10.0, "min_reward_risk": 0.5}
    a = run_backtest(random_walk_df, f(params), FREE).trades
    b = run_backtest(alt, make_factory("confluence", MoneaConfig())(params), FREE).trades
    before = [t for t in a if t.exit_bar < k]
    assert before, "test needs some trades before k"
    assert [(t.entry_bar, t.exit_bar, t.pnl) for t in before] == [
        (t.entry_bar, t.exit_bar, t.pnl) for t in b if t.exit_bar < k]


def test_harmonic_strategy_trades_textbook_pattern():
    from tests.conftest import ideal_xabcd, ohlcv_from_close, path_from_waypoints

    lead = list(np.linspace(140, 130, 6))
    pts = ideal_xabcd(0.618, 0.786, 1.45)  # bullish Gartley, D = 121.4
    df = ohlcv_from_close(np.concatenate([lead, path_from_waypoints([130, *pts, 175, 170], 12)]))
    s = HarmonicStrategy(MoneaConfig(swing=MoneaConfig().swing.__class__(method="percent", percent=0.05)),
                         min_quality=50)
    res = run_backtest(df, s, FREE)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.tag == "Bullish Gartley" and t.direction == "long"
    assert t.stop == pytest.approx(pts[0])  # invalidation at X
    assert t.target == pytest.approx(pts[4] + 0.618 * (pts[1] - pts[4]))
    assert t.exit_reason == "target" and t.pnl > 0


def test_walk_forward_sits_out_when_training_fails(random_walk_df):
    cfg = BacktestConfig(**{**FREE.__dict__, "min_trades": 1, "min_train_objective": 1e9})
    wf = walk_forward(random_walk_df, Recorder, {"p": [1]}, cfg, train_bars=150, test_bars=60)
    assert all(f.sat_out for f in wf.folds) and wf.trades == []
    assert wf.param_stability == {"(sat out)": len(wf.folds)}


@pytest.mark.parametrize("drift, side", [(0.003, "long"), (-0.003, "short")])
def test_confluence_captures_a_known_edge(drift, side):
    """Sanity: in a strongly trending synthetic market, trades align with the trend and profit."""
    from tests.conftest import ohlcv_from_close

    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, 1200)))
    df = ohlcv_from_close(c, volume=1e6)
    sp = np.abs(rng.normal(0, 0.005, 1200)) * c
    df["High"] += sp
    df["Low"] -= sp
    cfg = MoneaConfig()
    r = run_backtest(df, make_factory("confluence", cfg)({}), cfg.backtest)
    assert r.metrics["trades"] >= 10
    assert sum(t.direction == side for t in r.trades) / len(r.trades) > 0.9
    assert r.metrics["profit_factor"] > 2 and r.metrics["total_return"] > 0.1


def test_exposure_counts_exit_bar():
    df = bars([FLAT, FLAT, FLAT, [100, 111, 99, 105], FLAT, FLAT])
    res = run_backtest(df, Scripted({2: Order("long", 95, 110)}), FREE)
    (t,) = res.trades
    assert t.bars_held == 1 and t.exit_reason == "target"  # entered and exited on bar 3
    assert res.metrics["exposure"] == pytest.approx(1 / 6)
    res = run_backtest(df, Scripted({1: Order("long")}), BacktestConfig(**{**FREE.__dict__, "max_holding_bars": 2}))
    assert res.metrics["exposure"] == pytest.approx(res.trades[0].bars_held / 6)


def test_confluence_strategy_applies_high_volatility_penalty():
    from monea.backtesting.strategies import BarSignal

    class Fixed:
        config = MoneaConfig()

        def __init__(self, sig):
            self.sig = sig

        def prepare(self, df):
            pass

        def at(self, i):
            return self.sig

    base = dict(direction="bullish", score=40.0, coverage=1.0, supporting=4, stop=95.0, target=110.0,
                reward_risk=2.0)
    calm = ConfluenceStrategy(Fixed(BarSignal(**base)), min_score=35)
    wild = ConfluenceStrategy(Fixed(BarSignal(**base, high_volatility=True)), min_score=35)
    assert calm.signal(100) is not None
    assert wild.signal(100) is None  # 40 < 35 + 10 penalty
    hot = ConfluenceStrategy(Fixed(BarSignal(**{**base, "score": 46.0}, high_volatility=True)), min_score=35)
    assert hot.signal(100) is not None

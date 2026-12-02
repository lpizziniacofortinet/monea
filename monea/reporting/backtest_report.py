"""Text and JSON rendering of backtest, walk-forward and Monte Carlo results."""

from __future__ import annotations

import math
from typing import Any

from monea.backtesting.engine import BacktestResult, Trade
from monea.backtesting.metrics import stats_by
from monea.backtesting.validation import MonteCarloReport, SplitReport, WalkForwardReport

CAVEAT = (
    "Past performance on historical data does not predict future results. Costs, slippage and "
    "fills are modelled conservatively but simply; treat results as research, not expectations."
)


def _f(v: Any, pct: bool = False, digits: int = 2, signed: bool = True) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if pct:
        return f"{v:{'+' if signed else ''}.{max(digits - 1, 1)}%}"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{digits}f}"


def metrics_lines(m: dict[str, Any], bench: float | None = None) -> list[str]:
    lines = [
        f"Total return       {_f(m['total_return'], True)}"
        + (f"   (buy & hold {_f(bench, True)})" if bench is not None else ""),
        f"Annualized return  {_f(m['annualized_return'], True)}",
        f"Max drawdown       {_f(m['max_drawdown'], True, signed=False)}",
        f"Sharpe / Sortino   {_f(m['sharpe'])} / {_f(m['sortino'])}",
        f"Trades             {m['trades']}   win rate {_f(m['win_rate'], True, signed=False)}   "
        f"profit factor {_f(m['profit_factor'])}",
        f"Avg trade          {_f(m['avg_trade_return'], True, 3)} of equity   avg R {_f(m['avg_r'])}   "
        f"avg bars held {_f(m['avg_bars_held'], digits=1)}",
        f"Exposure           {_f(m['exposure'], True, signed=False)} of {m['bars']} bars",
    ]
    return lines


def group_table(trades: list[Trade], key, title: str) -> list[str]:
    groups = stats_by(trades, key)
    if not groups:
        return []
    out = ["", f"## {title}", f"{'':<24}{'trades':>7}{'win':>8}{'PF':>7}{'avg R':>8}{'avg ret':>10}"]
    for k, s in groups.items():
        out.append(f"{k:<24}{s['trades']:>7}{_f(s['win_rate'], True, signed=False):>8}{_f(s['profit_factor']):>7}"
                   f"{_f(s['avg_r']):>8}{_f(s['avg_trade_return'], True, 3):>10}")
    return out


def backtest_text(res: BacktestResult, df_index, title: str = "") -> str:
    lines = [f"# Backtest: {title or res.strategy}",
             f"Window {df_index[res.start]:%Y-%m-%d} -> {df_index[res.end - 1]:%Y-%m-%d} "
             f"({res.end - res.start} bars)", ""]
    lines += metrics_lines(res.metrics, res.benchmark_return)
    lines += group_table(res.trades, lambda t: t.tag or "all", "By signal / pattern")
    lines += group_table(res.trades, lambda t: t.exit_reason, "By exit reason")
    return "\n".join(lines)


def split_text(rep: SplitReport, df_index) -> str:
    lines = ["# Train / validation / test", f"Chosen parameters: {rep.chosen}", ""]
    for name in ("train", "validation", "test"):
        r = rep.results[name]
        a, b = rep.windows[name]
        tag = "  <- reported out-of-sample result" if name == "test" else ""
        lines += [f"## {name.title()}  {df_index[a]:%Y-%m-%d} -> {df_index[b - 1]:%Y-%m-%d}{tag}"]
        lines += metrics_lines(r.metrics, r.benchmark_return) + [""]
    lines += ["Finalists (train objective -> validation objective):"]
    lines += [f"- {p}: {_f(t)} -> {_f(v)}" for p, t, v in rep.ranking]
    lines += group_table(rep.results["test"].trades, lambda t: t.tag or "all", "Test trades by signal / pattern")
    return "\n".join(lines)


def walk_forward_text(rep: WalkForwardReport, df_index) -> str:
    lines = ["# Walk-forward (out-of-sample segments only)",
             f"{len(rep.folds)} folds, {len(rep.trades)} OOS trades", ""]
    lines += metrics_lines(rep.metrics, rep.benchmark_return)
    lines += ["", "## Folds",
              f"{'test window':<27}{'params':<42}{'train obj':>10}{'OOS ret':>10}{'trades':>8}"]
    for f in rep.folds:
        w = f"{df_index[f.test[0]]:%Y-%m-%d} -> {df_index[f.test[1] - 1]:%Y-%m-%d}"
        p = ", ".join(f"{k}={v}" for k, v in f.params.items()) + (" [sat out]" if f.sat_out else "")
        lines.append(f"{w:<27}{p:<42}{_f(f.train_score):>10}"
                     f"{_f(f.result.metrics['total_return'], True):>10}{f.result.metrics['trades']:>8}")
    lines += ["", "Parameter stability (folds choosing each set; 'sat out' = best in-sample objective "
              "below the minimum, so no trades):"]
    lines += [f"- {k}: {v}" for k, v in rep.param_stability.items()]
    lines += group_table(rep.trades, lambda t: t.tag or "all", "OOS trades by signal / pattern")
    return "\n".join(lines)


def monte_carlo_text(mc: MonteCarloReport) -> str:
    keys = list(mc.total_return)
    head = "".join(f"{k:>9}" for k in keys)
    return "\n".join([
        f"# Monte Carlo ({mc.runs} bootstrap resamples of trade returns)",
        f"{'':<16}{head}",
        f"{'total return':<16}" + "".join(f"{_f(v, True):>9}" for v in mc.total_return.values()),
        f"{'max drawdown':<16}" + "".join(f"{_f(v, True):>9}" for v in mc.max_drawdown.values()),
        f"Observed (closed-trade sequence): return {_f(mc.observed_total_return, True)}, max drawdown "
        f"{_f(mc.observed_max_drawdown, True)}; probability of a loss across resamples "
        f"{mc.prob_loss:.0%}",
        "Drawdowns here are measured trade-to-trade; the equity-curve drawdown above is marked to "
        "market every bar and can be deeper.",
    ])


def _trade_dict(t: Trade) -> dict[str, Any]:
    return {
        "direction": t.direction, "tag": t.tag, "entry_time": str(t.entry_time),
        "entry_price": t.entry_price, "exit_time": str(t.exit_time), "exit_price": t.exit_price,
        "exit_reason": t.exit_reason, "qty": t.qty, "pnl": t.pnl, "return_pct": t.return_pct,
        "r_multiple": t.r_multiple, "bars_held": t.bars_held,
    }


def result_dict(res: BacktestResult) -> dict[str, Any]:
    return {"strategy": res.strategy, "start": res.start, "end": res.end, "metrics": res.metrics,
            "benchmark_return": res.benchmark_return,
            "by_tag": stats_by(res.trades, lambda t: t.tag or "all"),
            "trades": [_trade_dict(t) for t in res.trades]}


def walk_forward_dict(rep: WalkForwardReport) -> dict[str, Any]:
    return {
        "metrics": rep.metrics, "benchmark_return": rep.benchmark_return,
        "param_stability": rep.param_stability,
        "folds": [{"train": f.train, "test": f.test, "params": f.params, "train_score": f.train_score,
                   "sat_out": f.sat_out,
                   "oos_metrics": f.result.metrics} for f in rep.folds],
        "by_tag": stats_by(rep.trades, lambda t: t.tag or "all"),
        "trades": [_trade_dict(t) for t in rep.trades],
    }


def split_dict(rep: SplitReport) -> dict[str, Any]:
    return {"chosen": rep.chosen, "windows": rep.windows,
            "results": {k: result_dict(v) for k, v in rep.results.items()},
            "finalists": [{"params": p, "train": t, "validation": v} for p, t, v in rep.ranking]}


def monte_carlo_dict(mc: MonteCarloReport) -> dict[str, Any]:
    return {"runs": mc.runs, "total_return": mc.total_return, "max_drawdown": mc.max_drawdown,
            "prob_loss": mc.prob_loss, "observed_total_return": mc.observed_total_return,
            "observed_max_drawdown": mc.observed_max_drawdown}

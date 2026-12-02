"""Command-line interface.

    monea TICKER [TICKER ...]            analysis report (default command)
    monea backtest TICKER [TICKER ...]   backtest + out-of-sample validation
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

from monea.config import load_config
from monea.data import SUPPORTED_INTERVALS, load_ohlcv
from monea.engine import analyze
from monea.exceptions import MoneaError
from monea.log import configure_logging
from monea.reporting import to_dict, to_text

log = logging.getLogger("monea.cli")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--period", help="History to download, e.g. 1y, 5y, 6mo (default from config)")
    p.add_argument("--interval", choices=list(SUPPORTED_INTERVALS), help="Bar size")
    p.add_argument("--config", type=Path, help="TOML config file")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    p.add_argument("--plot", type=Path, metavar="DIR", help="Write PNG charts to DIR")
    p.add_argument("--log-level", default="WARNING", help="DEBUG, INFO, WARNING (default), ERROR")
    p.add_argument("--log-json", action="store_true", help="Structured JSON log lines on stderr")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="monea", description="Explainable market analysis")
    p.add_argument("tickers", nargs="*", default=["PANW"], help="Ticker symbols (default: PANW)")
    _common(p)
    return p


def build_backtest_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="monea backtest",
        description="Backtest a strategy with out-of-sample validation. Parameters are always "
                    "chosen on data that is not used to report final performance.",
    )
    p.add_argument("tickers", nargs="+", help="Ticker symbols")
    p.add_argument("--strategy", choices=["confluence", "harmonic"], default="confluence")
    p.add_argument("--mode", choices=["walk-forward", "split", "simple"], default="walk-forward",
                   help="walk-forward (default): rolling optimise/test; split: train/validation/test; "
                        "simple: one run with default parameters (in-sample, no optimisation)")
    p.add_argument("--train-bars", type=int, help="Walk-forward training window (bars)")
    p.add_argument("--test-bars", type=int, help="Walk-forward test window (bars)")
    p.add_argument("--anchored", action="store_true", help="Anchored (expanding) walk-forward")
    p.add_argument("--monte-carlo", type=int, metavar="N", help="Bootstrap N resamples of OOS trades")
    _common(p)
    p.set_defaults(period="5y")
    return p


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    return obj


def _config(args: argparse.Namespace):
    data = {k: v for k, v in (("period", args.period), ("interval", args.interval)) if v}
    return load_config(args.config, **({"data": data} if data else {}))


def run_analysis(args: argparse.Namespace) -> int:
    cfg = _config(args)
    results, exit_code = [], 0
    for ticker in args.tickers:
        try:
            df, report = load_ohlcv(ticker, cfg.data.period, cfg.data.interval)
            a = analyze(df, cfg, ticker=ticker, data_report=report)
        except MoneaError as exc:
            log.error("analysis failed", extra={"ctx": {"ticker": ticker, "error": str(exc)}})
            print(f"[{ticker}] error: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        if args.plot:
            from monea.reporting.plot import plot_analysis

            args.plot.mkdir(parents=True, exist_ok=True)
            if plot_analysis(df, a, args.plot / f"{ticker}_{cfg.data.interval}.png") is None:
                print("matplotlib not installed: skipping plot", file=sys.stderr)
        if args.json:
            results.append(to_dict(a))
        else:
            print(to_text(a))
            print()
    if args.json:
        print(json.dumps(_json_safe(results if len(results) != 1 else results[0]), indent=2, default=str))
    return exit_code


def run_backtest_cmd(args: argparse.Namespace) -> int:
    from monea.backtesting import (
        DEFAULT_GRIDS,
        make_factory,
        monte_carlo,
        run_backtest,
        train_validate_test,
        walk_forward,
    )
    from monea.reporting import backtest_report as br

    cfg = _config(args)
    bt = cfg.backtest
    grid = DEFAULT_GRIDS[args.strategy]
    out: list[dict[str, Any]] = []
    pooled = []
    exit_code = 0
    for ticker in args.tickers:
        try:
            df, _ = load_ohlcv(ticker, cfg.data.period, cfg.data.interval)
            factory = make_factory(args.strategy, cfg)
            entry: dict[str, Any] = {"ticker": ticker, "strategy": args.strategy, "mode": args.mode}
            header = f"=== {ticker} · {cfg.data.interval} · {args.strategy} · {args.mode} ==="
            if args.mode == "simple":
                strat = factory({})
                res = run_backtest(df, strat, bt)
                trades, text = res.trades, br.backtest_text(res, df.index)
                entry["result"] = br.result_dict(res)
                text += "\n\nNote: simple mode is in-sample with default parameters; use walk-forward " \
                        "or split for out-of-sample evidence."
                plot_res = res
            elif args.mode == "split":
                rep = train_validate_test(df, factory, grid, bt)
                trades, text = rep.results["test"].trades, br.split_text(rep, df.index)
                entry["result"] = br.split_dict(rep)
                plot_res = rep.results["test"]
            else:
                rep = walk_forward(df, factory, grid, bt, args.train_bars, args.test_bars, args.anchored)
                trades, text = rep.trades, br.walk_forward_text(rep, df.index)
                entry["result"] = br.walk_forward_dict(rep)
                plot_res = None
                if args.plot:
                    from monea.backtesting.engine import BacktestResult

                    plot_res = BacktestResult("walk-forward OOS", rep.folds[0].test[0], rep.folds[-1].test[1],
                                              rep.equity, rep.trades, rep.metrics, rep.benchmark_return)
            pooled += trades
            if args.monte_carlo and trades:
                mc = monte_carlo(trades, args.monte_carlo, bt.seed)
                text += "\n\n" + br.monte_carlo_text(mc)
                entry["monte_carlo"] = br.monte_carlo_dict(mc)
            elif args.monte_carlo:
                text += "\n\nMonte Carlo skipped: no out-of-sample trades."
        except MoneaError as exc:
            log.error("backtest failed", extra={"ctx": {"ticker": ticker, "error": str(exc)}})
            print(f"[{ticker}] error: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        if args.plot and plot_res is not None:
            from monea.reporting.plot import plot_backtest

            args.plot.mkdir(parents=True, exist_ok=True)
            plot_backtest(df, plot_res, args.plot / f"{ticker}_{args.strategy}_{args.mode}.png",
                          title=f"{ticker} · {args.strategy} · {args.mode} (out-of-sample)"
                          if args.mode != "simple" else "")
        if args.json:
            out.append(entry)
        else:
            print(header, text, "", sep="\n")

    if len(args.tickers) > 1 and pooled and not args.json:
        print("=== Pooled trades across tickers ===")
        print("\n".join(br.group_table(pooled, lambda t: t.tag or "all", "By signal / pattern")[1:]), "\n")
    if args.json:
        print(json.dumps(_json_safe(out if len(out) != 1 else out[0]), indent=2, default=str))
    elif exit_code == 0 or pooled:
        print(br.CAVEAT)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "backtest":
        args = build_backtest_parser().parse_args(argv[1:])
        configure_logging(args.log_level, args.log_json)
        return run_backtest_cmd(args)
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level, args.log_json)
    return run_analysis(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

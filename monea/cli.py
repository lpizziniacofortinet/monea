"""Command-line interface.

    monea TICKER [TICKER ...]            analysis report (default command)
    monea scan TICKER [TICKER ...]       ranked watchlist + interactive HTML dashboard
    monea backtest TICKER [TICKER ...]   backtest + out-of-sample validation
    monea calibrate                      measure what followed each score in the past (Phase 8.3)
    monea journal [score]                forward test: what followed the signals since you started
    monea hypotheses                     test the pre-registered hypotheses (docs/PREREGISTRATION.md)
    monea gui                            local browser GUI for all of the above
    monea cache info|clear               inspect or clear downloaded price data
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

from monea import __version__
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
    p.add_argument("--demo", action="store_true",
                   help="Use invented, deterministic prices instead of downloading (offline demo; not real data)")
    p.add_argument("--no-cache", action="store_true", help="Always download fresh data; don't read or write the cache")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="monea", description="Explainable market analysis")
    p.add_argument("tickers", nargs="*", default=["PANW"], help="Ticker symbols (default: PANW)")
    p.add_argument("-V", "--version", action="version", version=f"monea {__version__}")
    _common(p)
    p.epilog = ("Other commands: 'monea scan --help' (watchlist dashboard), 'monea backtest --help', "
                "'monea gui' (browser interface), 'monea calibrate --help', 'monea cache info|clear'.")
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


def build_scan_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="monea scan",
        description="Analyse a watchlist, print it ranked by confluence score and write an interactive "
                    "HTML dashboard (one self-contained file, works offline).",
    )
    p.add_argument("tickers", nargs="*", help="Ticker symbols")
    p.add_argument("-w", "--watchlist", type=Path, help="Text file with tickers (one per line or comma "
                   "separated; '#' starts a comment)")
    p.add_argument("--html", type=Path, default=Path("monea-watchlist.html"),
                   help="Dashboard file to write (default: monea-watchlist.html)")
    p.add_argument("--no-html", action="store_true", help="Only print the ranked table")
    p.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    p.add_argument("--no-journal", action="store_true",
                   help="Don't add this scan's actionable signals to the forward-test journal")

    p.add_argument("--no-fundamentals", action="store_true",
                   help="Don't fetch the company snapshot (current fundamentals, never part of the score)")
    _common(p)
    return p


def read_watchlist(path: Path) -> list[str]:
    """Tickers from a text file: one per line or comma separated; ``#`` starts a comment."""
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0]
        out += [t.strip().upper() for t in line.replace(";", ",").replace(" ", ",").split(",") if t.strip()]
    return list(dict.fromkeys(out))


def _rank_key(a) -> tuple[int, float]:  # kept for backwards compatibility
    from monea.services import rank_key

    return rank_key(a)


def scan_table(rows: list[tuple[str, Any]]) -> str:
    head = f"{'':<3}{'ticker':<10}{'last':>11}{'score':>8}  {'verdict':<44}{'regime':<30}pattern"
    lines = [head, "-" * len(head)]
    for k, (t, a) in enumerate(rows, 1):
        s = a.signal
        pat = a.patterns[0].label + f" ({a.patterns[0].status})" if a.patterns else ""
        mark = "*" if s.actionable else " "
        lines.append(f"{k:<2}{mark}{t:<10}{a.close:>11.2f}{s.score:>+8.1f}  {s.verdict[:43]:<44}"
                     f"{a.regime.label[:29]:<30}{pat}")
    lines.append("* = actionable (all gates passed). Scores are heuristic agreement measures, not probabilities.")
    return "\n".join(lines)


def run_scan(args: argparse.Namespace) -> int:
    from monea.reporting.html import render_dashboard
    from monea.services import normalize_tickers, scan_tickers

    raw = list(args.tickers)
    if args.watchlist:
        try:
            raw += read_watchlist(args.watchlist)
        except OSError as exc:
            print(f"Can't read watchlist {args.watchlist}: {exc}", file=sys.stderr)
            return 2
    tickers, rejected = normalize_tickers(raw)
    for t in rejected:
        print(f"[{t}] skipped: not a valid ticker symbol", file=sys.stderr)
    if not tickers:
        print("Give at least one ticker, e.g. 'monea scan PANW CRWD FTNT' or '--watchlist my.txt'.",
              file=sys.stderr)
        return 2
    cfg = _config(args)

    def progress(k: int, n: int, t: str) -> None:
        label = f"loading {t}" if k == 0 else f"[{k}/{n}] {t}"
        print(f"\r{label:<40}", end="", file=sys.stderr, flush=True)

    from monea.calibration.store import load_calibration
    from monea.services import snapshot_source

    outcome = scan_tickers(tickers, cfg, _loader(args), progress, load_calibration(cfg, args.demo),
                           # The text table doesn't show snapshots: don't fetch them for a text-only scan.
                           snapshot_source(cfg, args.demo,
                                           args.no_fundamentals or (args.no_html and not args.json)))
    print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
    items, errors = outcome.items, outcome.errors
    if cfg.journal.enabled and not args.no_journal:
        from monea.journal import journal_path, record

        try:
            n = record(items, cfg, cfg.data.interval, journal_path(args.demo))
            if n:
                print(f"Journal: {n} new signal{'s' if n > 1 else ''} logged ('monea journal' to see results)",
                      file=sys.stderr)
        except OSError as exc:
            print(f"Journal not updated: {exc}", file=sys.stderr)
    if args.plot:
        from monea.reporting.plot import plot_analysis

        args.plot.mkdir(parents=True, exist_ok=True)
        for i in items:
            plot_analysis(i.df, i.analysis, args.plot / f"{i.ticker}_{cfg.data.interval}.png")

    if args.json:
        from dataclasses import asdict

        from monea.reporting.html import correlation_payload

        payload: dict[str, Any] = {"ranked": [{**to_dict(i.analysis),
                                               "snapshot": asdict(i.snapshot) if i.snapshot else None}
                                              for i in items], "errors": errors,
                                   "correlation": correlation_payload(outcome.correlation),
                                   "correlation_note": outcome.correlation_note}
        if args.demo:
            payload.update(_DEMO_JSON)
        print(json.dumps(_json_safe(payload),
                         indent=2, default=str))
    else:
        if args.demo:
            print("DEMO MODE: synthetic, invented prices, not real market data.")
        print(scan_table([(i.ticker, i.analysis) for i in items]))
        if outcome.correlation is not None:
            print("\n" + outcome.correlation.sentence())
        elif outcome.correlation_note:
            print("\n" + outcome.correlation_note)
        for t, e in errors.items():
            print(f"[{t}] error: {e}", file=sys.stderr)
    if not args.no_html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_dashboard(items, errors, cfg, demo=args.demo, correlation=outcome.correlation,
                                                  correlation_note=outcome.correlation_note),
                             encoding="utf-8")
        print(f"\nDashboard written to {args.html.resolve()}", file=sys.stderr)
        if args.open:
            from monea.browser import open_or_tell

            open_or_tell(args.html, sys.stderr)
    return 1 if errors and not items else 0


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


_DEMO_JSON = {"demo": True, "data_notice": "Synthetic demo prices: invented by Monea, not real market data"}


def _loader(args: argparse.Namespace):
    """Data source for this run: live download, or synthetic prices with --demo."""
    if getattr(args, "demo", False):
        from monea.data import demo_loader

        return demo_loader
    if getattr(args, "no_cache", False) or not _config(args).data.cache:
        from functools import partial

        return partial(load_ohlcv, cache=False)
    return load_ohlcv  # resolved at call time, so tests can monkeypatch cli.load_ohlcv


def run_analysis(args: argparse.Namespace) -> int:
    from monea.calibration.store import load_calibration
    from monea.services import attach_history

    cfg = _config(args)
    calibration = load_calibration(cfg, args.demo)
    results, exit_code = [], 0
    for ticker in args.tickers:
        try:
            from monea.services import load_benchmarks

            df, report = _loader(args)(ticker, cfg.data.period, cfg.data.interval)
            bench, _ = load_benchmarks([ticker], cfg, _loader(args))
            a = attach_history(analyze(df, cfg, ticker=ticker, data_report=report, benchmarks=bench), *calibration)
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
            results.append({**to_dict(a), **(_DEMO_JSON if args.demo else {})})
        else:
            print(to_text(a))
            print()
    if args.json:
        print(json.dumps(_json_safe(results if len(results) != 1 else results[0]), indent=2, default=str))
    return exit_code


def run_backtest_cmd(args: argparse.Namespace) -> int:
    from monea.reporting import backtest_report as br
    from monea.services import backtest_ticker

    cfg = _config(args)
    out: list[dict[str, Any]] = []
    pooled = []
    exit_code = 0
    for ticker in args.tickers:
        try:
            df, _ = _loader(args)(ticker, cfg.data.period, cfg.data.interval)
            res = backtest_ticker(ticker, df, cfg, args.strategy, args.mode, args.train_bars, args.test_bars,
                                  args.anchored, args.monte_carlo)
        except MoneaError as exc:
            log.error("backtest failed", extra={"ctx": {"ticker": ticker, "error": str(exc)}})
            print(f"[{ticker}] error: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        pooled += res.trades
        if args.plot and res.plot_result is not None:
            from monea.reporting.plot import plot_backtest

            args.plot.mkdir(parents=True, exist_ok=True)
            plot_backtest(df, res.plot_result, args.plot / f"{ticker}_{args.strategy}_{args.mode}.png",
                          title=f"{ticker} · {args.strategy} · {args.mode} (out-of-sample)"
                          if args.mode != "simple" else "")
        if args.json:
            out.append({**res.data, **(_DEMO_JSON if args.demo else {})})
        else:
            header = f"=== {ticker} · {cfg.data.interval} · {args.strategy} · {args.mode} ==="
            if args.demo:
                header += "\nDEMO MODE: synthetic, invented prices, not real market data."
            print(header, res.text, "", sep="\n")

    if len(args.tickers) > 1 and pooled and not args.json:
        print("=== Pooled trades across tickers ===")
        print("\n".join(br.group_table(pooled, lambda t: t.tag or "all", "By signal / pattern")[1:]), "\n")
    if args.json:
        print(json.dumps(_json_safe(out if len(out) != 1 else out[0]), indent=2, default=str))
    elif exit_code == 0 or pooled:
        print(br.CAVEAT)
    return exit_code


def build_calibrate_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="monea calibrate",
        description="Replay the analysis bar by bar over about 50 large caps (2016-2025) and measure what "
                    "followed each score. Weights are fitted on 2016-2021, adopted only if they win on "
                    "2022-2023, and 2024-2025 is measured once at the end. Takes a few minutes; downloads "
                    "are cached.",
    )
    p.add_argument("tickers", nargs="*", help="Tickers to use instead of the built-in universe")
    p.add_argument("--universe", help="Named universe: 'handpicked-2026' (default) or 'dow30-2015' "
                   "(the Dow 30 on 2015-12-31, fixed by rule, no hindsight)")
    p.add_argument("--jobs", type=int, default=0, help="Parallel processes (default: number of CPUs)")
    p.add_argument("--runs", type=int, help="Bootstrap resamples (default 1000)")
    p.add_argument("--html", type=Path, default=Path("monea-calibration.html"),
                   help="Report to write (default: monea-calibration.html)")
    p.add_argument("--out", type=Path, help="Where to save the result (default: <monea home>/calibration.json)")
    p.add_argument("--config", type=Path, help="TOML config file")
    p.add_argument("--json", action="store_true", help="Print the result as JSON")
    p.add_argument("--demo", action="store_true", help="Use invented, deterministic prices (offline demo)")
    p.add_argument("--no-cache", action="store_true", help="Always download fresh data; don't use the cache")
    p.add_argument("--open", action="store_true", help="Open the report in the default browser")
    p.add_argument("--log-level", default="WARNING")
    p.add_argument("--log-json", action="store_true")
    return p


def run_calibrate(args: argparse.Namespace) -> int:
    import os
    from dataclasses import replace

    from monea.calibration.store import calibration_path, json_ready, save_calibration
    from monea.reporting.calibration_report import calibration_html, calibration_text
    from monea.services import calibrate

    cfg = load_config(args.config)
    if args.runs:
        cfg = replace(cfg, calibration=replace(cfg.calibration, bootstrap_runs=args.runs))
    args.period = args.interval = None

    def progress(k: int, n: int, label: str) -> None:
        print(f"\r{label[:60]:<60}", end="", file=sys.stderr, flush=True)

    try:
        result = calibrate(cfg, _loader(args), args.tickers or None, args.jobs or os.cpu_count() or 1,
                           progress, args.demo, args.universe)
    except (MoneaError, ValueError) as exc:
        print(f"\nCalibration failed: {exc}", file=sys.stderr)
        return 1
    print("\r" + " " * 60 + "\r", end="", file=sys.stderr)
    result = json_ready(result)
    out = save_calibration(result, args.out or calibration_path(args.demo))
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(calibration_html(result), encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print(calibration_text(result))
        for t, e in result.get("errors", {}).items():
            print(f"[{t}] skipped: {e}", file=sys.stderr)
    print(f"\nSaved {out}\nReport written to {args.html.resolve()}", file=sys.stderr)
    if args.open:
        from monea.browser import open_or_tell

        open_or_tell(args.html, sys.stderr)
    return 0


def run_journal(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="monea journal",
        description="Forward test: every actionable signal a scan gives is logged; 'score' fills in what "
                    "happened once the horizon has passed; 'show' (default) reports the results.")
    p.add_argument("action", nargs="?", default="show", choices=["show", "score", "path"])
    p.add_argument("--config", type=Path, help="TOML config file")
    p.add_argument("--demo", action="store_true", help="Use the demo journal and invented prices")
    p.add_argument("--no-cache", action="store_true", help="Always download fresh data; don't use the cache")
    p.add_argument("--json", action="store_true", help="Print the results as JSON")
    p.add_argument("--log-level", default="WARNING")
    p.add_argument("--log-json", action="store_true")
    args = p.parse_args(argv)
    configure_logging(args.log_level, args.log_json)
    from dataclasses import asdict

    from monea import journal
    from monea.calibration.store import config_hash, load_calibration

    path = journal.journal_path(args.demo)
    if args.action == "path":
        print(path)
        return 0
    args.period = args.interval = None
    cfg = _config(args)
    if args.action == "score":
        def progress(k: int, n: int, t: str) -> None:
            print(f"\rscoring {t} ({k} of {n})".ljust(40), end="", file=sys.stderr, flush=True)

        done, waiting = journal.score(path, _loader(args), progress=progress)
        print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
        print(f"{done} outcome{'s' if done != 1 else ''} filled in; {waiting} still waiting for their horizon "
              "or for market data.", file=sys.stderr if args.json else sys.stdout)
    calibration, _ = load_calibration(cfg, args.demo)
    groups = journal.summary(path, calibration)
    if args.json:
        print(json.dumps(_json_safe([asdict(g) for g in groups]), indent=1))
    else:
        print(journal.summary_text(groups, config_hash(cfg)))
    return 0


def run_hypotheses(argv: list[str]) -> int:
    import os

    p = argparse.ArgumentParser(
        prog="monea hypotheses",
        description="Test the pre-registered hypotheses of docs/PREREGISTRATION.md exactly as registered: "
                    "12-month trend, 20-bar reversal and bullish harmonic patterns, on data nobody has examined.")
    p.add_argument("--set", choices=["A", "B", "all"], default="all", help="Which test set (default: all)")
    p.add_argument("--jobs", type=int, default=0, help="Parallel processes for the replay (default: CPUs)")
    p.add_argument("--json", action="store_true", help="Print the result as JSON")
    p.add_argument("--demo", action="store_true", help="Invented prices: exercises the pipeline, proves nothing")
    p.add_argument("--no-cache", action="store_true", help="Always download fresh data; don't use the cache")
    p.add_argument("--log-level", default="WARNING")
    p.add_argument("--log-json", action="store_true")
    args = p.parse_args(argv)
    configure_logging(args.log_level, args.log_json)
    from monea import hypotheses

    args.config = args.period = args.interval = None
    sets = tuple(s for s in hypotheses.TEST_SETS if args.set in ("all", s.key))

    def progress(k: int, n: int, label: str) -> None:
        print(f"\r{label[:60]:<60}", end="", file=sys.stderr, flush=True)

    # The bootstrap count is part of the registration (1000) and deliberately not configurable here.
    result = hypotheses.run(_loader(args), sets, jobs=args.jobs or os.cpu_count() or 1,
                            progress=progress)
    print("\r" + " " * 60 + "\r", end="", file=sys.stderr)
    if args.demo:
        result["demo"] = True
    if args.json:
        print(json.dumps(_json_safe(result), indent=1))
    else:
        if args.demo:
            print("DEMO MODE: invented prices. This exercises the pipeline and proves nothing.")
        print(hypotheses.text(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "calibrate":
        args = build_calibrate_parser().parse_args(argv[1:])
        configure_logging(args.log_level, args.log_json)
        return run_calibrate(args)
    if argv and argv[0] == "cache":
        from monea.data.cache import cache_info, clear_cache

        p = argparse.ArgumentParser(prog="monea cache", description="Inspect or clear downloaded price data")
        p.add_argument("action", choices=["info", "clear"])
        args = p.parse_args(argv[1:])
        if args.action == "clear":
            print(f"Removed {clear_cache()} cached series.")
        else:
            info = cache_info()
            print(f"{info['series']} series, {int(info['bytes']) / 1e6:.1f} MB in {info['path']}")
        return 0
    if argv and argv[0] == "gui":
        p = argparse.ArgumentParser(prog="monea gui", description="Open Monea's local browser GUI. It only "
                                    "listens on this computer (127.0.0.1) and is protected by a private link.")
        p.add_argument("--port", type=int, default=8765, help="Port on 127.0.0.1 (default 8765; 0 = any free port)")
        p.add_argument("--no-browser", action="store_true", help="Don't open the browser automatically")
        p.add_argument("--config", type=Path, help="TOML config file")
        p.add_argument("--demo", action="store_true", help="Use invented, deterministic prices (offline demo)")
        p.add_argument("--no-cache", action="store_true", help="Always download fresh data; don't use the cache")
        p.add_argument("--log-level", default="WARNING")
        p.add_argument("--log-json", action="store_true")
        args = p.parse_args(argv[1:])
        configure_logging(args.log_level, args.log_json)
        from monea.gui.server import run

        try:
            run(args.config, args.port, not args.no_browser, args.demo, no_cache=args.no_cache)
        except OSError as exc:
            print(f"Can't start the GUI on port {args.port}: {exc}. Try --port 0.", file=sys.stderr)
            return 1
        return 0
    if argv and argv[0] == "hypotheses":
        return run_hypotheses(argv[1:])
    if argv and argv[0] == "journal":
        return run_journal(argv[1:])
    if argv and argv[0] == "scan":
        args = build_scan_parser().parse_args(argv[1:])
        configure_logging(args.log_level, args.log_json)
        return run_scan(args)
    if argv and argv[0] == "backtest":
        args = build_backtest_parser().parse_args(argv[1:])
        configure_logging(args.log_level, args.log_json)
        return run_backtest_cmd(args)
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level, args.log_json)
    return run_analysis(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

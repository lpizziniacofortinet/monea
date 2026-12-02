"""Command-line interface: ``monea TICKER [TICKER ...]``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from monea.config import load_config
from monea.data import SUPPORTED_INTERVALS, DataProviderError, DataValidationError, load_ohlcv
from monea.engine import analyze
from monea.reporting import to_dict, to_text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="monea", description="Explainable market analysis")
    p.add_argument("tickers", nargs="*", default=["PANW"], help="Ticker symbols (default: PANW)")
    p.add_argument("--period", help="History to download, e.g. 1y, 2y, 6mo (default from config)")
    p.add_argument("--interval", choices=list(SUPPORTED_INTERVALS), help="Bar size")
    p.add_argument("--config", type=Path, help="TOML config file")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    p.add_argument("--plot", type=Path, metavar="DIR", help="Write a PNG chart per ticker to DIR")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_overrides = {k: v for k, v in (("period", args.period), ("interval", args.interval)) if v}
    cfg = load_config(args.config, **({"data": data_overrides} if data_overrides else {}))

    results, exit_code = [], 0
    for ticker in args.tickers:
        try:
            df, report = load_ohlcv(ticker, cfg.data.period, cfg.data.interval)
            a = analyze(df, cfg, ticker=ticker, data_report=report)
        except (DataProviderError, DataValidationError, ValueError) as exc:
            print(f"[{ticker}] error: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        if args.plot:
            from monea.reporting.plot import plot_analysis

            args.plot.mkdir(parents=True, exist_ok=True)
            out = plot_analysis(df, a, args.plot / f"{ticker}_{cfg.data.interval}.png")
            if out is None:
                print("matplotlib not installed: skipping plot", file=sys.stderr)
        if args.json:
            results.append(to_dict(a))
        else:
            print(to_text(a))
            print()
    if args.json:
        print(json.dumps(results if len(results) != 1 else results[0], indent=2, default=str))
    return exit_code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

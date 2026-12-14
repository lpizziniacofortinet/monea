"""Local web GUI: ``monea gui``.

A small HTTP server (standard library only) bound to ``127.0.0.1`` that serves
one page and a JSON API for watchlists, scans and backtests. It is meant for
the person running it, on their own machine:

* **Loopback only.** The server refuses to bind to anything but 127.0.0.1/::1.
* **Session secret.** A random token is printed in the start-up URL. Opening
  that URL sets an ``HttpOnly; SameSite=Strict`` cookie; every API call needs
  the cookie *and* an ``X-Monea`` header (a custom header forces a CORS
  pre-flight, which this server never approves), so other websites open in the
  same browser cannot drive it (CSRF).
* **Host check.** Requests whose ``Host`` header is not this loopback address
  and port are refused, which blocks DNS-rebinding attacks.
* **One job at a time** in a background worker; the page polls for progress.
"""

from __future__ import annotations

import base64
import hmac
import json
import logging
import os
import secrets
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from monea import __version__
from monea.config import MoneaConfig, load_config
from monea.data import SUPPORTED_INTERVALS, load_ohlcv
from monea.exceptions import MoneaError
from monea.services import Loader, backtest_ticker, normalize_tickers, scan_tickers

log = logging.getLogger(__name__)

COOKIE = "monea_session"
MAX_BODY = 64 * 1024
MAX_TICKERS = 60
KEEP_JOBS = 10
PERIODS = ["6mo", "1y", "2y", "5y", "10y", "max"]


def store_path() -> Path:
    from monea.paths import monea_home

    return monea_home()


class Store:
    """Watchlists persisted as JSON in ``~/.monea/gui.json`` (or ``$MONEA_HOME``)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()

    def load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("watchlists"), dict):
                return data
        except (OSError, ValueError):
            pass
        return {"watchlists": {"My watchlist": ["PANW", "CRWD", "FTNT", "NET", "ZS"]}}

    def save(self, data: dict[str, Any]) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".gui-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            os.replace(tmp, self.path)  # atomic


@dataclass
class Job:
    id: str
    kind: str
    params: dict[str, Any]
    status: str = "queued"  # queued, running, done, error
    progress: str = "Waiting to start"
    step: int = 0
    total: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": self.progress,
                "step": self.step, "total": self.total, "result": self.result, "error": self.error}


class App:
    """State shared by request handlers: config, data source, store, jobs."""

    def __init__(self, config: MoneaConfig, loader: Loader, store: Store, demo: bool = False) -> None:
        self.config = config
        self.loader = loader
        self.store = store
        self.demo = demo
        self.token = secrets.token_urlsafe(32)
        self.jobs: dict[str, Job] = {}
        self.jobs_lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="monea-job")
        self.port = 0

    # ---- jobs ----------------------------------------------------------------
    def submit(self, kind: str, params: dict[str, Any]) -> Job | None:
        """Queue a job, or return ``None`` if one is already queued or running.

        The busy check and the registration happen under one lock, so two
        simultaneous requests cannot both get through.
        """
        job = Job(uuid.uuid4().hex[:12], kind, params)
        with self.jobs_lock:
            if any(j.status in ("queued", "running") for j in self.jobs.values()):
                return None
            self.jobs[job.id] = job
            for old in sorted(self.jobs.values(), key=lambda j: j.created)[:-KEEP_JOBS]:
                if old.status in ("done", "error"):
                    del self.jobs[old.id]
        self.worker.submit(self._run, job)
        return job

    def _run(self, job: Job) -> None:
        job.status = "running"
        try:
            job.result = (self._scan if job.kind == "scan" else self._backtest)(job)
            job.status, job.progress = "done", "Finished"
        except Exception as exc:  # report every failure to the page; log the traceback
            log.exception("job failed", extra={"ctx": {"job": job.id, "kind": job.kind}})
            job.status, job.error = "error", str(exc) or type(exc).__name__

    def _cfg(self, p: dict[str, Any]) -> MoneaConfig:
        from dataclasses import replace

        return replace(self.config, data=replace(self.config.data, period=p["period"], interval=p["interval"]))

    def _scan(self, job: Job) -> dict[str, Any]:
        from monea.reporting.html import render_dashboard

        cfg = self._cfg(job.params)

        def progress(k: int, n: int, t: str) -> None:
            if k == 0:
                job.step, job.total, job.progress = 0, n, f"Loading market and sector data: {t}"
            else:
                job.step, job.total, job.progress = k - 1, n, f"Analysing {t} ({k} of {n})"

        from monea.calibration.store import load_calibration
        from monea.services import snapshot_source

        out = scan_tickers(job.params["tickers"], cfg, self.loader, progress, load_calibration(cfg, self.demo),
                           snapshot_source(cfg, self.demo))
        if cfg.journal.enabled:
            from monea.journal import journal_path, record

            try:
                record(out.items, cfg, cfg.data.interval, journal_path(self.demo))
            except OSError:
                log.warning("could not write the forward-test journal", exc_info=True)
        job.step = job.total
        rows = [{"ticker": i.ticker, "score": round(i.analysis.signal.score, 1),
                 "actionable": i.analysis.signal.actionable, "direction": i.analysis.signal.direction}
                for i in out.items]
        return {"html": render_dashboard(out.items, out.errors, cfg, demo=self.demo, correlation=out.correlation,
                                         correlation_note=out.correlation_note),
                "rows": rows,
                "errors": out.errors}

    def _backtest(self, job: Job) -> dict[str, Any]:
        from monea.backtesting.metrics import stats_by
        from monea.reporting import backtest_report as br

        p = job.params
        cfg = self._cfg(p)
        results, errors, pooled = [], {}, []
        job.total = len(p["tickers"])
        for k, ticker in enumerate(p["tickers"]):
            job.step, job.progress = k, f"Backtesting {ticker} ({k + 1} of {job.total}); this can take a minute"
            try:
                df, _ = self.loader(ticker, cfg.data.period, cfg.data.interval)
                res = backtest_ticker(ticker, df, cfg, p["strategy"], p["mode"],
                                      monte_carlo_runs=p.get("monte_carlo") or None)
            except (MoneaError, ValueError) as exc:
                errors[ticker] = str(exc)
                continue
            pooled += res.trades
            m = res.metrics
            results.append({
                "ticker": ticker,
                "text": res.text,
                "chart": _chart_png(df, res, f"{ticker} · {p['strategy']} · {p['mode']}"),
                "summary": {"total_return": m.get("total_return"), "benchmark": res.benchmark_return,
                            "sharpe": m.get("sharpe"), "max_drawdown": m.get("max_drawdown"),
                            "trades": m.get("trades"), "win_rate": m.get("win_rate"),
                            "profit_factor": m.get("profit_factor")},
            })
        job.step = job.total
        pooled_rows = stats_by(pooled, lambda t: t.tag or "all") if len(p["tickers"]) > 1 else {}
        return {"results": results, "errors": errors, "pooled": pooled_rows, "caveat": br.CAVEAT,
                "demo": self.demo}


def _chart_png(df, res, title: str) -> str | None:
    if res.plot_result is None:
        return None
    try:
        from monea.reporting.plot import plot_backtest
    except ImportError:
        return None
    with tempfile.TemporaryDirectory() as d:
        out = plot_backtest(df, res.plot_result, Path(d) / "bt.png", title=title)
        if out is None:  # matplotlib not installed
            return None
        return "data:image/png;base64," + base64.b64encode(out.read_bytes()).decode()


def _json_safe(obj: Any) -> Any:
    import math

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    return obj


class Handler(BaseHTTPRequestHandler):
    server_version = "monea-gui"
    sys_version = ""
    app: App  # set by make_server

    # ---- helpers -------------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # route access logs through logging
        log.debug("http " + fmt, *args)

    def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(_json_safe(payload), allow_nan=False).encode()
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        return host in {f"127.0.0.1:{self.app.port}", f"localhost:{self.app.port}", f"[::1]:{self.app.port}"}

    def _session_ok(self) -> bool:
        cookie = SimpleCookie(self.headers.get("Cookie") or "")
        value = cookie[COOKIE].value if COOKIE in cookie else ""
        return hmac.compare_digest(value, self.app.token)

    def _api_ok(self) -> bool:
        return self._session_ok() and self.headers.get("X-Monea") == "1"

    def _body(self) -> dict[str, Any] | None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if n <= 0 or n > MAX_BODY or "application/json" not in (self.headers.get("Content-Type") or ""):
            return None
        try:
            data = json.loads(self.rfile.read(n))
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    # ---- routing -------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if not self._host_ok():
            return self._send(HTTPStatus.FORBIDDEN, b"Forbidden host", "text/plain")
        url = urlsplit(self.path)
        if url.path == "/":
            token = parse_qs(url.query).get("token", [""])[0]
            if token and hmac.compare_digest(token, self.app.token):
                # Swap the token in the URL for a cookie, then drop it from the address bar.
                return self._send(HTTPStatus.SEE_OTHER, b"", "text/plain", {
                    "Location": "/",
                    "Set-Cookie": f"{COOKIE}={self.app.token}; HttpOnly; SameSite=Strict; Path=/",
                })
            if not self._session_ok():
                return self._send(HTTPStatus.FORBIDDEN, _LOCKED.encode(), "text/html; charset=utf-8")
            page = resources.files("monea.gui").joinpath("assets", "gui.html").read_bytes()
            return self._send(HTTPStatus.OK, page, "text/html; charset=utf-8", {"Content-Security-Policy": _CSP})
        if not self._api_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Not authorised: open Monea from the link printed in the terminal")
        if url.path == "/api/state":
            return self._json(HTTPStatus.OK, self._state())
        if url.path.startswith("/api/jobs/"):
            job = self.app.jobs.get(url.path.rsplit("/", 1)[-1])
            if job is None:
                return self._error(HTTPStatus.NOT_FOUND, "No such job")
            return self._json(HTTPStatus.OK, job.public())
        return self._error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._send(HTTPStatus.FORBIDDEN, b"Forbidden host", "text/plain")
        if not self._api_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Not authorised")
        body = self._body()
        if body is None:
            return self._error(HTTPStatus.BAD_REQUEST, "Expected a JSON object (max 64 KB)")
        path = urlsplit(self.path).path
        if path == "/api/watchlists":
            return self._save_watchlists(body)
        if path == "/api/jobs":
            return self._start_job(body)
        return self._error(HTTPStatus.NOT_FOUND, "Not found")

    def do_OPTIONS(self) -> None:  # noqa: N802  (never approve cross-origin pre-flights)
        self._send(HTTPStatus.FORBIDDEN, b"", "text/plain")

    # ---- endpoints -----------------------------------------------------------
    def _state(self) -> dict[str, Any]:
        d = self.app.config.data
        return {
            "version": __version__,
            "demo": self.app.demo,
            "watchlists": self.app.store.load()["watchlists"],
            "intervals": list(SUPPORTED_INTERVALS),
            "periods": PERIODS,
            "defaults": {"interval": d.interval, "period": d.period},
            "strategies": ["confluence", "harmonic"],
            "modes": ["walk-forward", "split", "simple"],
        }

    def _save_watchlists(self, body: dict[str, Any]) -> None:
        lists = body.get("watchlists")
        if not isinstance(lists, dict) or not lists or len(lists) > 50:
            return self._error(HTTPStatus.BAD_REQUEST, "Send between 1 and 50 watchlists")
        clean: dict[str, list[str]] = {}
        for name, tickers in lists.items():
            name = str(name).strip()[:60]
            if not name or not isinstance(tickers, list):
                return self._error(HTTPStatus.BAD_REQUEST, "Each watchlist needs a name and a list of tickers")
            valid, bad = normalize_tickers([str(t) for t in tickers][:MAX_TICKERS])
            if bad:
                return self._error(HTTPStatus.BAD_REQUEST, f"Not valid ticker symbols: {', '.join(bad[:5])}")
            clean[name] = valid
        data = self.app.store.load()
        data["watchlists"] = clean
        self.app.store.save(data)
        self._json(HTTPStatus.OK, {"watchlists": clean})

    def _start_job(self, body: dict[str, Any]) -> None:
        kind = body.get("kind")
        if kind not in ("scan", "backtest"):
            return self._error(HTTPStatus.BAD_REQUEST, "kind must be 'scan' or 'backtest'")
        raw = body.get("tickers")
        if not isinstance(raw, list):
            return self._error(HTTPStatus.BAD_REQUEST, "tickers must be a list")
        tickers, bad = normalize_tickers([str(t) for t in raw])
        if bad:
            return self._error(HTTPStatus.BAD_REQUEST, f"Not valid ticker symbols: {', '.join(bad[:5])}")
        limit = MAX_TICKERS if kind == "scan" else 10
        if not tickers or len(tickers) > limit:
            return self._error(HTTPStatus.BAD_REQUEST, f"Give between 1 and {limit} tickers")
        interval, period = body.get("interval"), body.get("period")
        if interval not in SUPPORTED_INTERVALS or period not in PERIODS:
            return self._error(HTTPStatus.BAD_REQUEST, "Unknown interval or period")
        params: dict[str, Any] = {"tickers": tickers, "interval": interval, "period": period}
        if kind == "backtest":
            if body.get("strategy") not in ("confluence", "harmonic"):
                return self._error(HTTPStatus.BAD_REQUEST, "Unknown strategy")
            if body.get("mode") not in ("walk-forward", "split", "simple"):
                return self._error(HTTPStatus.BAD_REQUEST, "Unknown mode")
            mc = body.get("monte_carlo") or 0
            if not isinstance(mc, int) or not 0 <= mc <= 10_000:
                return self._error(HTTPStatus.BAD_REQUEST, "monte_carlo must be 0-10000")
            params.update(strategy=body["strategy"], mode=body["mode"], monte_carlo=mc)
        job = self.app.submit(kind, params)
        if job is None:
            return self._error(HTTPStatus.CONFLICT, "Another job is still running; wait for it to finish")
        self._json(HTTPStatus.ACCEPTED, job.public())


_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
        "connect-src 'self'; frame-src 'self'; child-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'")

_LOCKED = """<!DOCTYPE html><meta charset="utf-8"><title>Monea</title>
<body style="font:16px system-ui;max-width:40em;margin:4em auto;padding:0 1em;color:#1c2633">
<h1 style="font-size:22px">Open Monea from your terminal</h1>
<p>For your safety this page only opens from the private link that <code>monea gui</code> printed when it
started (it contains a one-time key). Copy that link into this browser, or restart <code>monea gui</code>.</p>"""


def make_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("The GUI only listens on this computer (127.0.0.1); it has no login for remote use")
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1" if host == "localhost" else host, port), handler)
    server.daemon_threads = True
    app.port = server.server_address[1]
    return server


def default_loader(cfg: MoneaConfig, demo: bool = False, no_cache: bool = False) -> Loader:
    """Data source honouring demo mode, ``--no-cache`` and ``[data] cache = false``."""
    from functools import partial

    from monea.data import demo_loader

    if demo:
        return demo_loader
    if no_cache or not cfg.data.cache:
        return partial(load_ohlcv, cache=False)
    return load_ohlcv


def run(
    config_path: Path | None = None,
    port: int = 8765,
    open_browser: bool = True,
    demo: bool = False,
    loader: Callable | None = None,
    no_cache: bool = False,
) -> None:
    cfg = load_config(config_path)
    app = App(cfg, loader or default_loader(cfg, demo, no_cache), Store(store_path() / "gui.json"), demo)
    server = make_server(app, port=port)
    url = f"http://127.0.0.1:{app.port}/?token={app.token}"
    print(f"Monea GUI running at {url}\n(this link contains a private key; press Ctrl+C to stop)"
          + ("\nDEMO MODE: all prices are synthetic." if demo else ""))
    if open_browser:
        from monea.browser import open_or_tell

        threading.Timer(0.4, open_or_tell, args=(url, sys.stdout)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        app.worker.shutdown(wait=False, cancel_futures=True)

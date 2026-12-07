"""Local GUI server: security checks, validation, job flow (no browser, no network)."""

from __future__ import annotations

import http.client
import json
import threading
import time

import pytest

from monea.config import MoneaConfig
from monea.data import demo_loader
from monea.gui.server import COOKIE, App, Store, make_server


@pytest.fixture
def gui(tmp_path):
    app = App(MoneaConfig(), demo_loader, Store(tmp_path / "gui.json"), demo=True)
    server = make_server(app, port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield app
    server.shutdown()
    server.server_close()
    app.worker.shutdown(wait=True)


def call(app, method, path, body=None, *, cookie=True, header=True, host=None, ctype="application/json"):
    conn = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    headers = {"Host": host or f"127.0.0.1:{app.port}"}
    if cookie:
        headers["Cookie"] = f"{COOKIE}={app.token}"
    if header:
        headers["X-Monea"] = "1"
    data = None
    if body is not None:
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        headers["Content-Type"] = ctype
    conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    raw = r.read()
    out = (r.status, dict(r.getheaders()), raw)
    conn.close()
    return out


def test_token_link_sets_strict_cookie_and_page_needs_it(gui):
    status, headers, _ = call(gui, "GET", f"/?token={gui.token}", cookie=False, header=False)
    assert status == 303 and headers["Location"] == "/"
    assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
    assert call(gui, "GET", "/?token=wrong", cookie=False, header=False)[0] == 403
    assert call(gui, "GET", "/", cookie=False, header=False)[0] == 403
    status, headers, body = call(gui, "GET", "/", header=False)
    assert status == 200 and b"Watchlist scan" in body
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]


def test_api_requires_cookie_and_custom_header(gui):
    assert call(gui, "GET", "/api/state")[0] == 200
    assert call(gui, "GET", "/api/state", cookie=False)[0] == 403
    assert call(gui, "GET", "/api/state", header=False)[0] == 403  # simple cross-site request: refused
    assert call(gui, "OPTIONS", "/api/jobs")[0] == 403  # CORS pre-flight never approved


def test_dns_rebinding_host_is_refused(gui):
    assert call(gui, "GET", "/api/state", host=f"evil.example:{gui.port}")[0] == 403
    assert call(gui, "GET", "/api/state", host=f"localhost:{gui.port}")[0] == 200


def test_only_loopback_bind():
    with pytest.raises(ValueError):
        make_server(App(MoneaConfig(), demo_loader, Store(None)), host="0.0.0.0", port=0)


def test_watchlists_validated_and_persisted(gui, tmp_path):
    status, _, body = call(gui, "POST", "/api/watchlists", {"watchlists": {"Cyber": ["panw", "crwd", "PANW", " "]}})
    assert status == 200 and json.loads(body)["watchlists"] == {"Cyber": ["PANW", "CRWD"]}
    assert json.loads((tmp_path / "gui.json").read_text())["watchlists"] == {"Cyber": ["PANW", "CRWD"]}
    assert call(gui, "POST", "/api/watchlists", {"watchlists": {"x": ["<script>"]}})[0] == 400
    assert call(gui, "POST", "/api/watchlists", {"watchlists": {}})[0] == 400
    assert call(gui, "POST", "/api/watchlists", b"not json")[0] == 400
    assert call(gui, "POST", "/api/watchlists", {"watchlists": {"a": ["X"]}}, ctype="text/plain")[0] == 400
    assert call(gui, "POST", "/api/watchlists", b"{" + b" " * 70_000 + b"}")[0] == 400  # too large


def test_job_validation(gui):
    base = {"kind": "scan", "tickers": ["AAA"], "interval": "1d", "period": "2y"}
    assert call(gui, "POST", "/api/jobs", {**base, "kind": "rm -rf"})[0] == 400
    assert call(gui, "POST", "/api/jobs", {**base, "tickers": ["$$$"]})[0] == 400
    assert call(gui, "POST", "/api/jobs", {**base, "interval": "1m"})[0] == 400
    assert call(gui, "POST", "/api/jobs", {**base, "tickers": [f"T{i}" for i in range(61)]})[0] == 400
    bt = {**base, "kind": "backtest", "strategy": "confluence", "mode": "simple", "monte_carlo": 0}
    assert call(gui, "POST", "/api/jobs", {**bt, "mode": "yolo"})[0] == 400
    assert call(gui, "POST", "/api/jobs", {**bt, "monte_carlo": 10**9})[0] == 400


def _wait(gui, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = json.loads(call(gui, "GET", f"/api/jobs/{job_id}")[2])
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_scan_and_backtest_jobs(gui):
    status, _, body = call(gui, "POST", "/api/jobs",
                           {"kind": "scan", "tickers": ["AAA", "BBB"], "interval": "1d", "period": "2y"})
    assert status == 202
    job = json.loads(body)
    # a second job while one is running is refused
    assert call(gui, "POST", "/api/jobs", {"kind": "scan", "tickers": ["CCC"], "interval": "1d",
                                           "period": "2y"})[0] in (409, 202)
    done = _wait(gui, job["id"])
    assert done["status"] == "done", done["error"]
    r = done["result"]
    assert {x["ticker"] for x in r["rows"]} == {"AAA", "BBB"}
    assert r["html"].startswith("<!DOCTYPE html>") and '"demo":true' in r["html"]
    time.sleep(0.5)
    _, _, body = call(gui, "POST", "/api/jobs", {"kind": "backtest", "tickers": ["AAA"], "interval": "1d",
                                                 "period": "2y", "strategy": "confluence", "mode": "simple",
                                                 "monte_carlo": 200})
    done = _wait(gui, json.loads(body)["id"], timeout=180)
    assert done["status"] == "done", done["error"]
    res = done["result"]["results"][0]
    assert res["ticker"] == "AAA" and "Backtest" in res["text"] and "Monte Carlo" in res["text"]
    assert done["result"]["demo"] is True


def test_demo_provider_is_deterministic_and_flagged():
    a, rep = demo_loader("XYZ", "1y", "1d")
    b, _ = demo_loader("XYZ", "1y", "1d")
    assert a.equals(b) and 240 <= len(a) <= 260
    assert any("Synthetic" in i for i in rep.issues)
    h4, _ = demo_loader("XYZ", "6mo", "4h")
    assert len(h4) > 0


def test_concurrent_job_requests_admit_exactly_one(tmp_path):
    """Simultaneous POSTs must not both pass the one-job-at-a-time guard."""
    release = threading.Event()

    def slow_loader(t, p, i):
        release.wait(10)
        return demo_loader(t, p, i)

    app = App(MoneaConfig(), slow_loader, Store(tmp_path / "gui.json"), demo=True)
    server = make_server(app, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        barrier = threading.Barrier(8)
        codes: list[int] = []

        def post():
            barrier.wait()
            codes.append(call(app, "POST", "/api/jobs",
                              {"kind": "scan", "tickers": ["AAA"], "interval": "1d", "period": "1y"})[0])

        threads = [threading.Thread(target=post) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        assert sorted(codes) == [202] + [409] * 7
        assert sum(j.status in ("queued", "running") for j in app.jobs.values()) == 1
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        app.worker.shutdown(wait=True)


def test_submit_is_atomic_under_contention(tmp_path):
    app = App(MoneaConfig(), demo_loader, Store(tmp_path / "gui.json"))
    gate = threading.Event()
    app._run = lambda job: gate.wait(10)  # keep the first job "queued/running"
    barrier = threading.Barrier(16)
    accepted = []

    def go():
        barrier.wait()
        accepted.append(app.submit("scan", {"tickers": ["A"], "interval": "1d", "period": "1y"}))

    threads = [threading.Thread(target=go) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    gate.set()
    app.worker.shutdown(wait=True)
    assert sum(j is not None for j in accepted) == 1

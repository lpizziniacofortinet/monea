"""HTML watchlist dashboard and `monea scan`."""

import json
import re

import numpy as np
import pandas as pd
import pytest

import monea.cli as cli
from monea import MoneaConfig, analyze
from monea.reporting.html import ScanItem, item_payload, render_dashboard
from tests.conftest import ohlcv_from_close


def _data(html: str) -> dict:
    m = re.search(r'const DATA = (\{.*?\});\n', html, re.S)
    assert m, "embedded data not found"
    return json.loads(m.group(1).replace("<\\/", "</"))


@pytest.fixture
def items(random_walk_df):
    trend = ohlcv_from_close(np.linspace(50, 90, 300) + np.sin(np.arange(300) / 5), wick=0.3)
    return [ScanItem("RW", random_walk_df, analyze(random_walk_df, ticker="RW")),
            ScanItem("UP", trend, analyze(trend, ticker="UP"))]


def test_dashboard_is_self_contained_and_parseable(items):
    html = render_dashboard(items, {"BAD": "No data"})
    assert html.startswith("<!DOCTYPE html>")
    assert "LightweightCharts" in html and "/*__MONEA_LIB__*/" not in html
    assert "http://" not in html.split("<script>", 1)[0]  # no external stylesheets/fonts
    assert "tradingview.com" in html  # licence attribution
    data = _data(html)
    assert [i["ticker"] for i in data["items"]] == ["RW", "UP"]
    assert data["errors"] == [{"ticker": "BAD", "error": "No data"}]


def test_payload_is_json_safe_and_consistent(items):
    p = item_payload(items[0], MoneaConfig())
    json.dumps(p, allow_nan=False)  # no NaN / inf leaks
    a = items[0].analysis
    assert p["signal"]["score"] == pytest.approx(round(a.signal.score, 1))
    assert len(p["spark"]) == 60
    times = [c[0] for c in p["chart"]["candles"]]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert all(t >= times[0] for t, _ in p["chart"]["ema200"])


def test_script_breakout_is_escaped(random_walk_df):
    evil = "</script><script>alert(1)</script>"
    html = render_dashboard([ScanItem(evil, random_walk_df, analyze(random_walk_df, ticker=evil))])
    body = html.split('const DATA = ', 1)[1]
    assert "</script><script>alert(1)" not in body.split(";\n", 1)[0]
    assert _data(html)["items"][0]["ticker"] == evil


def test_read_watchlist(tmp_path):
    f = tmp_path / "w.txt"
    f.write_text("# my list\npanw, crwd\nFTNT  # firewall\n\nPANW;net\n")
    assert cli.read_watchlist(f) == ["PANW", "CRWD", "FTNT", "NET"]


def test_scan_cli_ranks_and_writes_html(monkeypatch, capsys, tmp_path, random_walk_df):
    trend = ohlcv_from_close(np.linspace(50, 120, 300) + np.sin(np.arange(300) / 4), wick=0.3)
    frames = {"RW": random_walk_df, "UP": trend}

    def fake(t, p, i):
        if t not in frames:
            from monea.exceptions import DataProviderError

            raise DataProviderError(f"No data for {t}")
        return frames[t], None

    monkeypatch.setattr(cli, "load_ohlcv", fake)
    out = tmp_path / "board.html"
    assert cli.main(["scan", "rw", "UP", "nope", "--html", str(out)]) == 0
    text = capsys.readouterr().out
    assert "UP" in text and "RW" in text and "actionable" in text
    data = _data(out.read_text())
    scores = {i["ticker"]: i["signal"] for i in data["items"]}
    assert set(scores) == {"RW", "UP"} and data["errors"][0]["ticker"] == "NOPE"
    order = [i["ticker"] for i in data["items"]]
    key = [(not scores[t]["actionable"], -abs(scores[t]["score"])) for t in order]
    assert key == sorted(key)  # ranked: actionable first, then |score|
    assert cli.main(["scan"]) == 2  # no tickers: usage error


@pytest.mark.parametrize("zone", ["Asia/Tokyo", "America/Los_Angeles", "Europe/Paris"])
def test_chart_times_are_utc_regardless_of_host_timezone(monkeypatch, zone):
    import datetime as dt
    import time

    from monea.reporting.html import _t

    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        utc_midnight = 1796342400  # 2026-12-04T00:00:00Z
        assert _t(pd.Timestamp("2026-12-04")) == utc_midnight
        assert _t(dt.datetime(2026, 12, 4)) == utc_midnight  # stdlib naive datetime too
        assert _t(pd.Timestamp("2026-12-04 09:00", tz="Europe/Paris")) == utc_midnight + 8 * 3600
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()

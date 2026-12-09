"""Company snapshot (#28): descriptive, labelled, cached for the day, and never part of the score."""

from __future__ import annotations

import json
import sys
import types
from datetime import date

from monea.config import MoneaConfig
from monea.data import demo_loader
from monea.data import fundamentals as fu
from monea.services import scan_tickers

INFO = {"quoteType": "EQUITY", "longName": "Example Corp", "financialCurrency": "USD", "marketCap": 2.5e11,
        "trailingPE": 31.2, "forwardPE": float("nan"), "revenueGrowth": 0.12, "debtToEquity": 45.0,
        "numberOfAnalystOpinions": 38, "targetMeanPrice": 210.0, "operatingMargins": "n/a"}


def test_yahoo_fields_are_kept_as_reported_and_missing_ones_stay_missing():
    snap = fu.from_yahoo("EX", INFO, {"Earnings Date": [date(2027, 1, 28)]}, date(2026, 12, 9))
    assert snap.kind == "equity" and snap.name == "Example Corp" and snap.currency == "USD"
    assert snap.values["trailingPE"] == 31.2 and snap.values["revenueGrowth"] == 0.12
    assert snap.values["forwardPE"] is None  # NaN is not a number to show
    assert snap.values["operatingMargins"] is None  # nor is text
    assert snap.values["freeCashflow"] is None  # absent: no zero, no estimate
    assert snap.next_earnings == "2027-01-28" and snap.as_of == "2026-12-09" and snap.note is None
    assert [r["label"] for r in snap.rows()][:2] == ["Market cap", "Price / earnings (trailing)"]


def test_funds_and_empty_tickers_say_why_nothing_is_shown():
    etf = fu.from_yahoo("VWCE.DE", {"quoteType": "ETF"}, None, date(2026, 12, 9))
    assert etf.kind == "etf" and "Fund" in etf.note and etf.values == {}
    empty = fu.from_yahoo("ODD", {"quoteType": "EQUITY"}, None, date(2026, 12, 9))
    assert "no fundamentals" in empty.note


def test_snapshots_are_cached_for_the_day(monkeypatch):
    calls = []

    class Ticker:
        def __init__(self, t):
            calls.append(t)
            self.info, self.calendar = INFO, {}

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))
    a = fu.fetch_snapshot("EX", today=date(2026, 12, 9))
    b = fu.fetch_snapshot("EX", today=date(2026, 12, 9))
    assert a == b and calls == ["EX"]
    fu.fetch_snapshot("EX", today=date(2026, 12, 10))
    assert calls == ["EX", "EX"]


def test_the_score_is_identical_with_and_without_the_snapshot():
    cfg = MoneaConfig()
    seen = []

    def source(t):
        seen.append(t)
        return fu.from_yahoo(t, INFO, None, date(2026, 12, 9))

    plain = scan_tickers(["AAA", "BBB"], cfg, demo_loader)
    rich = scan_tickers(["AAA", "BBB"], cfg, demo_loader, snapshots=source)
    assert sorted(seen) == ["AAA", "BBB"]
    for p, r in zip(plain.items, rich.items, strict=True):
        assert p.ticker == r.ticker and p.snapshot is None and r.snapshot is not None
        assert p.analysis.signal.score == r.analysis.signal.score
        assert p.analysis.signal.actionable == r.analysis.signal.actionable

    def broken(t):
        raise RuntimeError("Yahoo down")

    assert [i.snapshot for i in scan_tickers(["AAA"], cfg, demo_loader, snapshots=broken).items] == [None]


def test_dashboard_and_json_carry_the_snapshot(capsys):
    from monea.cli import main
    from monea.reporting.html import render_dashboard

    out = scan_tickers(["AAA"], MoneaConfig(), demo_loader,
                       snapshots=lambda t: fu.from_yahoo(t, INFO, None, date(2026, 12, 9)))
    html = render_dashboard(out.items, config=MoneaConfig())
    assert "Example Corp" in html and "Shown for context; not part of the score" in html
    assert main(["scan", "AAA", "--demo", "--json"]) == 0
    ranked = json.loads(capsys.readouterr().out)["ranked"]
    assert "synthetic" in ranked[0]["snapshot"]["note"]
    assert main(["scan", "AAA", "--demo", "--json", "--no-fundamentals"]) == 0
    assert json.loads(capsys.readouterr().out)["ranked"][0]["snapshot"] is None


def test_demo_snapshots_never_claim_to_be_yahoo_data():
    from monea.reporting.html import render_dashboard

    out = scan_tickers(["AAA"], MoneaConfig(), demo_loader, snapshots=fu.demo_snapshot)
    html = render_dashboard(out.items, config=MoneaConfig())
    assert "Demo mode: no company figures" in html
    assert fu.notice_for(fu.demo_snapshot("AAA")) != fu.NOTICE


def test_text_only_scans_do_not_fetch_snapshots(monkeypatch):
    from monea import services
    from monea.cli import main

    seen = []
    real = services.snapshot_source
    monkeypatch.setattr(services, "snapshot_source",
                        lambda cfg, demo=False, disabled=False: seen.append(disabled) or real(cfg, demo, disabled))
    assert main(["scan", "AAA", "--demo", "--no-html"]) == 0
    assert main(["scan", "AAA", "--demo", "--json"]) == 0
    assert seen == [True, False]

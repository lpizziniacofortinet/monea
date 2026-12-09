"""Forward-test journal (#31): log actionable signals once, score them only after the horizon."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from monea import journal
from monea.calibration.store import config_hash
from monea.config import MoneaConfig

CFG = MoneaConfig()


def frame(n: int, start: str = "2026-01-02", drift: float = 0.0) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.arange(n) * drift)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": 1e6}, index=idx)


def item(ticker: str, df: pd.DataFrame, actionable: bool = True, direction: str = "bullish", score: float = 70.0):
    entry = float(df["Close"].iloc[-1])
    risk = SimpleNamespace(entry=entry, stop=entry * 0.9, target=entry * 1.2, direction=direction)
    signal = SimpleNamespace(actionable=actionable, direction=direction, score=score)
    return SimpleNamespace(ticker=ticker, df=df, analysis=SimpleNamespace(signal=signal, risk=risk))


def test_only_actionable_signals_are_logged_and_a_standing_signal_counts_once(tmp_path):
    path = tmp_path / "journal.csv.gz"
    df = frame(100)
    assert journal.record([item("AAA", df), item("BBB", df, actionable=False)], CFG, "1d", path) == 1
    assert journal.record([item("AAA", df)], CFG, "1d", path) == 0  # same bar, scanned again
    assert journal.record([item("AAA", frame(110))], CFG, "1d", path) == 0  # 10 bars later, still in place
    assert journal.record([item("AAA", frame(110), direction="bearish", score=-70)], CFG, "1d", path) == 1
    assert journal.record([item("AAA", frame(120))], CFG, "1d", path) == 1  # horizon passed: a new signal
    log = journal.load(path)
    assert list(log["ticker"]) == ["AAA"] * 3
    assert set(log["config_hash"]) == {config_hash(CFG)}
    assert log["scored_at"].isna().all()


def test_outcomes_are_filled_only_after_the_horizon(tmp_path):
    path = tmp_path / "journal.csv.gz"
    signal_df = frame(60, drift=0.01)
    journal.record([item("AAA", signal_df)], CFG, "1d", path)
    bar = signal_df.index[-1]

    def loader_upto(extra: int):
        def loader(ticker, period, interval):
            n = 60 + extra
            return (frame(n, drift=0.01) if ticker == "AAA" else frame(n, drift=0.002)), None
        return loader

    fixed = lambda: datetime(2026, 6, 1, tzinfo=UTC)  # noqa: E731
    assert journal.score(path, loader_upto(19), now=fixed) == (0, 1)  # 19 bars after: too early
    assert journal.score(path, loader_upto(20), now=fixed) == (1, 0)
    row = journal.load(path).iloc[0]
    assert pd.Timestamp(row["outcome_date"]) == frame(80).index[79]
    assert pd.Timestamp(row["bar_date"]) == bar
    assert row["ret"] == pytest.approx(np.exp(20 * 0.01) - 1)
    assert row["exc"] == pytest.approx((np.exp(0.2) - 1) - (np.exp(0.04) - 1))
    assert row["first_hit"] == "target"  # +22% within 20 bars against a +20% target
    assert journal.score(path, loader_upto(40), now=fixed) == (0, 0)  # scored once, never rewritten


def test_summary_reports_per_settings_and_compares_with_history(tmp_path):
    path = tmp_path / "journal.csv.gz"
    rng = np.random.default_rng(0)
    rows = []
    for k in range(30):
        exc = rng.normal(0.01, 0.02)
        rows.append({"logged_at": "x", "bar_date": str(pd.Timestamp("2026-01-05") + pd.Timedelta(days=k)),
                     "ticker": f"T{k}", "interval": "1d", "direction": "bullish", "score": 70.0, "entry": 1,
                     "stop": 0.9, "target": 1.2, "market": "SPY", "monea_version": "x", "config_hash": "h1",
                     "horizon": 20, "scored_at": "y", "outcome_date": "z", "ret": exc, "exc": exc,
                     "first_hit": "target" if exc > 0 else "stop"})
    pd.DataFrame(rows).to_csv(path, index=False, compression="gzip")
    cal = {"config_hash": "h1", "horizon": 20, "display": {"bands": [
        {"lo": 60, "hi": 100, "direction": 1, "hit": 0.5}, {"lo": -100, "hi": 60, "direction": 0, "hit": None}]}}
    (g,) = journal.summary(path, cal, runs=200)
    assert g.logged == g.scored == 30
    assert g.hit == pytest.approx(np.mean([r["exc"] > 0 for r in rows]))
    assert g.hit_ci is not None and g.hit_ci[0] <= g.hit <= g.hit_ci[1]
    assert g.history_expected == 0.5
    assert "went the signalled way" in journal.summary_text([g], "h1")


def test_scan_writes_the_demo_journal_only_and_can_be_switched_off(tmp_path, monkeypatch):
    from monea.cli import main

    monkeypatch.setenv("MONEA_HOME", str(tmp_path))
    tickers = [f"DEMO{k}" for k in range(12)]
    assert main(["scan", *tickers, "--demo", "--no-html", "--no-journal"]) == 0
    assert not journal.journal_path(True).exists()
    assert main(["scan", *tickers, "--demo", "--no-html"]) == 0
    assert not journal.journal_path(False).exists()  # synthetic prices never reach the real journal
    if journal.journal_path(True).exists():
        assert len(journal.load(journal.journal_path(True))) >= 1
    assert main(["journal", "--demo"]) == 0
    assert main(["journal", "score", "--demo"]) == 0


def _pending(path, bar_date: str, horizon: int = 20, market: str = "SPY") -> None:
    pd.DataFrame([{"logged_at": "x", "bar_date": bar_date, "ticker": "AAA", "interval": "1d",
                   "direction": "bullish", "score": 70.0, "entry": 100.0, "stop": 90.0, "target": 120.0,
                   "market": market, "monea_version": "x", "config_hash": "h1", "horizon": horizon}]
                 ).to_csv(path, index=False, compression="gzip")


def test_missing_benchmark_keeps_the_signal_pending(tmp_path):
    path = tmp_path / "journal.csv.gz"
    _pending(path, str(frame(60).index[-1].date()))

    def loader(ticker, period, interval):
        if ticker == "SPY":
            raise RuntimeError("benchmark download failed")
        return frame(100), None

    assert journal.score(path, loader) == (0, 1)  # not finalised without the return beyond the market
    assert journal.load(path)["scored_at"].isna().all()


def test_old_pending_signals_fetch_enough_history(tmp_path):
    path = tmp_path / "journal.csv.gz"
    _pending(path, "2016-03-01")
    periods = []

    def loader(ticker, period, interval):
        periods.append(period)
        return frame(3000, start="2015-01-01"), None

    assert journal.score(path, loader, now=lambda: datetime(2026, 12, 9, tzinfo=UTC)) == (1, 0)
    assert set(periods) == {"max"}


def test_outcomes_at_different_horizons_are_never_pooled(tmp_path):
    path = tmp_path / "journal.csv.gz"
    rows = []
    for hz in (10, 20):
        for k in range(3):
            rows.append({"logged_at": "x", "bar_date": f"2026-01-0{k + 5}", "ticker": f"T{k}", "interval": "1d",
                         "direction": "bullish", "score": 70.0, "entry": 1, "stop": 0.9, "target": 1.2,
                         "market": "SPY", "monea_version": "x", "config_hash": "h1", "horizon": hz,
                         "scored_at": "y", "outcome_date": "z", "ret": 0.01, "exc": 0.01, "first_hit": "neither"})
    pd.DataFrame(rows).to_csv(path, index=False, compression="gzip")
    cal = {"config_hash": "h1", "horizon": 20, "display": {"bands": [{"lo": -100, "hi": 100, "direction": 1,
                                                                        "hit": 0.5}]}}
    groups = {g.horizon: g for g in journal.summary(path, cal, runs=50)}
    assert set(groups) == {10, 20} and groups[10].scored == groups[20].scored == 3
    assert groups[20].history_expected == 0.5 and groups[10].history_expected is None


def test_score_json_output_is_valid_json(tmp_path, monkeypatch, capsys):
    import json

    from monea.cli import main

    monkeypatch.setenv("MONEA_HOME", str(tmp_path))
    assert main(["journal", "score", "--demo", "--json"]) == 0
    json.loads(capsys.readouterr().out)

"""On-disk data cache: hits, incremental refresh, adjustment changes, full refresh, corruption."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monea.data.cache import CachedProvider, cache_info, clear_cache
from monea.data.providers import load_ohlcv


class Clock:
    def __init__(self, t: str):
        self.t = pd.Timestamp(t, tz="UTC")

    def __call__(self) -> pd.Timestamp:
        return self.t

    def advance(self, **kw) -> None:
        self.t += pd.Timedelta(**kw)


class FakeYahoo:
    """Daily bars up to the clock's date; records every request; can re-adjust history."""

    def __init__(self, clock: Clock, multi_index: bool = True):
        self.clock = clock
        self.calls: list[tuple[str, str, str]] = []
        self.adjust = 1.0
        self.multi_index = multi_index

    def fetch(self, ticker, period, interval):
        self.calls.append((ticker, period, interval))
        end = self.clock().tz_localize(None).normalize()
        days = {"1mo": 31, "2y": 731, "5y": 1827, "1y": 366}[period]
        idx = pd.bdate_range(end=end, periods=int(days * 252 / 365))
        base = 100 + np.arange(len(idx), dtype=float) * 0  # constant shape...
        close = (base + (idx - pd.Timestamp("2020-01-01")).days * 0.01) * self.adjust  # ...deterministic by date
        df = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                           "Volume": 1000.0}, index=idx)
        if self.multi_index:
            df.columns = pd.MultiIndex.from_tuples([(c, ticker) for c in df.columns])
        return df


@pytest.fixture
def setup(tmp_path):
    clock = Clock("2026-12-07 22:00")
    yahoo = FakeYahoo(clock)
    return clock, yahoo, CachedProvider(yahoo, tmp_path, now=clock)


def test_first_call_downloads_second_is_served_from_disk(setup):
    clock, yahoo, cache = setup
    a = cache.fetch("PANW", "2y", "1d")
    clock.advance(hours=2)
    b = cache.fetch("PANW", "2y", "1d")
    assert len(yahoo.calls) == 1 and cache.stats.hits == 1
    pd.testing.assert_frame_equal(a, b, check_freq=False)
    assert list(a.columns) == ["Open", "High", "Low", "Close", "Volume"]  # MultiIndex flattened


def test_stale_cache_refreshes_incrementally(setup):
    clock, yahoo, cache = setup
    first = cache.fetch("PANW", "2y", "1d")
    clock.advance(days=3)
    second = cache.fetch("PANW", "2y", "1d")
    assert yahoo.calls[-1] == ("PANW", "1mo", "1d")  # only recent bars re-downloaded
    assert second.index.max() > first.index.max()
    assert second.index.is_unique and second.index.is_monotonic_increasing
    assert cache.stats.incremental == 1


def test_adjustment_change_triggers_full_download(setup):
    clock, yahoo, cache = setup
    cache.fetch("PANW", "2y", "1d")
    clock.advance(days=1)
    yahoo.adjust = 0.98  # a dividend rewrites past adjusted prices
    out = cache.fetch("PANW", "2y", "1d")
    assert yahoo.calls[-1] == ("PANW", "2y", "1d") and cache.stats.full == 2
    assert out["Close"].iloc[0] == pytest.approx(yahoo.fetch("PANW", "2y", "1d")[("Close", "PANW")].iloc[0])


def test_weekly_full_refresh_and_longer_period(setup):
    clock, yahoo, cache = setup
    cache.fetch("PANW", "2y", "1d")
    clock.advance(days=8)
    cache.fetch("PANW", "2y", "1d")
    assert yahoo.calls[-1] == ("PANW", "2y", "1d")
    cache.fetch("PANW", "5y", "1d")  # more history than cached
    assert yahoo.calls[-1] == ("PANW", "5y", "1d")
    n = len(yahoo.calls)
    short = cache.fetch("PANW", "1y", "1d")  # shorter: sliced from cache, no download
    assert len(yahoo.calls) == n
    assert (short.index.max() - short.index.min()).days <= 366


def test_corrupt_file_is_replaced(setup, tmp_path):
    clock, yahoo, cache = setup
    cache.fetch("PANW", "2y", "1d")
    (tmp_path / "1d" / "PANW.csv.gz").write_bytes(b"not gzip")
    out = cache.fetch("PANW", "2y", "1d")
    assert len(yahoo.calls) == 2 and not out.empty


def test_tickers_with_symbols_get_safe_file_names(setup, tmp_path):
    _, _, cache = setup
    cache.fetch("^GSPC", "2y", "1d")
    cache.fetch("../evil", "2y", "1d")
    names = sorted(p.name for p in (tmp_path / "1d").glob("*.csv.gz"))
    assert names == ["^GSPC.csv.gz", "_EVIL.csv.gz"]
    assert all(p.parent == tmp_path / "1d" for p in (tmp_path / "1d").iterdir())


def test_load_ohlcv_uses_cache_by_default(monkeypatch, tmp_path):
    clock = Clock("2026-12-07 22:00")
    yahoo = FakeYahoo(clock)
    monkeypatch.setenv("MONEA_HOME", str(tmp_path))
    monkeypatch.setattr("monea.data.providers.YFinanceProvider", lambda: yahoo)
    load_ohlcv("PANW", "2y", "1d")
    load_ohlcv("PANW", "2y", "1d")
    assert len(yahoo.calls) == 1  # second served from cache
    load_ohlcv("PANW", "2y", "1d", cache=False)
    assert len(yahoo.calls) == 2
    info = cache_info(tmp_path / "cache")
    assert info["series"] == 1 and info["bytes"] > 0
    assert clear_cache(tmp_path / "cache") == 1 and cache_info(tmp_path / "cache")["series"] == 0


def test_timezone_aware_intraday_round_trip(tmp_path):
    clock = Clock("2026-12-07 22:00")

    class Hourly:
        def fetch(self, t, p, i):
            idx = pd.date_range("2026-12-01 14:30", periods=40, freq="h", tz="America/New_York")
            c = np.linspace(10, 12, 40)
            return pd.DataFrame({"Open": c, "High": c + .1, "Low": c - .1, "Close": c, "Volume": 1.0}, index=idx)

    cache = CachedProvider(Hourly(), tmp_path, now=clock)
    a = cache.fetch("X", "5d", "1h")
    b = cache.fetch("X", "5d", "1h")
    assert str(b.index.tz) == "America/New_York"
    assert a.index.equals(b.index)  # same instants and time zone; freq may differ after a round trip


def test_demo_mode_never_touches_the_cache(monkeypatch, tmp_path):
    from monea.data import demo_loader

    monkeypatch.setenv("MONEA_HOME", str(tmp_path))
    demo_loader("DEMO", "1y", "1d")
    assert not (tmp_path / "cache").exists()


def _write_raw(path, header: str | None, body: str = "Date,Open,High,Low,Close,Volume\n2026-12-01,1,2,0.5,1.5,10\n"):
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write((header + "\n" if header else "") + body)


@pytest.mark.parametrize("meta", [
    '{"version": 2, "ticker": "PANW"}',  # required timestamps missing
    '{"version": 2, "ticker": "PANW", "period_days": 731, "full_at": "yesterday", "last_at": "x"}',  # bad values
    '{"version": 2, "ticker": "PANW", "period_days": 731, "full_at": "2026-12-07T00:00:00", '
    '"last_at": "2026-12-07T00:00:00"}',  # timestamps without a timezone
    '[1, 2, 3]',  # not an object
])
def test_malformed_metadata_is_a_cache_miss_not_a_crash(setup, tmp_path, meta):
    _, yahoo, cache = setup
    _write_raw(tmp_path / "1d" / "PANW.csv.gz", "#MONEA " + meta)
    out = cache.fetch("PANW", "2y", "1d")
    assert len(yahoo.calls) == 1 and len(out) > 400  # re-downloaded and replaced


def test_legacy_sidecar_format_is_replaced(setup, tmp_path):
    _, yahoo, cache = setup
    _write_raw(tmp_path / "1d" / "PANW.csv.gz", None)
    (tmp_path / "1d" / "PANW.json").write_text('{"version": 1, "ticker": "PANW"}')
    cache.fetch("PANW", "2y", "1d")
    assert len(yahoo.calls) == 1
    assert not (tmp_path / "1d" / "PANW.json").exists()
    assert sorted(p.name for p in (tmp_path / "1d").iterdir()) == ["PANW.csv.gz"]


def test_data_and_metadata_always_match_under_concurrent_writers(tmp_path):
    """Two 'processes' rewrite the same series with different history lengths while a reader checks."""
    import threading

    clock = Clock("2026-12-07 22:00")
    stop = threading.Event()
    problems: list[str] = []

    def writer(period: str):
        while not stop.is_set():
            # a fresh provider each time = an independent process doing a full download
            CachedProvider(FakeYahoo(clock), tmp_path, now=clock)._full("PANW", period, "1d")

    seen = 0

    def reader():
        nonlocal seen
        import time

        probe = CachedProvider(FakeYahoo(clock), tmp_path, now=clock)
        deadline = time.monotonic() + 10
        while probe._read("PANW", "1d") is None and time.monotonic() < deadline:  # wait for the first write
            time.sleep(0.01)
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            got = probe._read("PANW", "1d")
            if got is None:
                continue
            seen += 1
            df, meta = got
            span = (df.index.max() - df.index.min()).days
            if meta["period_days"] > 1000 and span < 1000:
                problems.append(f"5y metadata with {span} days of data")
            if meta["period_days"] < 400 and span > 400:
                problems.append(f"1y metadata with {span} days of data")

    threads = [threading.Thread(target=writer, args=(p,)) for p in ("5y", "1y")]
    for t in threads:
        t.start()
    reader()
    stop.set()
    for t in threads:
        t.join(10)
    assert seen >= 20, "the reader must actually observe data for this test to mean anything"
    assert problems == []


def test_gui_honours_cache_settings():
    from functools import partial

    from monea.config import DataConfig, MoneaConfig
    from monea.data import demo_loader
    from monea.gui.server import default_loader

    assert default_loader(MoneaConfig()) is load_ohlcv
    off = default_loader(MoneaConfig(data=DataConfig(cache=False)))
    assert isinstance(off, partial) and off.keywords == {"cache": False}
    assert default_loader(MoneaConfig(), no_cache=True).keywords == {"cache": False}
    assert default_loader(MoneaConfig(), demo=True) is demo_loader

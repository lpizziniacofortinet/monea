import numpy as np
import pandas as pd
import pytest

from monea.data import (
    DataProviderError,
    DataValidationError,
    load_ohlcv,
    normalize_columns,
    resample_ohlcv,
    validate_ohlcv,
)
from tests.conftest import ohlcv_from_close


def _multi(df, ticker="AAA", price_first=True):
    cols = [(c, ticker) if price_first else (ticker, c) for c in df.columns]
    out = df.copy()
    out.columns = pd.MultiIndex.from_tuples(cols)
    return out


@pytest.fixture
def base():
    return ohlcv_from_close(np.linspace(10, 20, 30), wick=0.1)


@pytest.mark.parametrize("price_first", [True, False])
def test_multiindex_single_ticker_is_flattened(base, price_first):
    out = normalize_columns(_multi(base, price_first=price_first))
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    pd.testing.assert_series_equal(out["Close"], base["Close"])


def test_multiindex_multiple_tickers_requires_selection(base):
    both = pd.concat([_multi(base, "AAA"), _multi(base * 2, "BBB")], axis=1)
    with pytest.raises(DataValidationError):
        normalize_columns(both)
    out = normalize_columns(both, ticker="BBB")
    assert out["Close"].iloc[0] == pytest.approx(base["Close"].iloc[0] * 2)


def test_lowercase_columns_and_missing_volume(base):
    raw = base.drop(columns="Volume").rename(columns=str.lower)
    df, rep = validate_ohlcv(raw)
    assert (df["Volume"] == 0).all()
    assert any("Volume" in i for i in rep.issues)


def test_duplicates_unsorted_and_invalid_rows(base):
    raw = pd.concat([base.iloc[[5]], base]).iloc[::-1]  # duplicate + reversed order
    raw.iloc[3, raw.columns.get_loc("Close")] = np.nan
    raw.iloc[4, raw.columns.get_loc("Low")] = -1.0
    raw.iloc[6, raw.columns.get_loc("High")] = 0.5  # High below body
    df, rep = validate_ohlcv(raw)
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert len(df) == len(base) - 3
    assert len(rep.issues) == 4
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1)).all()


@pytest.mark.parametrize("bad", [np.inf, -np.inf, -5.0])
def test_non_finite_or_negative_volume_dropped(base, bad):
    raw = base.copy()
    raw.iloc[-1, raw.columns.get_loc("Volume")] = bad  # on the latest bar
    df, rep = validate_ohlcv(raw)
    assert len(df) == len(base) - 1
    assert np.isfinite(df["Volume"]).all() and (df["Volume"] >= 0).all()
    assert any("volume" in i for i in rep.issues)


def test_empty_and_all_invalid_raise(base):
    with pytest.raises(DataValidationError):
        validate_ohlcv(pd.DataFrame())
    bad = base.copy()
    bad["Close"] = 0.0
    with pytest.raises(DataValidationError):
        validate_ohlcv(bad)


def test_missing_required_column_raises(base):
    with pytest.raises(DataValidationError):
        validate_ohlcv(base.drop(columns="Low"))


class FakeProvider:
    def __init__(self, df=None, exc=None):
        self.df, self.exc, self.calls = df, exc, []

    def fetch(self, ticker, period, interval):
        self.calls.append((ticker, period, interval))
        if self.exc:
            raise self.exc
        return self.df


def test_load_ohlcv_resamples_4h():
    idx = pd.date_range("2024-01-01 00:00", periods=16, freq="h")
    hourly = ohlcv_from_close(np.arange(1, 17, dtype=float)).set_axis(idx)
    prov = FakeProvider(_multi(hourly))
    df, rep = load_ohlcv("AAA", "1mo", "4h", provider=prov)
    assert prov.calls == [("AAA", "1mo", "1h")]
    assert len(df) == 4
    first = df.iloc[0]
    assert first["Open"] == 1 and first["Close"] == 4 and first["Volume"] == 4000
    assert first["High"] == hourly["High"].iloc[:4].max()


def test_load_ohlcv_propagates_provider_errors():
    with pytest.raises(DataProviderError):
        load_ohlcv("X", provider=FakeProvider(exc=DataProviderError("down")))
    with pytest.raises(ValueError):
        load_ohlcv("X", interval="3m", provider=FakeProvider())


def test_4h_bars_line_up_whatever_the_time_zone_of_the_data():
    days = pd.bdate_range("2026-12-01", periods=5, tz="America/New_York")
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=h)
                            for d in days for h in range(7)])
    idx = idx.delete(9)  # a missing hourly bar must not shift the rest of that day
    n = len(idx)
    df = pd.DataFrame({"Open": np.arange(n, dtype=float), "High": np.arange(n) + 1.0, "Low": np.arange(n) - 1.0,
                       "Close": np.arange(n) + 0.5, "Volume": 1.0}, index=idx)
    ny = resample_ohlcv(df, "4h")
    utc = resample_ohlcv(df.tz_convert("UTC"), "4h")
    assert ny.index.equals(utc.index.tz_convert("America/New_York"))
    assert set(ny.index.strftime("%H:%M")) == {"09:30", "13:30"}
    assert len(ny) == 10
    pd.testing.assert_frame_equal(ny.reset_index(drop=True), utc.reset_index(drop=True))


def test_4h_grid_survives_a_missing_opening_bar_and_daylight_saving():
    # Hourly bars 09:30-15:30 New York time over the March DST change, delivered in UTC.
    days = pd.bdate_range("2026-02-23", "2026-03-20")
    idx = pd.DatetimeIndex([pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30 + 60 * h)
                            for d in days for h in range(7)])
    gap_day = pd.Timestamp("2026-03-04", tz="America/New_York")
    idx = idx[~((idx.normalize() == gap_day) & (idx.hour == 9))]  # that day's 09:30 bar is missing
    n = len(idx)
    df = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": np.arange(n, dtype=float),
                       "Volume": 1.0}, index=idx.tz_convert("UTC"))
    bars = resample_ohlcv(df, "4h").index.tz_convert("America/New_York")
    assert set(bars.strftime("%H:%M")) == {"09:30", "13:30"}  # same grid before and after the change
    gap = bars[bars.normalize() == gap_day]
    assert list(gap.strftime("%H:%M")) == ["09:30", "13:30"]  # first bucket keeps its slot, one bar short

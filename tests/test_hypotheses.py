"""Pre-registered hypotheses (#33): verdict rules exactly as in docs/PREREGISTRATION.md."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from monea import hypotheses as hyp

LATER = date(2030, 1, 1)


def synthetic(edge: float, n_tickers: int = 12, n_dates: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_dates)
    rows = []
    for k in range(n_tickers):
        mom = rng.normal(0, 0.2, n_dates)
        rev = rng.normal(0, 0.05, n_dates)
        noise = rng.normal(0, 0.05, n_dates)
        rows.append(pd.DataFrame({"ticker": f"T{k}", "date": dates, "mom": mom, "rev": rev,
                                  "fwd_20": edge * rev + noise, "fwd_60": edge * 0.3 * mom + noise,
                                  "fwd_120": noise}))
    return pd.concat(rows, ignore_index=True)


def harmonic(share: float, n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n)
    up = rng.random(n) < share
    return pd.DataFrame({"ticker": "T", "date": dates, "cat_harmonic": 0.8,
                         "fwd_20": np.where(up, 0.02, -0.02)})


B_LIKE = hyp.TestSet("X", "test", ("T",), "2016-01-04", "2025-12-31", None, "test")
A_LIKE = hyp.TestSet("Y", "test", ("T",), "2026-01-02", "2026-12-31", date(2027, 4, 1), "test")


def test_planted_effects_pass_and_noise_fails():
    good = hyp.evaluate(synthetic(edge=0.5), harmonic(0.7), B_LIKE, LATER, runs=200)["results"]
    assert [good[k]["verdict"] for k in ("H1", "H2", "H3")] == ["pass", "pass", "pass"]
    assert good["H3"]["ci"][0] > 0.5
    bad = hyp.evaluate(synthetic(edge=0.0, seed=3), harmonic(0.5, seed=4), B_LIKE, LATER, runs=200)["results"]
    assert [bad[k]["verdict"] for k in ("H1", "H2", "H3")] == ["fail", "fail", "fail"]
    assert bad["H1_120"]["verdict"] == "reported only"


def test_set_a_is_interim_until_it_decides():
    early = hyp.evaluate(synthetic(edge=0.5), harmonic(0.7), A_LIKE, date(2027, 3, 31), runs=100)
    assert early["interim"] and {r["verdict"] for k, r in early["results"].items() if k != "H1_120"} == {"interim"}
    late = hyp.evaluate(synthetic(edge=0.5), harmonic(0.7), A_LIKE, date(2027, 4, 1), runs=100)
    assert not late["interim"] and late["results"]["H1"]["verdict"] == "pass"


def test_too_few_cases_or_dates_is_insufficient_never_pass():
    few = hyp.evaluate(synthetic(edge=0.5, n_dates=150), harmonic(0.9, n=20), B_LIKE, LATER, runs=100)["results"]
    assert few["H1"]["verdict"] == "insufficient"  # 150 dates < three 60-bar blocks
    assert few["H2"]["verdict"] != "insufficient"  # 150 >= three 20-bar blocks
    assert few["H3"]["verdict"] == "insufficient" and few["H3"]["value"] is None


def test_price_features_use_only_the_past_and_outcomes_only_the_future():
    idx = pd.bdate_range("2014-01-01", periods=900)
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))), index=idx)
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))), index=idx)
    full = hyp.price_rows("T", close, spy, "2015-06-01", "2016-12-31")
    cut = idx[600]
    short = hyp.price_rows("T", close[:cut], spy[:cut], "2015-06-01", "2016-12-31")
    common = full["date"] <= cut
    pd.testing.assert_series_equal(full.loc[common, "mom"].reset_index(drop=True),
                                   short["mom"].reset_index(drop=True), check_names=False)
    t = full.index[full["date"] == idx[400]][0]
    exp = (close.iloc[460] / close.iloc[400] - 1) - (spy.iloc[460] / spy.iloc[400] - 1)
    assert full.at[t, "fwd_60"] == pytest.approx(exp)
    exp_mom = (np.log(close.iloc[379]) - np.log(close.iloc[148])) - (np.log(spy.iloc[379]) - np.log(spy.iloc[148]))
    assert full.at[t, "mom"] == pytest.approx(exp_mom)


def test_registered_test_sets_match_the_registration():
    a, b = hyp.TEST_SETS
    assert len(a.tickers) == 64 and a.start == "2026-01-02" and a.decides_from == date(2027, 4, 1)
    assert set(b.tickers) == {"MMM", "AXP", "DD", "IBM", "TRV", "RTX"} and b.decides_from is None
    text = open("docs/PREREGISTRATION.md", encoding="utf-8").read()
    assert "2027-04-01" in text and "MMM, AXP, DD, IBM, TRV and RTX" in text


def test_command_runs_on_demo_prices():
    from monea.cli import main

    assert main(["hypotheses", "--demo", "--set", "B", "--jobs", "1", "--json"]) == 0


def test_an_incomplete_registered_set_gets_no_verdict():
    gaps = {"DD": "history starts 2019-04-02"}
    r = hyp.evaluate(synthetic(edge=0.5), harmonic(0.7), B_LIKE, LATER, runs=100, incomplete=gaps)
    assert {r["results"][k]["verdict"] for k in ("H1", "H2", "H3")} == {"insufficient"}
    assert r["results"]["H1"]["value"] is not None  # figures still shown
    assert "Incomplete set" in hyp.text({"registration": "x", "run_on": "y", "sets": [r]})


def test_coverage_gaps_find_missing_late_and_ended_histories():
    s = hyp.TestSet("Z", "t", ("OK", "LATE", "ENDED", "GONE"), "2016-01-04", "2025-12-31", None, "t")
    full = pd.DataFrame({"Close": 1.0}, index=pd.bdate_range("2014-01-01", "2025-12-31"))
    frames = {"OK": full, "LATE": full[full.index >= "2019-04-02"], "ENDED": full[full.index <= "2020-04-01"]}
    gaps = hyp.coverage_gaps(frames, {"GONE": "404"}, s, pd.Timestamp("2026-12-08"))
    assert set(gaps) == {"LATE", "ENDED", "GONE"}
    assert "starts 2019-04-02" in gaps["LATE"] and "ends 2020-04-01" in gaps["ENDED"]

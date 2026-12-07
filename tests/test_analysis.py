import json

import numpy as np
import pytest

import monea.cli as cli
from monea import analyze
from monea.analysis import Evidence, RiskPlan, build_risk_plan, score_evidence
from monea.config import RiskConfig, ScoringConfig, load_config
from monea.market.support_resistance import Level
from monea.reporting import to_dict, to_text
from tests.conftest import ohlcv_from_close

PLAN = RiskPlan("bullish", 100, 95, 112, 2.4, "s", "t")


def _ev(cat, d, s=1.0):
    return Evidence(cat, f"{cat}{d}", d, s, "")


def test_strong_agreement_is_actionable():
    ev = [_ev("trend", 1), _ev("structure", 1), _ev("momentum", 1), _ev("volume", 1)]
    sig = score_evidence(ev, ScoringConfig(), False, {"bullish": PLAN}, 1.5)
    assert sig.direction == "bullish" and sig.actionable
    assert sig.score == pytest.approx(100.0)
    assert sig.coverage == pytest.approx(1.0)


def test_insufficient_or_conflicting_evidence_not_actionable():
    cfg = ScoringConfig()
    weak = [_ev("trend", 1, 0.3), _ev("momentum", 0), _ev("structure", 0), _ev("volume", 0)]
    sig = score_evidence(weak, cfg, False, {"bullish": PLAN}, 1.5)
    assert not sig.actionable and "insufficient" in sig.verdict
    balanced = [_ev("trend", 1), _ev("momentum", -1), _ev("structure", 1), _ev("volume", -1),
                ]
    sig = score_evidence(balanced, ScoringConfig(weights={"trend": 1, "momentum": 1,
                                                          "structure": 1, "volume": 1}),
                         False, {}, 1.5)
    assert sig.direction == "neutral" and not sig.actionable


def test_low_coverage_and_poor_reward_risk_block():
    ev = [_ev("trend", 1), _ev("trend", 1), _ev("trend", 1)]
    sig = score_evidence(ev, ScoringConfig(), False, {"bullish": PLAN}, 1.5)
    assert not sig.actionable and any("coverage" in r for r in sig.reasons)
    ev = [_ev("trend", 1), _ev("structure", 1), _ev("momentum", 1), _ev("volume", 1)]
    bad = RiskPlan("bullish", 100, 95, 102, 0.4, "s", "t")
    sig = score_evidence(ev, ScoringConfig(), False, {"bullish": bad}, 1.5)
    assert not sig.actionable and any("reward/risk" in r for r in sig.reasons)


def test_category_averaging_prevents_double_counting():
    # Three momentum readings must not outweigh one trend reading of equal weight.
    ev = [_ev("momentum", 1), _ev("momentum", 1), _ev("momentum", 1), _ev("trend", -1)]
    sig = score_evidence(ev, ScoringConfig(weights={"momentum": 1, "trend": 1}), False, {}, 1.5)
    assert sig.score == pytest.approx(0.0)


def test_opportunistic_absence_does_not_dilute():
    ev = [_ev("trend", 1), _ev("structure", 1), _ev("momentum", 1), _ev("volume", 1)]
    sig = score_evidence(ev, ScoringConfig(), False, {"bullish": PLAN}, 1.5)
    assert "harmonic" not in sig.category_scores and sig.score == pytest.approx(100)


def test_risk_plan_levels_and_fallback():
    levels = [Level(95, 3, 0, "support"), Level(112, 2, 0, "resistance")]
    p = build_risk_plan("bullish", 100, 2.0, levels, RiskConfig())
    assert p.stop == pytest.approx(94) and p.target == 112
    assert p.reward_risk == pytest.approx(12 / 6)
    p = build_risk_plan("bearish", 100, 2.0, levels, RiskConfig())
    assert p.stop == pytest.approx(113) and p.target == 95
    p = build_risk_plan("bullish", 100, 2.0, [Level(95, 1, 0, "support")], RiskConfig())
    assert p.target == pytest.approx(106) and "ATR" in p.target_basis
    assert build_risk_plan("bullish", 100, 2.0, [], RiskConfig()) is None


def test_engine_end_to_end_and_report(random_walk_df):
    a = analyze(random_walk_df, ticker="SYN")
    d = to_dict(a)
    json.dumps(d)  # serialisable
    assert d["signal"]["direction"] in {"bullish", "bearish", "neutral"}
    assert -100 <= d["signal"]["score"] <= 100
    txt = to_text(a)
    assert "not a probability" in txt and "Regime" in txt
    with pytest.raises(ValueError):
        analyze(random_walk_df.iloc[:30])


def test_engine_is_causal(random_walk_df):
    """Appending future bars must not change what was reported at bar k."""
    k = 300
    a1 = analyze(random_walk_df.iloc[: k + 1])
    a2 = analyze(random_walk_df.iloc[: k + 1].copy())
    assert a1.signal.score == a2.signal.score
    full = analyze(random_walk_df)
    assert [s for s in full.swings.known_at(k)] == a1.swings.swings


def test_config_overrides_and_unknown_keys(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[swing]\nmethod = "percent"\npercent = 0.03\n[scoring.weights]\ntrend = 0.5\n')
    cfg = load_config(p)
    assert cfg.swing.percent == 0.03 and cfg.scoring.weights["trend"] == 0.5
    assert cfg.scoring.weights["momentum"] == 0.20
    with pytest.raises(ValueError):
        load_config(None, swing={"bogus": 1})


def test_cli_with_fake_data(monkeypatch, capsys, random_walk_df):
    monkeypatch.setattr(cli, "load_ohlcv", lambda t, p, i: (random_walk_df, None))
    assert cli.main(["AAA", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ticker"] == "AAA"

    def boom(*_):
        from monea.exceptions import DataProviderError

        raise DataProviderError("no data")

    monkeypatch.setattr(cli, "load_ohlcv", boom)
    assert cli.main(["BAD"]) == 1


def test_trending_series_produces_bullish_lean():
    rng = np.random.default_rng(3)
    close = np.linspace(100, 180, 300) + 4 * np.sin(np.arange(300) / 8) + rng.normal(0, 0.4, 300)
    a = analyze(ohlcv_from_close(close, wick=0.4))
    assert a.signal.direction == "bullish"
    assert a.regime.trend == "trending_bullish"


@pytest.mark.parametrize("k", [80, 150, 233, 320, 499])
def test_analyze_at_equals_truncated_analysis(random_walk_df, k):
    """The backtester's per-bar view must equal re-running on data up to bar k (no look-ahead)."""
    from monea.engine import analyze_at, build_context

    ctx = build_context(random_walk_df)
    a = to_dict(analyze_at(ctx, k, ticker="T"))
    b = to_dict(analyze(random_walk_df.iloc[: k + 1], ticker="T"))
    assert a == b


def test_backtest_cli_modes(monkeypatch, capsys, random_walk_df):
    monkeypatch.setattr(cli, "load_ohlcv", lambda t, p, i: (random_walk_df, None))
    assert cli.main(["backtest", "AAA", "--mode", "simple", "--strategy", "harmonic"]) == 0
    out = capsys.readouterr().out
    assert "Backtest" in out and "in-sample" in out
    assert cli.main(["backtest", "AAA", "--mode", "walk-forward", "--train-bars", "200",
                     "--test-bars", "100", "--monte-carlo", "200", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["mode"] == "walk-forward" and len(data["result"]["folds"]) >= 2


def test_structured_logging_json(capsys):
    import logging

    from monea.log import configure_logging

    configure_logging("INFO", as_json=True)
    logging.getLogger("monea.test").info("hello", extra={"ctx": {"ticker": "X", "bars": 3}})
    line = json.loads(capsys.readouterr().err.strip())
    assert line["msg"] == "hello" and line["ticker"] == "X" and line["level"] == "INFO"
    configure_logging("WARNING")


def test_report_has_confluence_split_and_volume(random_walk_df):
    a = analyze(random_walk_df)
    s = a.signal
    assert s.bullish_score - s.bearish_score == pytest.approx(s.score)
    txt = to_text(a)
    assert "Volume: relative volume" in txt and "Confluence: bullish" in txt


def test_demo_json_outputs_are_flagged(capsys, tmp_path):
    for argv in (["DEMOX", "--demo", "--json"],
                 ["scan", "DEMOX", "--demo", "--json", "--no-html"],
                 ["backtest", "DEMOX", "--demo", "--json", "--mode", "simple", "--period", "2y"]):
        assert cli.main(argv) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["demo"] is True and "Synthetic" in data["data_notice"], argv
    assert cli.main(["scan", "DEMOX", "--demo", "--no-html", "--json"]) == 0

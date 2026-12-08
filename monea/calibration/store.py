"""Save a calibration, and show its record only while it still describes the current settings."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from monea import __version__
from monea.config import MoneaConfig
from monea.paths import monea_home


def calibration_path(demo: bool = False) -> Path:
    """Real and synthetic calibrations live in separate files so they can never be mixed up."""
    return monea_home() / ("calibration-demo.json" if demo else "calibration.json")


def config_hash(cfg: MoneaConfig, weights: dict[str, float] | None = None) -> str:
    """Hash of every setting that changes the score or its outcome (not the period, cache or backtest)."""
    if weights is not None:
        cfg = replace(cfg, scoring=replace(cfg.scoring, weights=dict(weights)))
    payload = {"interval": cfg.data.interval, "swing": asdict(cfg.swing), "harmonic": asdict(cfg.harmonic),
               "regime": asdict(cfg.regime), "risk": asdict(cfg.risk), "relative": asdict(cfg.relative),
               "scoring": {**asdict(cfg.scoring),
                           "weights": {k: float(v) for k, v in sorted(cfg.scoring.weights.items())}},
               "horizon": cfg.calibration.horizon}
    text = json.dumps(payload, sort_keys=True, default=list)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def json_ready(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_ready(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalars
        return json_ready(obj.item())
    return obj


def save_calibration(result: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".calibration-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(json_ready(result), fh, indent=1, allow_nan=False)
    os.replace(tmp, path)
    return path


def load_calibration(
    cfg: MoneaConfig, demo: bool = False, path: Path | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """``(calibration, None)`` if it matches the current settings, else ``(None, why not)``.

    No file at all returns ``(None, None)``: nothing to say.
    """
    path = path or calibration_path(demo)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError):
        return None, f"calibration file {path} is unreadable; run 'monea calibrate' again"
    if not isinstance(data, dict) or "display" not in data or "config_hash" not in data:
        return None, f"calibration file {path} is not in the expected format; run 'monea calibrate' again"
    if bool(data.get("demo")) != demo:
        return None, "calibration was made from a different data source"
    if data.get("monea_version") != __version__:
        return None, (f"calibration was made with Monea {data.get('monea_version')}; "
                      "run 'monea calibrate' again")
    if data["config_hash"] != config_hash(cfg):
        if data.get("decision", {}).get("changed"):
            return None, ("calibration recommends different weights than your settings use; "
                          "see 'monea calibrate' for the [scoring.weights] to apply")
        return None, "calibration was made with different settings; run 'monea calibrate' again"
    return data, None


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def historical_line(cal: dict[str, Any], score: float) -> str | None:
    """One sentence of history for the score band ``score`` falls in. Never phrased as a probability."""
    disp = cal.get("display") or {}
    bands = disp.get("bands") or []
    band = next((b for b in bands if b["lo"] <= score < b["hi"]), None)
    if band is None and bands and score >= bands[-1]["lo"]:
        band = bands[-1]
    if band is None:
        return None
    h = cal.get("horizon", 20)
    where = ("In the " + disp["label"]) if disp.get("holdout_only") else f"Historically ({disp['label']}"
    head = (f"{where} ({disp.get('n_tickers', 0)} tickers, n = {band['n']})" if disp.get("holdout_only")
            else f"{where}, {disp.get('n_tickers', 0)} tickers, n = {band['n']})")
    rng = f"scores {band['lo']:+.0f} to {band['hi']:+.0f}"
    if not band.get("sufficient"):
        return f"{head}: insufficient sample for {rng}."
    if band["direction"]:
        lo, hi = band.get("hit_ci") or [None, None]
        return (f"{head}: the {h}-bar return beyond the market went this way {_pct(band['hit'])} of the time "
                f"(95% CI {_pct(lo)}–{_pct(hi)}) for {rng}. History, not a probability for the next move.")
    lo, hi = band.get("mean_ci") or [None, None]

    def sp(v: float | None) -> str:
        return "n/a" if v is None else f"{v:+.1%}"

    return (f"{head}: for {rng} the {h}-bar return beyond the market averaged {sp(band['mean'])} "
            f"(95% CI {sp(lo)} to {sp(hi)}). History, not a probability for the next move.")

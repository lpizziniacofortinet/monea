"""Text and self-contained HTML reports for a calibration result (``monea calibrate``)."""

from __future__ import annotations

import html
import math
from typing import Any

from monea.reporting.report import DISCLAIMER

CATEGORY_NAMES = {
    "score": "Overall score", "trend": "Trend", "structure": "Market structure", "momentum": "Momentum",
    "harmonic": "Harmonic patterns", "volume": "Volume", "mean_reversion": "Mean reversion",
    "relative": "Relative strength",
}


def _ok(v: Any) -> bool:
    return isinstance(v, int | float) and math.isfinite(v)


def _pct(v: Any, digits: int = 0) -> str:
    return f"{v:.{digits}%}" if _ok(v) else "n/a"


def _spct(v: Any, digits: int = 1) -> str:
    return f"{v:+.{digits}%}" if _ok(v) else "n/a"


def _ic(v: Any) -> str:
    return f"{v:+.3f}" if _ok(v) else "n/a"


def _band_name(b: dict[str, Any]) -> str:
    return f"{b['lo']:+.0f} to {b['hi']:+.0f}"


def _ci(c: Any, fmt=_pct) -> str:
    if not c or len(c) != 2:
        return "n/a"
    return f"{fmt(c[0])} to {fmt(c[1])}" if fmt is not _pct else f"{fmt(c[0])}–{fmt(c[1])}"


def _lost(lost: dict[str, str]) -> str:
    return "; ".join(f"{t} ({why})" for t, why in lost.items())


def weights_toml(weights: dict[str, float]) -> str:
    return "[scoring.weights]\n" + "\n".join(f"{k} = {v:g}" for k, v in weights.items())


def calibration_text(r: dict[str, Any]) -> str:
    d, dec, w = r["display"], r["decision"], r["weights"]
    h = r["horizon"]
    per = r["periods"]
    lines = [f"# Monea calibration{' (synthetic demo data, not real prices)' if r.get('demo') else ''}",
             f"{r.get('n_tickers', d.get('n_tickers'))} tickers, {r.get('n_rows', 0):,} bar evaluations; "
             f"outcome = {h}-bar return beyond {r.get('market', 'the market')}",
             f"Periods: development {per['development'][0]}..{per['development'][1]}, selection "
             f"{per['selection'][0]}..{per['selection'][1]}, holdout {per['holdout'][0]}..{per['holdout'][1]}; "
             f"embargo {per['embargo_bars']} bars at each boundary",
             *([f"Universe: {r['universe_rule']}"] if r.get("universe_rule") else []),
             *([f"Missing or partial: {_lost(r['lost'])}"] if r.get("lost") else []),
             f"Bias: {r['survivorship']}", "",
             "## Decision (made on development and selection only)",
             f"- {dec['reason'][0].upper()}{dec['reason'][1:]}.",
             f"- Selection rank correlation: current {_ic(dec['ic_current'])}, tuned {_ic(dec['ic_tuned'])}, "
             f"difference {_ic(dec['difference'])} (95% CI {_ci(dec['difference_ci'], _ic)})"]
    if r.get("walk_forward"):
        lines += ["", "## Walk-forward inside development (each year scored with weights fitted before it)",
                  f"{'year':<6}{'n':>8}{'tuned':>9}{'current':>9}"]
        lines += [f"{x['year']:<6}{x['n']:>8}{_ic(x['ic_tuned']):>9}{_ic(x['ic_current']):>9}"
                  for x in r["walk_forward"]]
    lines += ["", "## Weights", f"{'category':<16}{'current':>9}{'tuned':>9}{'shipped':>9}"]
    lines += [f"{c:<16}{w['current'][c]:>9.3f}{w['tuned'][c]:>9.3f}{w['shipped'][c]:>9.3f}" for c in w["current"]]
    lines += ["", f"## Record shown next to scores: {d['label']}"
              + (" (only the holdout, because settings were chosen from the data)" if d.get("holdout_only") else ""),
              f"{'score band':<14}{'n':>7}{'went that way':>15}{'95% CI':>13}{'mean beyond mkt':>17}  note"]
    for b in d["bands"]:
        note = "insufficient sample" if not b["sufficient"] else ("survives BH" if b.get("significant") else "")
        hit = _pct(b["hit"]) if b["direction"] else "-"
        ci = _ci(b["hit_ci"]) if b["direction"] else "-"
        lines.append(f"{_band_name(b):<14}{b['n']:>7}{hit:>15}{ci:>13}{_spct(b['mean']):>17}  {note}")
    lines += ["", f"## Rank correlation with the {h}-bar outcome ({d['label']})",
              f"{'category':<20}{'n':>8}{'IC':>9}{'95% CI':>20}  note"]
    for c, v in d["ic"].items():
        note = "insufficient sample" if not v["sufficient"] else ("survives BH" if v.get("significant") else "")
        lines.append(f"{CATEGORY_NAMES.get(c, c):<20}{v['n']:>8}{_ic(v['ic']):>9}{_ci(v['ci'], _ic):>20}  {note}")
    lines += ["", "## Harmonic patterns (their own table; counts are small)"]
    for x in d["harmonic"]:
        lines.append(f"- {x['direction']}: n = {x['n']}, " + (
            "insufficient sample" if not x["sufficient"] else
            f"went that way {_pct(x['hit'])} (95% CI {_ci(x['hit_ci'])})"))
    fh = d["first_hit"]
    lines += ["", f"## Actionable signals: target or stop first, within {fh['window']} bars (current settings)",
              (f"- n = {fh['n']}: target first {_pct(fh['target_first'])} (95% CI {_ci(fh['ci'])}), stop first "
               f"{_pct(fh['stop_first'])}" if fh["sufficient"] else f"- n = {fh['n']}: insufficient sample")]
    if dec["changed"]:
        lines += ["", "## To use the shipped weights",
                  "The historical record appears next to scores only when your settings match. Add this to your "
                  "config file (see config/default.toml):", "", weights_toml(w["shipped"])]
    lines += ["", f"_Everything above describes the past. It is not a probability for the next move. {DISCLAIMER}_"]
    return "\n".join(lines)


# --- HTML -------------------------------------------------------------------------------------------

_CSS = """
:root { color-scheme: light dark;
  --ground:#edf1f5; --sheet:#fff; --ink:#1c2633; --ink-2:#4f5b6b; --ink-3:#7c8796; --rule:#d6dde5;
  --rule-soft:#e7ecf1; --bull:#257de0; --bear:#e8641f; --neutral:#8592a1; }
@media (prefers-color-scheme: dark) { :root {
  --ground:#17202b; --sheet:#1e2935; --ink:#e8edf2; --ink-2:#b2bdc9; --ink-3:#8592a1; --rule:#33414f;
  --rule-soft:#2a3643; --bull:#5aa2f0; --bear:#f5884a; --neutral:#8592a1; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--ground); color:var(--ink);
  font: 15px/1.5 "Segoe UI", system-ui, -apple-system, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 28px 20px 60px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 0 0 8px; }
.sub { color: var(--ink-2); margin: 0 0 18px; max-width: 75ch; }
section { background: var(--sheet); border: 1px solid var(--rule); border-radius: 10px; padding: 18px 20px;
  margin: 0 0 16px; }
.lede { font-size: 17px; max-width: 75ch; }
.demo { background: #fff4d6; color: #5c4400; border-radius: 6px; padding: 8px 12px; margin-bottom: 14px; }
@media (prefers-color-scheme: dark) { .demo { background:#4a3b12; color:#f7e2a6; } }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--rule-soft); }
th:first-child, td:first-child { text-align: left; } th { color: var(--ink-2); font-weight: 600; }
.muted { color: var(--ink-3); } .note { color: var(--ink-2); font-size: 13px; max-width: 80ch; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart { overflow-x: auto; } .chart svg { min-width: 680px; }
svg text { fill: var(--ink-2); font-size: 12px; } svg .axis { stroke: var(--rule); }
svg .ref { stroke: var(--ink-3); stroke-dasharray: 4 4; } svg .grid { stroke: var(--rule-soft); }
.legend { display:flex; gap:18px; flex-wrap:wrap; color:var(--ink-2); font-size:13px; margin:6px 0 0; }
.sw { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:-1px; }
details summary { cursor: pointer; color: var(--ink-2); margin-top: 8px; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
pre { background: var(--ground); padding: 10px 12px; border-radius: 6px; overflow-x: auto; }
"""


def _e(s: Any) -> str:
    return html.escape(str(s))


def _color(direction: int) -> str:
    return "var(--bull)" if direction > 0 else "var(--bear)" if direction < 0 else "var(--neutral)"


def _reliability_svg(bands: list[dict[str, Any]], h: int) -> str:
    """Share of cases that went the signalled way, per score band, with 95% intervals and a 50% line."""
    W, H, L, R, T, B = 900, 280, 56, 16, 14, 46
    vals = [50.0]
    for b in bands:
        if b["direction"] and b["sufficient"] and b["hit_ci"] and all(_ok(x) for x in b["hit_ci"]):
            vals += [100 * b["hit_ci"][0], 100 * b["hit_ci"][1]]
    lo, hi = math.floor(min(vals) / 10) * 10, math.ceil(max(vals) / 10) * 10
    lo, hi = max(0, min(lo, 40)), min(100, max(hi, 60))

    def y(v: float) -> float:
        return T + (hi - v) / (hi - lo) * (H - T - B)

    n = len(bands)
    step = (W - L - R) / n
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share of cases that went the signalled way '
           f'per score band">']
    for v in range(int(lo), int(hi) + 1, 10):
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v}%</text>')
    out.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{y(50):.1f}" y2="{y(50):.1f}"/>'
               f'<text x="{L + 6}" y="{y(50) + 16:.1f}">50%: no better than a coin</text>')
    for k, b in enumerate(bands):
        cx = L + step * (k + 0.5)
        out.append(f'<text x="{cx:.1f}" y="{H - B + 18}" text-anchor="middle">{_e(_band_name(b))}</text>'
                   f'<text x="{cx:.1f}" y="{H - B + 34}" text-anchor="middle" class="muted">n = {b["n"]:,}</text>')
        if not b["direction"]:
            out.append(f'<text x="{cx:.1f}" y="{y((lo + hi) / 2):.1f}" text-anchor="middle">no direction</text>')
            continue
        if not b["sufficient"] or not _ok(b["hit"]):
            out.append(f'<text x="{cx:.1f}" y="{y((lo + hi) / 2):.1f}" text-anchor="middle">too few cases</text>')
            continue
        c0, c1 = b["hit_ci"]
        col = _color(b["direction"])
        tip = (f"Scores {_band_name(b)}: went that way {_pct(b['hit'])} of the time "
               f"(95% CI {_ci(b['hit_ci'])}), n = {b['n']:,}, {h}-bar outcome")
        fill = col if b.get("significant") else "var(--sheet)"
        out.append(f'<g><title>{_e(tip)}</title>'
                   f'<rect x="{cx - step / 2:.1f}" y="{T}" width="{step:.1f}" height="{H - T - B}" fill="transparent"/>'
                   f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(100 * c0):.1f}" y2="{y(100 * c1):.1f}" '
                   f'stroke="{col}" stroke-width="2" stroke-linecap="round"/>'
                   f'<circle cx="{cx:.1f}" cy="{y(100 * b["hit"]):.1f}" r="6" fill="{fill}" stroke="{col}" '
                   f'stroke-width="2"/>'
                   f'<text x="{cx + 10:.1f}" y="{y(100 * b["hit"]) + 4:.1f}">{_pct(b["hit"])}</text></g>')
    out.append("</svg>")
    return "".join(out)


def _ic_svg(ic: dict[str, dict[str, Any]]) -> str:
    """Rank correlation of each category with the outcome, with 95% intervals around zero."""
    rows = list(ic.items())
    W, L, R, T, row_h = 900, 170, 70, 10, 34
    H = T + row_h * len(rows) + 30
    vals = [0.0]
    for _, v in rows:
        if v["sufficient"]:
            vals += [x for x in v["ci"] if _ok(x)]
    need = max(0.05, max(abs(x) for x in vals))
    m = next((s for s in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0) if s >= need), 1.0)

    def x(v: float) -> float:
        return L + (v + m) / (2 * m) * (W - L - R)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Rank correlation with the outcome per category">']
    ticks = [round(-m + k * m / 2, 3) for k in range(5)]
    for t in ticks:
        out.append(f'<line class="{"ref" if t == 0 else "grid"}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{T}" '
                   f'y2="{H - 24}"/><text x="{x(t):.1f}" y="{H - 6}" text-anchor="middle">{t:+.2f}</text>')
    for k, (name, v) in enumerate(rows):
        cy = T + row_h * (k + 0.5)
        label = CATEGORY_NAMES.get(name, name)
        weight = "font-weight:600;" if name == "score" else ""
        out.append(f'<text x="{L - 12}" y="{cy + 4:.1f}" text-anchor="end" style="{weight}">{_e(label)}</text>')
        if not v["sufficient"] or not _ok(v["ic"]):
            out.append(f'<text x="{x(0) + 8:.1f}" y="{cy + 4:.1f}">too few cases (n = {v["n"]})</text>')
            continue
        d = 1 if v["ic"] > 0 else -1
        col = _color(d)
        c0, c1 = v["ci"]
        fill = col if v.get("significant") else "var(--sheet)"
        tip = f"{label}: {_ic(v['ic'])} (95% CI {_ci(v['ci'], _ic)}), n = {v['n']:,}"
        out.append(f'<g><title>{_e(tip)}</title>'
                   f'<rect x="{L}" y="{cy - row_h / 2:.1f}" width="{W - L - R}" height="{row_h}" fill="transparent"/>'
                   f'<line x1="{x(c0):.1f}" x2="{x(c1):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{col}" '
                   f'stroke-width="2" stroke-linecap="round"/>'
                   f'<circle cx="{x(v["ic"]):.1f}" cy="{cy:.1f}" r="6" fill="{fill}" stroke="{col}" stroke-width="2"/>'
                   f'<text x="{W - R + 8}" y="{cy + 4:.1f}">{_ic(v["ic"])}</text></g>')
    out.append("</svg>")
    return "".join(out)


def _legend(pos: str = "bullish", neg: str = "bearish") -> str:
    return (f'<div class="legend"><span><span class="sw" style="background:var(--bull)"></span>{pos}</span>'
            f'<span><span class="sw" style="background:var(--bear)"></span>{neg}</span>'
            '<span><span class="sw" style="border:2px solid var(--ink-3)"></span>hollow: not significant after '
            f'Benjamini–Hochberg</span></div>')


def _band_table(bands: list[dict[str, Any]]) -> str:
    rows = []
    for b in bands:
        note = "insufficient sample" if not b["sufficient"] else ("survives BH" if b.get("significant") else "")
        rows.append(f"<tr><td>{_e(_band_name(b))}</td><td>{b['n']:,}</td>"
                    f"<td>{_pct(b['hit']) if b['direction'] else '–'}</td>"
                    f"<td>{_ci(b['hit_ci']) if b['direction'] else '–'}</td><td>{_spct(b['mean'])}</td>"
                    f"<td>{_ci(b['mean_ci'], _spct)}</td><td class='muted'>{note}</td></tr>")
    return ("<table><thead><tr><th>Score band</th><th>n</th><th>Went that way</th><th>95% CI</th>"
            "<th>Mean beyond market</th><th>95% CI</th><th></th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def calibration_html(r: dict[str, Any]) -> str:
    d, dec, w, per = r["display"], r["decision"], r["weights"], r["periods"]
    h = r["horizon"]
    holdout = d.get("holdout_only")
    where = (f"the {d['label']}, the only period that played no part in choosing the settings" if holdout
             else f"{d['label']}; nothing was chosen from the data, so the whole range is a fair record")
    demo = ('<div class="demo">Synthetic demo prices, invented by Monea. These results say nothing about real '
            'markets.</div>' if r.get("demo") else "")
    wf = "".join(f"<tr><td>{x['year']}</td><td>{x['n']:,}</td><td>{_ic(x['ic_tuned'])}</td>"
                 f"<td>{_ic(x['ic_current'])}</td></tr>" for x in r.get("walk_forward", []))
    weights = "".join(f"<tr><td>{_e(CATEGORY_NAMES.get(c, c))}</td><td>{w['current'][c]:.3f}</td>"
                      f"<td>{w['tuned'][c]:.3f}</td><td>{w['shipped'][c]:.3f}</td></tr>" for c in w["current"])
    harm = "".join(f"<tr><td>{_e(x['direction'])}</td><td>{x['n']:,}</td>"
                   f"<td>{_pct(x['hit']) if x['sufficient'] else 'insufficient sample'}</td>"
                   f"<td>{_ci(x['hit_ci']) if x['sufficient'] else ''}</td></tr>" for x in d["harmonic"])
    fh = d["first_hit"]
    years = "".join(f"<tr><td>{y}</td><td>{v['n']:,}</td><td>{_ic(v['ic'])}</td></tr>"
                    for y, v in d.get("ic_by_year", {}).items())
    apply = (f"<section><h2>Using the shipped weights</h2><p class='note'>The record appears next to scores only "
             f"while your settings match the ones measured here. Add this to your config file:</p>"
             f"<pre>{_e(weights_toml(w['shipped']))}</pre></section>" if dec["changed"] else "")
    universe = (f"<p class='note'>Universe: {_e(r['universe_rule'])}."
                + (f" Missing or partial: {_e(_lost(r['lost']))}." if r.get("lost") else "") + "</p>"
                if r.get("universe_rule") else "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Monea calibration</title><style>{_CSS}</style></head><body><main>
{demo}<h1>What happened after each score</h1>
<p class="sub">{r.get('n_tickers', d.get('n_tickers'))} tickers, {r.get('n_rows', 0):,} bar evaluations. Outcome:
the {h}-bar return beyond {_e(r.get('market', 'the market'))}. Record from {_e(where)}.</p>
<section><h2>Did the score's direction come true?</h2>
<p class="note">Share of cases where the {h}-bar return beyond the market went the way the score leaned, with 95%
intervals from a block bootstrap (blocks of {r['bootstrap']['block_bars']} trading days, all tickers of a day
kept together). History, not a probability for the next move.</p>
<div class="chart">{_reliability_svg(d['bands'], h)}</div>{_legend()}
<details><summary>Table view</summary>{_band_table(d['bands'])}</details></section>
<section><h2>Which kinds of evidence lined up with the outcome?</h2>
<p class="note">Rank correlation between each category's reading and the {h}-bar return beyond the market
(0 = no relation). Intervals that cross zero are indistinguishable from no relation.</p>
<div class="chart">{_ic_svg(d['ic'])}</div>{_legend('moves with the outcome', 'moves against it')}
<details><summary>By year (overall score)</summary><table><thead><tr><th>Year</th><th>n</th><th>Rank correlation
</th></tr></thead><tbody>{years}</tbody></table></details></section>
<section><h2>How the settings were decided</h2>
<p class="lede">{_e(dec['reason'][0].upper() + dec['reason'][1:])}.</p>
<p class="note">Development {per['development'][0]} to {per['development'][1]} fits the weights; selection
{per['selection'][0]} to {per['selection'][1]} decides; holdout {per['holdout'][0]} to {per['holdout'][1]} is
measured once, afterwards. {per['embargo_bars']} trading days are dropped at every boundary so no outcome
crosses into the next period.</p>
<table><thead><tr><th>On selection</th><th>Current weights</th><th>Tuned weights</th><th>Difference</th>
<th>95% CI</th></tr></thead><tbody><tr><td>Rank correlation</td><td>{_ic(dec['ic_current'])}</td>
<td>{_ic(dec['ic_tuned'])}</td><td>{_ic(dec['difference'])}</td><td>{_ci(dec['difference_ci'], _ic)}</td></tr>
</tbody></table>
<details><summary>Weights</summary><table><thead><tr><th>Category</th><th>Current</th><th>Tuned</th>
<th>Shipped</th></tr></thead><tbody>{weights}</tbody></table></details>
<details><summary>Walk-forward inside development</summary><p class="note">Each year scored with weights fitted
only on the years before it: this measures the tuning procedure, not one lucky fit.</p><table><thead><tr>
<th>Year</th><th>n</th><th>Tuned</th><th>Current</th></tr></thead><tbody>{wf}</tbody></table></details></section>
{apply}
<section><h2>Harmonic patterns and risk levels</h2>
<table><thead><tr><th>Harmonic pattern</th><th>n</th><th>Went that way</th><th>95% CI</th></tr></thead>
<tbody>{harm}</tbody></table>
<p class="note">Actionable signals under the settings used for the run: target reached before the stop within
{fh['window']} bars in {_pct(fh['target_first']) if fh['sufficient'] else 'n/a'} of {fh['n']:,} cases
(95% CI {_ci(fh['ci']) if fh['sufficient'] else 'n/a'}); stop first in {_pct(fh['stop_first'])}. A bar that
touches both counts as the stop.</p></section>
<section><h2>Limits</h2>{universe}<p class="note">{_e(r['survivorship'])} The years measured may not describe the next
ones. {_e(DISCLAIMER)}</p><p class="note muted">Monea {_e(r['monea_version'])}, settings {_e(r['config_hash'])},
created {_e(r['created'])}.</p></section>
</main></body></html>"""

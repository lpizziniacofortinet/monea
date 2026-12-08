# Phase 8 plan: measure the signals, then look at stocks relative to their market

Status: 8.0–8.2 shipped in 0.6.0; 8.3 shipped in 0.7.0 (notes on how it was built are at the end of
the 8.3 section). Each step ships as its own pull request.

## Why

Monea's score measures how much the evidence **agrees**; nobody has yet measured how
often that agreement was **right**. This phase applies the discipline associated with
the statistical-arbitrage school (Robert Frey and colleagues at Morgan Stanley and
Renaissance): an edge counts only once there is enough data to rule out luck, and a
stock's move should be separated into the part the market and its sector explain and the
part that is its own.

It does **not** try to replicate statistical arbitrage itself (thousands of instruments,
intraday data, long/short books, leverage). Monea stays a decision-support tool on daily
data, and every new output stays descriptive and identical for every user.

## Order of work

| Step | What | Why first | Size |
|---|---|---|---|
| 8.0 | Local data cache | Calibration needs ~50 tickers × 10 years; relative strength needs benchmark series on every scan | S |
| 8.1 | Relative strength (market and sector residuals) | New evidence that calibration can then measure | M |
| 8.2 | Watchlist correlation | Reuses 8.1's return series | S |
| 8.3 | Calibration | Measures every category, including 8.1's, and tunes weights out-of-sample | L |

---

## 8.0 Local data cache

- Store downloaded OHLCV as compressed CSV under `~/.monea/cache/<interval>/<TICKER>.csv.gz`
  (respects `$MONEA_HOME`; no new dependency).
- **Refresh rules.** Daily/weekly bars: reuse the cache within the same session day and
  fetch only missing bars after that. **Refetch the full history weekly**, because dividend
  and split adjustment rewrites past prices; mixing old and new adjustments would break
  the "one consistent adjustment" rule. Intraday bars: append-only within Yahoo's limits.
- `--no-cache` and `monea cache clear`; the GUI reuses the same cache.
- **Done when:** a second scan of the same watchlist makes no network calls; tests cover
  refresh, full refetch on adjustment change, a corrupt file (ignored and re-downloaded)
  and demo mode (never cached).

## 8.1 Relative strength: is it the stock, or the market?

**Model (causal, per bar).** A rolling regression over the trailing 252 daily bars,
using only data up to that bar:

```
r_stock = α + β_m · r_market + β_s · r_sector⊥ + ε
```

`r_sector⊥` is the sector return with the market component removed, so the two betas
don't fight over the same variance.

- **Market benchmark:** configurable, default `SPY`; per-exchange defaults for common
  suffixes (e.g. `.DE` → `^GDAXI`, `.MI` → `FTSEMIB.MI`).
- **Sector benchmark without metadata:** pick the SPDR sector ETF (XLK, XLF, …) whose
  residual returns correlate best with the stock's over the training window, or use an
  explicit mapping in the config (`PANW = "XLK"`). The report states which was used and why.

**Outputs per ticker:**
- betas and R², i.e. *how much of this stock's day-to-day movement the market and sector explain*
- today's residual return, and cumulative residual over 5, 20 and 60 bars, i.e. *how
  much it beat or lagged what its market and sector implied*
- residual z-score (cumulative residual ÷ its rolling standard deviation)
- idiosyncratic volatility

**Where it appears:**
- Dashboard column *vs market (20 bars)*.
- A detail section in plain words, e.g. *"72% of PANW's daily movement is explained by the
  market and its sector (β 1.3 to SPY, 0.6 to XLK). Over 20 bars it did 4.1% better than
  that implied (z +1.8)."*
- A relative-performance line on the chart.

**As evidence:** a new `relative` category (residual momentum, strength from the
z-score) with **weight 0 by default**. It is displayed but does not move the score until
8.3 has measured whether it carries an edge. No weight without evidence.

**Done when** these hold on synthetic data:
- A stock built as 1.5 × market + noise recovers β ≈ 1.5 and a high R².
- A planted stock-specific jump produces a large residual z.
- The regression at bar *k* is unchanged by later bars.
- A benchmark that fails to download degrades to "relative strength unavailable" rather
  than an error.

## 8.2 Watchlist correlation

- Correlation of daily returns over the trailing 120 bars, and **residual correlation**
  (after removing the market), which shows the bets that really overlap.
- **Effective number of independent bets** from the eigenvalues of the correlation matrix,
  `(Σλ)² / Σλ²`, in a sentence: *"Your 8 tickers behave like about 3 independent bets."*
- Dashboard: a compact heat map, ordered so similar names sit together, with the sentence
  above it. Descriptive only; no "you should diversify" wording.
- **Done when:** identical series give 1 bet, independent series give ≈ N, and the
  dashboard handles 1 ticker and 60 tickers.

## 8.3 Calibration

**Question answered:** *when Monea showed a given kind of signal in the past, what happened next?*

**Data set:**
- A fixed universe of about 50 liquid large caps across all sectors, plus a few index
  ETFs, with 10 years of daily bars.
- The universe and its known bias are written into the output: today's survivors were
  chosen, which flatters long-only results.

**Labels (no look-ahead):**
- Features at bar *i* come from `analyze_at(ctx, i)`, the same causal view the backtester
  uses. That's about 125,000 bar evaluations, roughly 7 minutes.
- Outcomes are strictly after *i*: forward return over 5, 10 and 20 bars, both raw and
  in excess of the market; maximum favourable and adverse excursion; and whether the risk
  plan's target or stop was hit first.

**Statistics:**
- **Reliability table:** score bands (e.g. −100…−60, …, +60…+100) → share of cases where
  the forward excess return went the signalled way, mean excess return, and *n*.
- **Information coefficient per category:** the rank correlation between each category's
  score and the forward excess return.
- **Honest uncertainty:**
  - Overlapping horizons and cross-sectional correlation make naive confidence intervals
    far too narrow, so 95% intervals come from a **block bootstrap** (blocks of 20 bars,
    resampled by date across tickers).
  - Many bands and categories are tested at once, so the report marks which results
    survive a Benjamini–Hochberg correction.
  - Bands with n < 30 are shown as "insufficient sample".
  - Harmonic patterns get their own table; their counts will probably be small, and the
    report will say so rather than draw conclusions.

**Three separate periods: fit, decide, report.** Using the same years to choose
weights and to show how well they work would overstate the result, so the data is
split by time into three parts that never mix:

| Period | Years | Used for | Never used for |
|---|---|---|---|
| Development | 2016–2021 | Fitting weights, by walk-forward (below) | Reporting final results |
| Selection | 2022–2023 | Deciding whether tuned weights replace the current ones | Fitting |
| Holdout | 2024–2025 | Measuring the final configuration, once | Fitting or deciding anything |

- **Fitting by walk-forward inside development.** For each year Y from 2018 to 2021,
  fit non-negative category weights on the years before Y, maximising the rank
  correlation between score and forward return, and score year Y with them. This
  measures the *tuning procedure* out-of-sample rather than one lucky fit.
- **Embargo between periods.** The outcome at a bar looks up to 20 bars ahead, so 20
  bars are dropped at every boundary (development → selection, selection → holdout,
  and between walk-forward years). Without this gap, a label near the end of one period
  would contain prices from the next one.
- **Adoption decision on selection only.** Tuned weights (fitted on all of development)
  replace the current defaults **only if** their correlation on 2022–2023 beats the
  current weights by more than the block-bootstrap uncertainty. Otherwise the current
  weights stay. The comparison is reported either way.
- **Category pruning on the same evidence.** A category whose correlation is
  indistinguishable from zero on development *and* selection keeps weight 0, and the
  report recommends removing it. The harmonic category is included in this test.
- **The holdout is touched once,** after every decision is made, to measure the
  configuration that will ship. Its result is reported even if disappointing; changing
  anything after seeing it would turn it into another selection period. A new holdout
  then requires new data (time passing), which is the honest cost of looking.

**What the dashboard shows depends on what was fitted:**
- **Configuration unchanged** (current weights kept, no category pruned, so nothing was
  chosen from the data): the record over the whole 2016–2025 range is legitimate.
- **Any data-driven change** (tuned weights adopted *or* a category pruned): the record
  comes **only from the 2024–2025 holdout**, the one period that played no part in fitting
  or choosing, with its wider intervals.
- Either way, the text says which period the figures come from.

**Deliverables:**
- **`monea calibrate`** writes `~/.monea/calibration.json`, containing the band statistics,
  correlations, universe, period, Monea version and a hash of the scoring configuration.
  It also writes an HTML report with reliability charts.
- **Reports and dashboard** show the historical record next to a score *only when* a
  calibration file exists and its configuration hash matches the current settings.
  Example wording (configuration unchanged): *"Historically (2016–2025, 50 stocks, n = 212):
  20-bar excess return went this way 56% of the time (95% CI 52–60%)."* After a data-driven
  change the same line reads *"In the 2024–2025 holdout (n = …)"*. This is always labelled as history,
  never as a probability of the next trade. It is the same statement for everyone, so it
  stays generic information.

**Done when:**
- A synthetic universe with a **planted edge** (score correlated with future returns by
  construction) is detected with a correct interval.
- A pure random-walk universe gives intervals that include 50%, and no tuned weights are
  adopted.
- Shuffling dates breaks the result, which shows the test can detect time leakage.
- A configuration-hash mismatch hides the historical line instead of showing stale numbers.
- **The holdout is provably untouched:** the fitting and selection functions receive
  only their own date ranges (an assertion records every date they see), and a test
  fails if any holdout or embargo date appears.
- **The embargo works:** on a synthetic series whose label leaks across a boundary
  without the gap, removing the embargo inflates the selection score, and restoring it
  removes the inflation.

**As built (0.7.0):**
- The universe is 55 US large caps plus QQQ, IWM and DIA (`[calibration] universe`),
  picked by hand in 2026 (about five well-known names per sector, listed before 2015),
  not by a rule applied as of 2016. That adds hindsight to the survivorship bias.
- Rows are purged rather than counted: a row belongs to a period only if its outcome, 20
  bars ahead, ends before the next period starts. For daily bars this drops exactly the
  last 20 bars of each period.
- A pruning that would switch off every category is not applied (the report says so), and a
  category with too few readings to judge (under 30) is never pruned.
- The target-or-stop table uses the actionable signals of the settings the run was made
  with; it is not recomputed for fitted weights.
- The track record also requires the same Monea version, and synthetic (`--demo`) runs
  are saved to a separate file, so they can never appear next to real prices.
- The embargo test shows the leak it prevents on the development fit: with the embargo
  switched off (`embargo_bars = 0`), a category that only "knows" outcomes crossing into
  selection gets weight and inflates the development score; with it, it gets none.
- Completed harmonic patterns are now scanned once per series, which makes the
  replay about 9× faster (a few minutes on a laptop for the full universe).

---

## Risks and limits

- **Survivorship and hindsight bias** in the universe: hand-picked in 2026 from companies
  that survived and stayed large; documented in every calibration output. A rule applied
  as of the start date removes the hindsight in the choice; a point-in-time universe
  (index membership at each date, prices of delisted companies) needs data Yahoo doesn't
  provide.
- **Regime dependence:** 2016–2025 may not describe the next decade; the report shows
  results per sub-period so instability is visible.
- **Short holdout:** two years × 50 stocks is enough for the main score bands but not
  for rare signals; those will show "insufficient sample" in holdout-based figures.
- **Data licence:** calibration runs locally on your own machine (personal use). A
  hosted version would need a licensed data feed (see the earlier assessment).
- **Small samples** for harmonic patterns: reported, not hidden.
- **Runtime:** the first calibration run downloads ~500 ticker-years. The cache (8.0)
  makes reruns fast.

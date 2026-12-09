# Pre-registered hypotheses (2026-12-09)

Status: **registered, not yet tested.** This file is committed before any code that
can test it exists, and before anyone has looked at the data it will be tested on.
Its commit date is the registration date. It must not be edited after the tests run;
corrections go in a dated addendum at the end.

## Why

The 2016–2025 calibration (Phase 8.3) found no 20-bar edge in Monea's score. It also
hinted at three patterns, none of which survived the multiple-testing correction:

1. stocks with very negative scores went on to beat the market (a short-term reversal);
2. bullish harmonic patterns went the right way 65% of the time, in every period;
3. Monea's trend evidence leaned the wrong way at 20 bars. The literature documents
   trend over 3–12 months, not weeks, so the horizon may be the problem.

All three were seen in the data that suggested them, so that data can't confirm them.
They are written down here, exactly, and tested only on data nobody has examined.

## The hypotheses

Outcome everywhere: the return beyond SPY over the next *h* bars, from the close of
bar *t* to the close of bar *t+h*. Features use bars up to *t* only.

| | Hypothesis | Feature at bar *t* | Outcome | Statistic | Passes if |
|---|---|---|---|---|---|
| H1 | **Trend over 12 months** predicts the next 60 bars | log return from *t−252* to *t−21*, minus SPY's over the same bars (12-month trend, skipping the last month) | 60-bar return beyond SPY | Spearman rank correlation, all rows pooled | lower 95% bound > 0 and significant after Benjamini–Hochberg |
| H2 | **Short-term reversal**: recent losers beat the market over the next 20 bars | minus the 20-bar return beyond SPY up to *t* | 20-bar return beyond SPY | Spearman rank correlation, all rows pooled | lower 95% bound > 0 and significant after Benjamini–Hochberg |
| H3 | **Bullish harmonic patterns** go the right way | Monea's harmonic evidence at *t* is bullish (category reading > 0), with the default settings of Monea 0.7.1 | 20-bar return beyond SPY > 0 | share of cases | lower 95% bound > 50% and significant after Benjamini–Hochberg |

Also reported, not part of the verdict: H1 at 120 bars.

**Statistics.**
- **Intervals:** 95% intervals from a moving-block bootstrap over dates. All tickers of a date are kept together, 1,000 resamples, seed 7. The block length equals the outcome horizon (60 bars for H1, 20 for H2 and H3), because overlapping outcomes are dependent for that long.
- **p-values:** two-sided, from the same bootstrap.
- **Multiple testing:** Benjamini–Hochberg at q = 0.05 across H1, H2 and H3 within each test set.
- **Complete sets only:** every registered ticker must have prices covering its set's
  window, from the first signal date to the last (or to the latest market data). If any
  ticker is missing or covers only part of it, the sample is not the registered one: the
  figures are shown, but every hypothesis on that set is "insufficient".
- **Minimum sample:** fewer than 30 cases is "insufficient", never "pass". For H1 and H2,
  fewer distinct signal dates than three bootstrap blocks (180 for H1, 60 for H2) is also
  "insufficient", because one or two blocks can't give an interval.

## The test sets

Neither has been analysed by anyone.

**A. Forward 2026 (decides the verdict).**
- **Tickers:** the 55 hand-picked large caps, QQQ, IWM and DIA, plus the 30 Dow members of 2015-12-31. That is 64 tickers.
- **Signal dates:** 2026-01-02 to 2026-12-31.
- **Data:** the 2016–2025 calibration ended on 2025-12-31, so these signal dates have never been examined.
- **When it decides:** 60-bar outcomes for December 2026 are known in late March 2027, so set A decides on or after **2027-04-01**. Before then, every result is labelled *interim* and decides nothing.

**B. New names, 2016–2025 (early evidence only).**
- **Tickers:** the six Dow 2015 members that were not in the hand-picked universe: MMM, AXP, DD, IBM, TRV and RTX.
- **Signal dates:** 2016-01-04 to 2025-12-31.
- **What's fresh:** the years are the same as the calibration's, but these stocks were never part of it.
- **Role:** with six stocks it is small, so it is reported as early evidence. It does not overturn set A.

## What counts as the result

- **A hypothesis is supported** only if it passes on set A when set A decides. Passing on B alone, or on an interim A, is reported as "consistent so far" at most.
- **Failures:** every hypothesis is reported, including the ones that fail.
- **Fixed in advance:** no feature, horizon, threshold, universe or date range above may change after the first run. A changed version is a new hypothesis, registered here first.

## Command

`monea hypotheses` runs both sets and prints each hypothesis with its statistic, interval,
p-value, Benjamini–Hochberg flag and verdict (`pass`, `fail`, `insufficient` or `interim`).

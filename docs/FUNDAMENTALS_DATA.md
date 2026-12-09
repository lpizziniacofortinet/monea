# Point-in-time fundamentals: research note (#29)

Status: research, December 2026. Conclusion first: **fundamentals stay descriptive in
Monea (the planned company snapshot, #28) and never enter the score.** If that ever changes, the
only free route is a point-in-time layer built from SEC EDGAR XBRL filings for US
companies, without analyst estimates.

## The problem

Anything that might feed the score must pass the same test as everything else:
calibration without look-ahead. That needs fundamentals **as they were known on each
date**. Today's databases fail this in two ways:

- **Restatements.** A database usually keeps the latest version of each figure, not
  the one first published. Backtests that join today's restated figures to old prices
  assume information the market didn't have.
- **Publication lag.** A quarter's figures are known only when they are filed, weeks
  after the period ends. Using them from the period-end date is look-ahead.

Yahoo, the source Monea uses, gives current figures and recent statements only, with
neither original values nor filing dates. It can't support a test.

## Free: SEC EDGAR XBRL (US filers)

`data.sec.gov` serves JSON APIs with no key or authentication:
- **`companyfacts/CIK##########.json`:** the company's XBRL facts in the standard
  taxonomies (US-GAAP, IFRS, DEI) that apply to the whole filing entity. Facts tagged with a
  company's own custom elements, and dimensional facts (segments, products, regions),
  are **not** included; those need the filing-level XBRL documents to be parsed.
- **`companyconcept`:** one concept for one company.
- **`frames`:** one concept across all companies for one period.
- **Nightly bulk ZIP:** the whole set in one download.

Each fact carries:
- **form** (10-K, 10-Q, …), **filing date** and **accession number**
- **fiscal year and period**
- **period start and end**

This is what makes a point-in-time view possible:
- **Availability date:** a figure is known from its filing date. Use the next trading day,
  since filings accepted after hours are disseminated the next business day.
- **Vintages:** a restated figure reappears in a later filing with a later filing date.
  Keep **every vintage**, and for a replay on date *d* use the latest value filed before
  *d*. That is the figure "as known on *d*": the original until a restatement is filed,
  the restated one afterwards. Keeping only the first-filed value avoids look-ahead too,
  but it is an original-vintage-only view: after a correction it keeps using the
  superseded number, so it must be labelled as such.

Limits and costs:
- **US filers only.** Coverage starts with the XBRL requirement (2009, phased in by
  company size) and includes foreign private issuers filing 20-F/40-F (IFRS). Nothing for
  companies listed only outside the US: Leonardo, TotalEnergies' home listing, UCITS ETFs.
- **No analyst estimates.** EDGAR holds company filings only.
- **Concept mapping is real work.** The same item appears under different tags across
  companies and years (e.g. several revenue concepts), 10-Q figures are often
  year-to-date (Q4 must be derived from the 10-K), fiscal years differ, and share
  counts need split adjustment.
- **Fair access.** At most 10 requests per second, with a declared User-Agent (name and
  contact email). The nightly bulk file avoids most per-company requests.

## Paid point-in-time sources

- **S&P Global:**
  - Compustat Snapshot, with point-in-time snapshots for North America from 1987
  - Capital IQ Estimates Snapshot
- **LSEG:**
  - point-in-time fundamentals
  - I/B/E/S Point in Time for analyst estimates, history from 1976
- **Bloomberg:** Company Financials, Estimates and Pricing Point-in-Time
- **Sharadar SF1** (Nasdaq Data Link): point-in-time through a `datekey` per record, aimed
  at individual quants

Prices are mostly not public and depend on licence terms. Licences typically restrict
redistribution, which matters if Monea's outputs are ever shared.

**Analyst estimates have no free point-in-time history.** Consensus figures from Yahoo
are current only. They can be shown, but never tested or scored.

## Recommendation

1. **Now:** keep fundamentals descriptive. The planned company snapshot (#28, proposed in
   PR #44) is to show current figures with their source and date, with a test that the
   score is identical with and without it.
2. **If fundamentals are ever to influence the score:**
   1. Build an EDGAR point-in-time layer for US companies: a short list of standard-taxonomy
      concepts (revenue, operating income, net income, operating cash flow, capital
      expenditure, total debt, equity, shares outstanding), with every filing vintage kept
      and each replay using the latest value filed before its date (available from the next
      trading day). Anything outside `companyfacts` (custom or segment facts) would need
      filing-level XBRL parsing.
   2. Pre-register the hypotheses (like `docs/PREREGISTRATION.md`) and calibrate them on
      data the choice didn't see.
   3. Leave analyst estimates out entirely.
3. **Non-US holdings** (most of a European portfolio) would need a paid source; until
   then they stay descriptive only.

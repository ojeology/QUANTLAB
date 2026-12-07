# R138 — FUTURES TRANSFER: R135 TRENDLINE ON ES/NQ/GC — FINAL (2026-12-07)
Stage 2 of the approved futures track. R135 w5 logic verbatim (pivots ±5, 120d line window,
fresh close-cross entry, frozen-line re-cross exit, 10-day time stop, one trade/symbol); only
inputs (Yahoo '=F' continuous dailies 2000→2026-12-07) and costs (USD→R: conservative ES $45 /
NQ $20 / GC $55 RT) adapted. Protocol: dev 2018–22 · val 2023–24 · holdout 2025+.
**LABEL: PROVISIONAL — Yahoo continuous splice is unadjusted; execution reconstruction across
rolls unreliable (operator rule).**

## RESULT: ALL PERFORMANCE GATES FAILED — CLOSED (PROVISIONAL)
n=911 (ES 316 / NQ 318 / GC 277) · **PF@c 1.024 · net +13.9R · WR 30.5%** over 26 years.
- dev 2018–22: −0.1R (PF 1.00) · val 2023–24: −7.4R (0.84) · **holdout 2025+: −6.7R (0.80)**
- 13 of 26 calendar years negative; halves 0.86 / 1.18
- Gates: n≥100 PASS | PF@c≥1.15 FAIL | no-negative-year FAIL | halves FAIL | holdout FAIL
- **Cost sensitivity (report-only): base case PF 1.049 vs conservative 1.024 — costs are NOT the
  killer; the edge is absent from the structure of index/commodity futures dailies.**
- Anatomy check (engine fidelity): winners hold 10.0d, losers 3.3d — exit machinery worked exactly
  as designed; there was simply nothing to capture.

## FORENSICS (post-hoc observations — NOT candidates, no promotion possible post-hoc)
- **GC is the only positive root: +50.4R, PF 1.25, WR 35%** (ES −24.8R/0.88, NQ −11.7R/0.94).
- **Long break-ups: +74.9R, PF 1.36; short breakdowns: −61.1R, PF 0.84** — the long tilt exists
  in futures too, but the shorts' bleed consumes it.
- Best year 2008 (PF 2.28 — crisis-trend), worst 2018 (0.44): trend-capture scatter with no
  regime floor — the crypto edge (PF 1.42 with EVERY year positive) does not exist here.
- Reconciliation with the habitat law (R135b): the trendline edge has an address — crypto
  high-beta alts carried it; CME index/commodity dailies do not. Gold's positive slice is a
  hypothesis for a FUTURE pre-registered round (gold-only, its own gates), testable only on data
  that did not propose it.

## WHAT THIS BUYS
The cheapest possible answer to "does it transfer?": 26 years, 3 instruments, real cost model,
zero paid data — and a decisive no. The Databento unlock for R096-futures (Stage 3) is now even
harder to justify: the R135 daily family failed its gates, and R096's 1H family would face the
same market with harsher data costs. Standing recommendation (Stage-3 doc): R096-futures =
data-blocked pending operator decision; no purchase made.

## ARTIFACTS
r138_futures_trendline_book.csv (911 trades, conservative costs) · quantlab_r138_futures_trendline.py
(dry-run default, --run executes) · infrastructure: futures_specs/rollover/futures_costs +
scripts/fetch_futures_yahoo.py + tests/test_futures_infra.py (25/25). Contract-level execution
audit remains available for currently-listed contracts (16 stored) if ever needed.

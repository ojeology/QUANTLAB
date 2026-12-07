# R115F — FORWARD PAPER WINDOW (PRE-REGISTRATION, 2026-12-09)

Operator goal on record: "I just want a strategy I can trade for profits." This document is the
fastest legitimate route from the corrected R115 backtest to a tradeable strategy — or to its
honest burial. PAPER ONLY: no capital, no orders, no venue accounts. Deployment requires BOTH
(a) this window passing its pre-registered bands AND (b) explicit operator approval at that point.

## STRATEGY UNDER TEST (frozen; from R115v2 corrected rerun, quantlab_r115f_forward_tracker.py)
- PRIMARY CELL: **W=7 / Q=8 / R=3** — the walk-forward modal selection (12 of 27 months, r115v2 log).
  Long the 8 lowest 7-day-mean-funding perps, short the 8 highest, 0.5 gross per side, equal weight.
- Costs: 0.07%/side on turnover, charged ONCE per rebalance (corrected accounting).
- Accounting basis: **1x leverage** (gross notional = capital). The 2x book fails the house DD law
  (-21.2% backtest); the strategy is only a candidate AT 1x.
- Universe: the R115 30-symbol screen (>=90% price+funding coverage in the forward window;
  fallback if <16 pass: Q = floor(n/2), capped at 8, floored at 3 — mechanical, no discretion).
- Rebalance every 3rd log day from window start (mechanical anchor).

## WINDOW AND BANDS (all pre-registered; one evaluation, no re-binning)
- OFFICIAL window: 2026-12-09 -> 2027-02-05 (8 weeks), or 8 rebalances, whichever is LATER.
- DATA LAG (disclosed): Binance Vision publishes funding monthly; December funding lands ~Jan 1.
  Signals use the latest available funding asof (logged per row); days with unknown funding are
  price-marked but excluded from band evaluation until funding lands. W7 means are slow-moving;
  lag is a data-source artifact, not a strategy feature (a live trader sees funding in real time).
- PASS requires ALL THREE:
  1. Cumulative net return (1x) >= 0 over the official window.
  2. Max drawdown (1x) <= 12% (house consistency law).
  3. Short-leg funding capture > 0 cumulatively (the carry mechanism is actually alive OOS).
- FAIL any -> R115F CLOSED (same fate as R135 forward: backtest denied by forward evidence).
- PASS all -> R115 becomes the first forward-validated deployable candidate; operator decides
  deployment explicitly (sizing study first: $100-250, 1x gross, ~16 legs, R3 cadence).

## HONEST INCOME MATH (no promises)
Corrected backtest at 1x basis: ~+40.6% APR -> ~$8.5/month per $250 IF the forward window confirms
the backtest. The $50/month standing target on $200-300 would require ~240% APR or more capital;
the 2x levered version (+$81%/yr) FAILS the house DD law and is NOT on the table. Even in the best
case this is a modest-income instrument, and the forward window may kill it entirely. Jan-1
champion re-entry is the OTHER independent door to a tradeable strategy; this does not affect it.

## DISCIPLINE CLAUSES
- One run, no iteration, no re-binning, no parameter changes mid-window (R135b post-hoc ban applies).
- The 2026-07..09 contamination ledger entry is unaffected: this window is NEW, out-of-sample,
  never inspected in any discovery.
- Every log row records signal_asof + phase (CONTEXT = pre-window backfill context, OFFICIAL =
  band-eligible). Bands read OFFICIAL rows only.
- Artifacts: r115f_forward_log.csv, r115f_current_weights.csv, r115f_stdout.log. Tracker reruns
  each session after fetch (cache wipes between sessions).

## SESSION RITUAL (cache wipes between sessions)
1. pip install pandas pyarrow  2. python3 scripts/fetch_binance_history.py (base, ~4 min)
3. python3 quantlab_r115f_forward_tracker.py (fetches fwd extension + rebuilds log + prints bands state)
Tracker freezes the book at the last REAL funding day (2026-11-30 until Dec monthly zip lands ~Jan 1);
December daily klines appear with ~1-2 day lag on the CDN; fapi REST is geo-blocked (451) from the lab.

## DAY-0 STATE (2026-12-09)
Universe F: 36 symbols (PEPE/SHIB/EOS dropped: 404/delisted — same exclusions as original R115).
Book (signal asof 2026-11-30, W7 mean funding): SHORT BTC/ETH/XRP/LINK/NEAR/UNI/LDO/ALGO ·
LONG DOT/APT/ATOM/OP/TRX/XLM/SEI/GRT · 16 legs x 6.25% gross each. Official window rows begin
when post-Dec-9 prices post; band evaluation at horizon per pre-reg. No capital, no orders.

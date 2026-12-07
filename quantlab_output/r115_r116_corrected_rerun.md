# R115/R116 CORRECTED RERUN — POST-AUDIT P2 CLOSURE (2026-12-09)

Audit defects #1 (turnover overcharge) and #2 (mixed APR/DD basis) corrected in
`quantlab_r115_funding_dispersion_v2.py` / `quantlab_r116_crowding_v2.py`.
Params, grids, windows, WF rule, verdict logic: byte-identical to originals (originals preserved).
Data: refetched from data.binance.vision 2026-12-09 (fetcher repaired: CDN kline files now ship
with header rows — dead recovery path contained `pd.read_csv(zf.open(name))` reading the FUNDING
zip inside the kline branch; fixed to `zk.open(name)`. Funding epoch counts identical to original;
universe identical: R115 = 30 symbols, R116 = 24 coins).

## FIX-1/FIX-2 EXACTLY AS APPLIED
- FIX-1: rebalance cost `COST_SIDE x turnover` charged ONCE on the execution bar (was: charged
  every bar with turnover persisting since the last rebalance -> R x overcharge for R>1 cells).
- FIX-2: APR/Sharpe/DD all on the single 2x-leveraged equity basis (was: APR/Sharpe per-unit-gross,
  DD leveraged). Sharpe scale-invariant; leveraged APR = 2 x old per-gross figure.

# R116 — REJECT CLARITY ACHIEVED (as the roadmap expected)
- Family A (ls_top crowding): WF-OOS +46.5% APR at 2x lev BUT maxDD -32.1% (house law <=12%).
- Family B (OI-momentum): ALL 8 combos NEGATIVE (-7.9% to -37.9% APR; DD -51% to -64%) — dead family.
- **HOLDOUT 2026-07..09: -23.95% APR / -6.04% equity / DD -27.4% -> verdict FAILS AFTER COSTS.**
- Bootstrap CI95 [-2.1%, +89.3%], P(mean>0) 97.0%; LOAO +16.8%..+60.5% (WF region only).
- Verdict: CLOSED stands, now numerically clean. OI-change "momentum" discovery (original note)
  does not survive: the corrected B-family is uniformly negative net of real costs.

# R115 — THE AUDIT'S "CANNOT FLIP" PREDICTION WAS WRONG: HOLDOUT FLIPPED NEGATIVE -> POSITIVE
- WF-OOS 2024-07..2026-06: **+81.3% APR at 2x lev (+40.6% per-gross)**, Sharpe 2.37, maxDD -21.2%.
  Original: +35.5% per-gross, Sharpe 1.94, maxDD -21.7%. Per-gross cost-fix shift = +5.1pp —
  inside the audit's 2-6pp bound. **The flip did NOT come from return inflation.**
- **HOLDOUT 2026-07..09: +34.4% APR / +8.68% equity / DD -10.7%. Original: -33.6% per-gross APR /
  -16.9% equity.** Mechanism (measured, from WF-pick logs):
  - Original (defective) selection picked R1-heavy mixes (W7/Q5/R1 x9 + four more R1 cells) because
    R3/R7 cells carried 3-7x phantom costs -> trailing Sharpe avoided them -> the defective ensemble
    happened to hold cells that LOST in Jul-Sep 2026.
  - Corrected costs un-poison the slow cells -> selection flips to W7/Q8/R3 x12 (+R3/R7-heavy) ->
    those cells WON in the same window. **Defect propagation through SELECTION, not through returns.**
- Bootstrap CI95 (2x lev) [+33.0%, +133.1%], P(mean>0) = 100.0% (was 98.6%). LOAO: ALL 30 coins
  positive, +45.4% (TRX) .. +92.5% (LINK) — was +25..+44%.
- LOCKED VERDICT LOGIC OUTPUT: **PROMISING BUT INCONCLUSIVE** — blocked by the maxDD gate
  (-21.2% >= -20 required; fails). Every other condition passes (lo>0, holdout>=0, LOAO>0).

## DISCIPLINE ASSESSMENT (what this does NOT mean)
1. R115 does NOT enter the re-entry stack: only pre-registered forward-validated challengers may.
2. The DD law FAILS at the strategy's stated 2x leverage (-21.2% vs house <=12%; verdict gate <=-20).
3. The 2026-07..09 window stays CONTAMINATED per EXPOSURE_LEDGER (seen 5x in discovery). The +34.4%
   holdout is a corrected MEASUREMENT of the same round — not fresh confirmation. No new discovery
   occurred (same prespec/params; rerun only).
4. Fee realism: 0.07%/side assumed; 16 legs, ~160 trades/mo at R=1-3 on $100 — execution slippage on
   30 simultaneous alt legs is the strategy's dominant operational risk (R115 original report's
   amended status: "instrument specification, not strategy" — still true).
5. The audit's analytic bound was correct for a FIXED selection (+2-6pp) but wrong globally because
   it ignored defect-propagation-through-selection. Lesson recorded for future audit claims.

## WHERE R115 STANDS
Strongest unvalidated candidate in the lab: every robustness check passes, holdout positive
(corrected), min viable capital $72 (Binance minimums; OKX coarser). The honest path to candidacy
is a NEW pre-registered PAPER FORWARD window (R135-style tracker, zero cost, zero risk) — operator
decision required before opening it (new pre-registration).

## ARTIFACTS
quantlab_r115_funding_dispersion_v2.py / quantlab_r116_crowding_v2.py (corrected; originals untouched)
r115v2_stdout.log / r116v2_stdout.log · r115_dispersion_ensemble_CORRECTED.csv ·
r115_grid_selection_CORRECTED.csv · r116_crowding_ensemble_CORRECTED.csv ·
data: quantlab_cache/bnfut/ (38 fund + 38 1D files; PEPE/SHIB 404 same as original) +
quantlab_cache/bnmetrics/ (24 x 1,004 days, 2024-01-01..2026-09-30, 0 NaN on oi_usd/ls_top)

# CHAMPION RECHECK — 2026-10-26 (routine, ritual: refresh → frozen r096 → kill-switch panel)
Data refreshed to 2026-10-26 20:00 UTC (73 syms; +50 bars each). Book rebuilt in-environment
(env-drift disclosure stands: cross-session book variance ±10R; gates judged in-environment only).

| metric | Oct-24 retest | **Oct-26 retest** |
|---|---|---|
| Rolling 6-mo PF@c | 0.91 (−5.8R, n=107) | **0.97 (−1.7R, n=101)** |
| Gate verdict | HALT | **HALT (0.97 < 1.0 — by 0.03)** |
| 2026 YTD | +21.2R / PF@c 1.20 | **+24.4R / PF@c 1.25** |
| Months < −8R | Jun-2026 alone | Jun-2026 alone (unchanged; May re-rolled −7.8→−5.5) |
| Unseen since Oct-24 lock | — | n=7, −0.8R (3 SL, 3 TP, 1 TP gold) |

Readings: (1) the gate is one trade from passing and TRENDING UP as the May/June hole ages out —
and that is precisely when the mechanical rule matters most: no discretionary resume at 0.97,
no discretionary despair at 0.91. (2) 2026 YTD remains solidly positive (+24.4R, PF@c 1.25).
(3) The halt is doing its job: the strategy is stabilizing ON PAPER, which is exactly what the
re-entry evidence trail requires. Next decision point: **~Jan 1 quarterly-rule checkpoint**
(trailing-6mo PF@c per RR cell on ≥Oct-24 data, min 5 trades/cell, incumbent filter).


## RR LADDER — MONITORING PANEL (report-only; NOT a checkpoint, no action)
Operator asked whether the retest used the new RR machinery: no — the recheck monitors the TRADED
config (RR 1.5); the quarterly rule decides at its checkpoint (~Jan 1). Ladder books rebuilt on
fresh data for monitoring only:

| RR | trailing-6mo PF@c | R (n) | post-lock Oct-24+ PF@c | n |
|----|--------------------|--------|-------------------------|---|
| 1.5 | 0.97 | −1.7 (101) | 0.82 | 7 |
| 2.0 | 1.13 | +9.6 (114) | 0.58 | 8 |
| 2.5 | 1.00 | −0.2 (106) | 0.63 | 9 |
| 3.0 | **1.27** | +20.9 (106) | 0.30 | 9 |

Reading: run TODAY the rule would point at RR 3.0 (best trailing cell) — same direction as the
4/4 historical test. The post-lock column (2 days, 7–9 trades/cell) is statistical noise and
currently inverse-ordered — which is precisely why the rule waits for window maturity instead of
reacting to fresh tiny samples. Decision stays with the ~Jan 1 checkpoint.


## RETEST — 2026-11-04 (the scheduled ~Nov-1 check, run Nov 4)
Data through 2026-11-04 05:00 UTC. **6-mo PF@c = 0.98** (−1.0R, n=98) → HALT holds, by 0.02.
Trajectory: 0.91 (Oct 24) → 0.97 (Oct 26) → **0.98 (Nov 4)** — the book earned +2.8R (12 trades)
since the last retest while benched. 2026 YTD: **+28.2R, PF@c 1.28** (n=185). The gate is one
average trade from passing — but re-entry is the Jan-1 checkpoint's job, not the gate's. Discipline
holds in both directions: no despair at 0.91, no premature resume at 0.98.


## RETEST — 2026-11-23: 6-mo PF@c 0.92 (-4.8R, n=93) -> HALT HOLDS
Trajectory 0.91 -> 0.97 -> 0.98 -> 0.92: the recovery rolled back (-3.9R on 15 trades since Nov 4).
2026 YTD +23.0R PF@c 1.21. Kill-switch vindicated again: the bleed happened at zero capital risk.
Jan-1 quarterly checkpoint unchanged; gate needs a real recovery, not one trade.


## RETEST — 2026-11-25: GATE FLIPS TO PASS — 6-mo PF@c = 1.00 (+0.3R, n=102)
Trajectory: 0.91 → 0.97 → 0.98 → 0.92 → **1.00**. 13 completed trades landed since the Nov-23
refresh; 3 entered after Nov 23 (+1.9R). 2026 YTD: +26.3R (n=210, PF@c 1.22).
TWO HONEST CAVEATS before anyone touches capital:
1. KNIFE-EDGE: +0.3R net over 102 trades is one average trade from either side. A monitor at 1.00
   is not evidence of recovery; it is the absence of evidence of failure.
2. WINDOW ARITHMETIC: 25 pre-Jul-2026 trades (−15.6R) are still inside the 6-mo window and roll
   OUT through December — a mechanical tailwind for the Jan-1 reading that is not fresh edge.
RULING per the amended re-entry rule: the quarterly checkpoint (Jan-1) decides, NOT intramonth
gate flips. Champion STAYS BENCHED at 0 capital. The checkpoint now arrives with the gate green —
the best possible setup it has ever had.


## RETEST — 2026-12-07 (December ritual): GATE READS 0.90 (-6.5R, n=99) — with a PROVENANCE ANOMALY, disclosed
Data: all 73 parquets verified fresh through 2026-12-07 07:00 (refresh OK, 12s full pass).
BUT the regenerated book (n=311) differs from the Nov-25 book (n=326) at the SAME asof
(2026-11-25 14:00): the snapshot-restored parquet history is not byte-identical to the
Nov-25 session's state. Same asof, different restored inputs -> gate 1.00 (Nov-25 state)
vs 0.90 (today's state). 2026 YTD on today's book: +19.4R (n=198, PF@c 1.17).
LESSON (goes straight into the audit trail): the kill-switch reading is sensitive to data-state
provenance near the boundary — exactly the failure mode the Jan-1 runbook was built to remove
(it self-refreshes and reads on the day). Window-roll context unchanged: 25 pre-Jul trades
(-15.6R) still roll out through January. CHAMPION STAYS BENCHED either way — both readings
bracket the gate, and the pre-registered rule says Jan-1 decides on ITS OWN fresh computation.

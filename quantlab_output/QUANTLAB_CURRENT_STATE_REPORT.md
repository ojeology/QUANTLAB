# QUANTLAB CURRENT STATE REPORT
**Read-only audit · compiled from workspace state and committed evidence · no strategies, parameters, files or configs were modified · no new backtests were run**

---

## A. EXECUTIVE SUMMARY

QuantLab is a pre-registration-driven crypto strategy research project with **137+ numbered experiments committed to GitHub** (`ojeology/QUANTLAB`, remote main = `457fa8f`, Nov 25 2026). Local workspace and remote are **byte-identical** (`git status` clean; no divergence — note: this project runs in the Arena workspace, not Replit; the workspace-vs-GitHub comparison is the equivalent check and shows zero difference).

Two strategies are alive:
- **The champion** (R096 compression-pop, 73-coin 1H, traded config RR1.5) — **benched since Oct 24** under kill-switch v2. Its 6-month gate flipped to **PASS (PF@c 1.00)** on Nov 25 — on a knife-edge margin, with a disclosed January window-roll tailwind. **No capital authorized.**
- **R135** (trendline break, 20-coin daily) — the only other strategy to ever pass the full gate stack — is a **candidate in paper tracking**: forward record so far is **17 closed, −6.46R, PF@c 0.42, WR 12%** plus 4 open longs (log through Nov 23; stale by design during this audit).

Everything else tested since October (R131 shock-continuation, R132 frontiers, R133 allocation, R134 single-pair ML, R135b breadth expansion, R136 Supertrend/Ichimoku, R137 funding carry) is **closed with receipts**. No live trading has ever occurred; $0 deployed; the $200–300 reserve remains untouched.

The environment note that matters: workspace mtimes are uniform 2026-12-06 (snapshot-restore stamps), but contents are byte-identical to the last commit — **no hidden activity, no unpushed results**.

---

## B. STRATEGY SCOREBOARD

| Strategy | Universe / TF | Status | Backtest (net, PF@c) | Forward/paper | Capital |
|---|---|---|---|---|---|
| **Champion R096** (RR1.5 traded) | 73 coins, 1H OKX | **BENCHED** — kill-switch v2; gate PASS 1.00 on Nov 25 (knife-edge) | n=326 · net **+87.6R** · PF@c **1.542** · WR 55.2% · maxDD 21.7R (book 2025-06→2026-11-25) | IS the paper book (ghost machine) | **$0** |
| **R135 trendline break** (w5) | 20 coins, 1D OKX | **CANDIDATE** — passed all gates; in paper tracking | n=1,076 · net **+229.1R** · PF@c **1.4239** · WR 33.7% · maxDD 47.8R | **17 closed −6.46R (PF 0.42, WR 12%), 4 open** — 18 days, n too small for verdict | **$0** |
| R135b breadth expansion | 73 coins, 1D | CLOSED (breadth dilutes; 2025 −8.6R) | — | — | — |
| R136 Supertrend / Ichimoku | 20 coins, 1D | CLOSED (both fail survival law; jackpot concentration) | — | — | — |
| R137 funding carry | 32 coins, 8H epochs | CLOSED (−0.2 to −0.3% APR all θ; cost wall) | — | — | — |
| R134 single-pair ML | BTC daily | CLOSED (blind-2026 AUC 0.456–0.472, below coin flip) | — | — | — |
| R131 shock-continuation | 73 coins, 1H | CLOSED (PF@c 1.04 at n=12,460) | — | — | — |

Sources: champion book `quantlab_output/r096_trades_q055.csv` (regenerated 2026-11-25 14:00 UTC data; commit `457fa8f`) · R135 book `r135_trendline_trades.csv` (commit `f0e3594`) · paper log `r135_paper_log.csv` (seeded 2026-11-23 17:32 UTC; commit `63ec7bc`) · verdict lines quoted from each `r1xx_final_report.md`.

---

## C. VERIFIED vs REPORTED RESULTS

**Independently recalculated this session (from raw trade books):**
- Champion full book: n=326, WR 55.2%, gross PF **1.849** (raw r), PF@c **1.542** (rc = r − 2×0.05%×entry/atr), net **+87.6R**, avg **+0.269R/trade**, trade-sequence maxDD **21.7R**. Yearly: 2025 +61.4R (PF 2.38, n=116) · 2026 +26.3R (PF 1.22, n=210) · 2026-H2 +15.9R (PF 1.40, n=77). Zero duplicate records.
- Gate trajectory (committed recheck log, `champion_recheck_2026-10-26.md`): **Oct 24: 0.91 → Oct 26: 0.97 → Nov 4: 0.98 → Nov 23: 0.92 → Nov 25: 1.00** (+0.3R, n=102). The Nov-25 PASS was produced by a run executed in-session on refreshed data (73 parquets verified + refreshed) — treat as verified.
- R135: n=1,076, PF@c **1.4239**, net **+229.07R**, WR 33.7%, maxDD 47.8R; yearly 2023 +44.5 / 2024 +81.3 / 2025 +38.1 / 2026 +65.1; halves on entry-sorted order **1.50 / 1.35** (the report's 1.44/1.41 used file order — both readings pass ≥1.0; margin is order-convention, disclosed).
- R135 paper: **−6.46R realized over 17 closed** (PF@c 0.42, WR 12%). ⚠ **Correction:** the Nov-23 session chat quoted "−5.5R" — that was an arithmetic slip in the chat summary; the log CSV (−6.46R) is authoritative and both figures describe the same 17 trades.

**Reported but not independently re-verified this session** (verdict lines only; original runs were in-session and audited at the time):
- R136 Supertrend PF 2.04/+448R (fully verified in the Nov-24 evidence package, commit `97110c1`); R137 carry APRs (own in-session run, `63ec7bc`); R134 AUCs (own in-session run, `01f9842`... pushed within `63ec7bc` chain); R135b table (own run, `a5ed2cd`).
- **R135 gross PF (pre-cost) is NOT recomputable from the book** — the CSV lacks entry/atr columns; re-deriving requires a rerun, which this audit forbids. Flagged, not silently assumed.

---

## D. OUTSTANDING PROBLEMS

1. **Cache wipe (recurring, known):** `quantlab_cache/daily/` (20-coin dailies), `daily73/`, `bnfut/*_fund.csv` (32), `bnfut/BTC|ETH_1D.csv`, `forex10/`, `cot/` are all **absent** in the restored workspace. Survivors: 73 × 1H parquets + `DXY_1D.csv`. Consequence: **R135/R135b/R136 daily books and R134 inputs are not reproducible until the committed fetchers are rerun** (`scripts/fetch_crypto_daily.py`, `scripts/fetch_funding_spine.py`, R135b's builder — minutes of runtime, all committed). Champion (1H parquets) **is** reproducible now.
2. **Paper logs are stale by 2+ days:** R135 log frozen at Nov 23 17:32 UTC (4 open positions unresolved in the log); champion book freshest at Nov 25 14:00 UTC. No process has run since (books byte-identical to commit — confirmed by clean `git status`).
3. **R135 halves margin is order-convention-sensitive** (1.50/1.35 vs 1.44/1.41) — inconsequential at current margins but should be pinned to entry-order in future reports.
4. **R135 backtest anatomy vs forward window:** paper WR 12% vs backtest 33.7% over 17 trades ≈ P~0.1 — unlucky-but-possible; **no verdict is possible at this n**; the 4 open longs (ATOM/NEAR/OP/SUI, entered Nov 21–22) are unlogged outcomes.
5. **Window arithmetic contaminates the Nov-25 PASS reading:** 25 pre-Jul-2026 trades (−15.6R) roll out of the 6-mo window through December — the Jan-1 gate reading will be mechanically flattered; this is disclosed in the recheck log and must be restated at the checkpoint.
6. Tests (`tests/`, last verified 8/8 at commit `3f68ef0`) were **not** rerun in this audit (read-only constraint).
7. Minor: R136 engine contains two dead `if False else` fragments (cosmetic, documented in the evidence package).

---

## E. JANUARY 1 CHECKPOINT — EVIDENCE REQUIRED

The promotion decision must be **mechanical**, from these pre-registered sources only:

1. **Champion gate:** fresh `refresh_okx` + `quantlab_r096_recheck` on Jan-1 data → 6-mo PF@c of the traded RR1.5 config, **with the window-roll disclosure restated** (which specific aged trades left the window since Nov 25). Rule: halt if <1.0.
2. **Re-entry ladder** (pre-registered 2026-10-24, `CHAMPION.md`): RR ∈ {1.5, 2.0, 2.5, 3.0} judged on **post-Oct-24 data only**, each cell n≥30, SL-first bound, 6-mo PF@c ≥ 1.0; **max forward PF@c wins**. No cell meeting the bar → champion stays benched.
3. **R135 forward review:** re-run `quantlab_r135_paper_tracker.py` on Jan-1 (resolves the 4 open trades; ~40 forward days total). Compare against backtest *character* (WR ~34%, losers cut ~3.4d, winners ride ~10d) — not just net R. Pre-declared outcome space: (a) character matches + positive → candidate advances to sizing study; (b) character mismatch (bleed persists) → candidate demoted/closed; (c) n still too small → extend window to Apr-1. **No automatic promotion exists.**
4. **Contamination rule:** no experiment results generated between now and Jan-1 may enter the decision; the checkpoint uses only the four artifacts above, regenerated that day.
5. **Capital rule:** $200–300 stays untouched unless (2) selects an RR cell AND (1) passes AND the operator accepts exchange-risk for the floor-yield leg separately.

---

## F. RECOMMENDED NEXT ACTION

**Write the Jan-1 checkpoint runbook as a single committed script now** (`quantlab_checkpoint_jan1.py`: refresh → champion gate → RR ladder forward table → R135 tracker → one-page verdict template with the pre-declared decision rules hardcoded). This converts the most consequential decision of the project from a judgment call into a mechanical procedure — it is preparation, not research, and it is the one action that most reduces the risk of a biased January decision. Secondary (before Dec 31): re-fetch the wiped caches via the committed scripts so every checkpoint input is reproducible on the day.

*Every figure above cites its file; every commit reference is verifiable on the public remote. Compiled without modifying any repository file; this report itself is the only new artifact.*

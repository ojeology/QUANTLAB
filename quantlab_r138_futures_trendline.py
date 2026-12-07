#!/usr/bin/env python3
"""
R138 — FUTURES TRANSFER: R135 TRENDLINE BREAK ON ES/NQ/GC (Stage 2 — NOT YET EXECUTED)
=====================================================================================
STATUS: BUILT, TEST-PARSED, AWAITING OPERATOR APPROVAL BEFORE THE FIRST BACKTEST
(default mode is dry-run; --run executes the backtest).

PRESERVATION GUARANTEE: the strategy loop below is a byte-for-byte copy of the locked R135
engine (quantlab_r135_trendline.py, w5 primary) — pivots ±5 confirmed 5 bars later, 120-day
line window, last-two rising/falling pivots, fresh close-cross entry at the close, frozen-line
re-cross exit, 10-day time stop, one open trade per symbol. Changed ONLY:
  1. input data: continuous front-month futures dailies (Yahoo '=F' — see METHODOLOGY/LIMITS)
  2. cost line: futures USD round-trip converted to R (futures_costs.trade_cost_r) instead of
     the crypto 0.10%-RT convention — costs in R preserved as a convention, not the number.
No parameter was touched. No optimization exists in this file.

METHODOLOGY & LIMITS (Yahoo continuous, disclosed per operator requirement):
  - Yahoo '=F' is a FRONT-MONTH CONTINUOUS splice maintained by Yahoo: it rolls to the next
    contract near expiration. Yahoo does NOT document a back-adjustment; the series shows
    price-level jumps at rolls (it is effectively RAW, not adjusted). Consequences:
    (a) R135's trendline math operates on price LEVELS — a roll jump can fake/kill a breakout
        near roll dates; results are therefore PROVISIONAL, not execution-grade;
    (b) execution reconstruction on the continuous series is unreliable for positions crossing
        rolls — per operator rule the label stays PROVISIONAL;
    (c) execution-grade audit requires the individual-contract layer (rollover.py, built and
        unit-tested) applied to a contract dataset that includes expired contracts (paid unlock
        or forward collection).
  - Zero-volume session bars (GC: 418 days, mostly 2000s settlement-only records) are retained;
    R135's logic uses prices only. Flagged in the report.

PROTOCOL (approved in FUTURES_TRANSFER_FEASIBILITY.md section 10 — PROPOSED gates):
  dev   2018-01-01 -> 2022-12-31 · validation 2023-01-01 -> 2024-12-31 · holdout 2025-01-01 -> end
  Gates (PROPOSED, require operator approval at run time): n>=100, PF@c>=1.15, no negative
  calendar year, both half-period PF>=1.0, holdout PF@c>=1.10.

SAFETY: no orders, no capital, no crypto-strategy modification, no parameter changes.
The crypto R135 file is never imported or modified by this script.
"""
import os, sys, glob, argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from futures_costs import trade_cost_r

ROOT = os.path.dirname(os.path.abspath(__file__))
CONT = os.path.join(ROOT, "quantlab_cache", "futures", "cont")
W = 5                                   # R135 primary, unchanged
PERIODS = {"dev": ("2018-01-01", "2022-12-31"),
           "val": ("2023-01-01", "2024-12-31"),
           "holdout": ("2025-01-01", None)}

def load_root(root):
    f = os.path.join(CONT, f"{root}_F_1D.csv")
    if not os.path.exists(f):
        raise FileNotFoundError(f"missing continuous dailies: {f} (run scripts/fetch_futures_yahoo.py)")
    df = pd.read_csv(f, parse_dates=True, index_col=0).sort_index()
    return df

def run_root(root, cost_case="conservative"):
    """R135 w5 loop — copied verbatim from quantlab_r135_trendline.py (pos = (dir, entry_px,
    entry_i, atr_e, line_px)). Only changes: data source + cost line (futures USD->R)."""
    df = load_root(root)
    c, lo, hi = df.close.values, df.low.values, df.high.values
    n = len(c)
    atr = pd.Series(np.maximum(hi - lo, np.abs(hi - np.roll(c, 1)))[1:], index=df.index[1:]).rolling(14).mean()
    # pivots (confirmed w bars later) — identical to R135
    pl = np.zeros(n, bool); ph = np.zeros(n, bool)
    for i in range(W, n - W):
        if lo[i] == lo[i-W:i+W+1].min(): pl[i] = True
        if hi[i] == hi[i-W:i+W+1].max(): ph[i] = True
    rows, pos = [], None  # (dir, entry_px, entry_i, atr_e, line_px_at_entry_i)
    for t in range(120, n):
        # exit first — identical to R135
        if pos is not None:
            d, ep, ei, ae, lp = pos
            px = c[t]
            crossed_back = px >= lp if d < 0 else px <= lp
            if crossed_back or (t - ei) >= 10:
                r = (ep - px)/ae if d < 0 else (px - ep)/ae
                cost = trade_cost_r(root, float(ae), cost_case)     # ONLY adapted line
                rows.append(dict(root=root, entry_ts=df.index[ei], exit_ts=df.index[t],
                                 hold=t-ei, dir=d, r=r - cost, year=df.index[t].year))
                pos = None
            continue
        # uptrend support line -> SHORT on fresh breakdown — identical to R135
        idxs = [i for i in range(max(0, t-120), t-W+1) if pl[i]]
        if len(idxs) >= 2:
            i2, i1 = idxs[-1], idxs[-2]
            if lo[i2] > lo[i1]:
                s_ = (lo[i2]-lo[i1])/(i2-i1)
                lt = lo[i2] + s_*(t-i2); lp_ = lo[i2] + s_*(t-1-i2)
                if c[t] < lt and c[t-1] >= lp_:
                    a = atr.iloc[t-1]
                    if not np.isnan(a) and a > 0:
                        pos = (-1, c[t], t, a, lt); continue
        # downtrend resistance line -> LONG on fresh break-up — identical to R135
        idxs = [i for i in range(max(0, t-120), t-W+1) if ph[i]]
        if len(idxs) >= 2:
            i2, i1 = idxs[-1], idxs[-2]
            if hi[i2] < hi[i1]:
                s_ = (hi[i2]-hi[i1])/(i2-i1)
                lt = hi[i2] + s_*(t-i2); lp_ = hi[i2] + s_*(t-1-i2)
                if c[t] > lt and c[t-1] <= lp_:
                    a = atr.iloc[t-1]
                    if not np.isnan(a) and a > 0:
                        pos = (1, c[t], t, a, lt)
    return pd.DataFrame(rows)

def pf(x):
    x = np.asarray(x); return x[x>0].sum()/abs(x[x<0].sum()) if (x<0).any() else float("inf")

def classify(ts):
    for name, (a, b) in PERIODS.items():
        if ts >= pd.Timestamp(a) and (b is None or ts <= pd.Timestamp(b)):
            return name
    return "pre-dev"           # 2000-2017 bars exist; protocol starts at dev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="EXECUTE the backtest (requires approval)")
    ap.add_argument("--cost-case", choices=["base", "conservative"], default="conservative")
    a = ap.parse_args()
    if not a.run:
        print("R138 DRY-RUN — backtest NOT executed (awaiting operator approval)")
        print(f"  inputs : {CONT}/*_F_1D.csv (Yahoo '=F' continuous — PROVISIONAL label)")
        print(f"  logic  : R135 w5 verbatim (pivots ±5, 120d window, fresh cross, re-cross exit, 10d stop)")
        print(f"  costs  : futures_costs per-trade in R, case={a.cost_case} (ES $45 / NQ $20 / GC $55 RT conservative)")
        print(f"  periods: dev 2018-2022 · val 2023-2024 · holdout 2025+ (entry-date buckets)")
        print(f"  gates  : PROPOSED — n>=100, PF@c>=1.15, no negative year, halves>=1.0, holdout>=1.10")
        print(f"  label  : PROVISIONAL (continuous-series execution reconstruction unreliable)")
        return 0
    print(f"R138 EXECUTING (cost case: {a.cost_case}) — PROVISIONAL results, continuous-series caveat applies")
    books = []
    for root in ("ES", "NQ", "GC"):
        b = run_root(root, a.cost_case)
        books.append(b)
        print(f"  {root}: n={len(b)}")
    book = pd.concat(books, ignore_index=True)
    book["period"] = [classify(t) for t in book.entry_ts]
    out = "quantlab_output/r138_futures_trendline_book.csv"
    book.to_csv(out, index=False)
    print(f"\n=== R138 PROVISIONAL RESULTS (saved {out}) ===")
    print(f"total: n={len(book)}  PF@c={pf(book.r):.3f}  net={book.r.sum():+.1f}R  WR={(book.r>0).mean()*100:.1f}%")
    for p in ("dev", "val", "holdout"):
        g = book[book.period == p]
        if len(g): print(f"  {p:<8}: n={len(g):<4} net={g.r.sum():+8.1f}R  PF@c={pf(g.r):.2f}")
    for y, g in book.groupby("year"):
        print(f"  {y}: n={len(g):<4} {g.r.sum():+8.1f}R  PF@c={pf(g.r):.2f}")
    half = len(book)//2
    print(f"  halves: {pf(book.r.iloc[:half]):.2f} / {pf(book.r.iloc[half:]):.2f}")
    g_h = book[book.period == "holdout"]
    gates = {"n>=100": len(book) >= 100,
             "PF@c>=1.15": pf(book.r) >= 1.15,
             "no negative calendar year": all(g.r.sum() >= 0 for _, g in book.groupby("year")),
             "halves >= 1.0": pf(book.r.iloc[:half]) >= 1.0 and pf(book.r.iloc[half:]) >= 1.0,
             "holdout PF@c>=1.10": pf(g_h.r) >= 1.10 if len(g_h) else False}
    print("  PROPOSED GATES: " + " | ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in gates.items()))
    print("  LABEL: PROVISIONAL — not execution-grade (Yahoo continuous-series limitation)")
    return 0

if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Tests for quantlab_checkpoint_jan1 decision logic — boundary conditions first.
Run: python3 tests/test_checkpoint_jan1_logic.py   (plain asserts, no pytest needed)
These tests exercise ONLY the pure decision functions; no data is read, no engine is run.
"""
import os, sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__),) if False else os.path.dirname(os.path.abspath(__file__)), ".."))
from quantlab_checkpoint_jan1 import (gate_pass, ladder_cell_eligible, select_ladder_cell,
                                      r135_outcome, window_pf, cost_adjusted, seq_max_dd,
                                      GATE_MIN_PF, LADDER_MIN_N)

fails = []
def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond: fails.append(name)

print("== gate (kill-switch v2: PF@c >= 1.0) ==")
check("PF@c exactly 1.0 -> PASS", gate_pass(1.0) is True)
check("PF@c 0.9999 -> FAIL", gate_pass(0.9999) is False)
check("PF@c 1.0001 -> PASS", gate_pass(1.0001) is True)
check("gate constant is 1.0", GATE_MIN_PF == 1.0)

print("== ladder cell eligibility (n >= 30 AND PF@c >= 1.0) ==")
ok, why = ladder_cell_eligible(30, 1.0)
check("n exactly 30, PF exactly 1.0 -> eligible", ok and "eligible" in why)
ok, why = ladder_cell_eligible(29, 2.5)
check("n=29 -> ineligible (insufficient sample)", (not ok) and "insufficient" in why)
ok, why = ladder_cell_eligible(50, 0.9999)
check("PF@c just below 1.0 -> ineligible (PF gate)", (not ok) and "PF@c" in why)
ok, why = ladder_cell_eligible(31, 1.0001)
check("n=31, PF 1.0001 -> eligible", ok)

print("== ladder selection (max forward PF@c among eligible) ==")
pick, why = select_ladder_cell({1.5: (40, 1.10), 2.0: (35, 1.40), 2.5: (20, 3.00), 3.0: (50, 0.90)})
check("picks max PF@c among ELIGIBLE only (2.5 excluded by n, 3.0 by PF)", pick == 2.0)
pick, why = select_ladder_cell({1.5: (40, 1.20), 3.0: (40, 1.20)})
check("exact tie -> lower RR wins (disclosed tie-break)", pick == 1.5)
pick, why = select_ladder_cell({1.5: (10, 3.00), 3.0: (5, 4.00)})
check("all cells insufficient -> None (champion stays benched)", pick is None)
pick, why = select_ladder_cell({1.5: (30, 1.0), 2.0: (45, 0.8), 2.5: (29, 2.0), 3.0: (31, 0.999)})
check("boundary n=30/PF=1.0 cell is the one that qualifies", pick == 1.5)

print("== R135 outcome space (A advance / B demote / C extend) ==")
o, why = r135_outcome(10, 2.0, 0.50, 2.0)
check("n<30 -> C (extend to Apr-1) regardless of quality", o == "C")
o, why = r135_outcome(30, 1.0, 0.20, 6.0)
check("boundary: PF=1.0, WR=20%, hold=6.0d -> A", o == "A")
o, why = r135_outcome(50, 0.999, 0.30, 3.0)
check("PF just under 1.0 -> B (bleed)", o == "B")
o, why = r135_outcome(50, 1.30, 0.149, 3.0)
check("WR just under 20% -> B (character mismatch)", o == "B")
o, why = r135_outcome(50, 1.30, 0.30, 6.001)
check("loser hold just over 6d -> B (winners not being cut)", o == "B")
o, why = r135_outcome(50, 1.55, 0.34, 3.2)
check("clean match -> A", o == "A")

print("== window & cost math ==")
e = pd.Series([pd.Timestamp("2026-07-01", tz="UTC"),      # exactly 6mo back -> INCLUDED
               pd.Timestamp("2026-06-30 23:59", tz="UTC"), # 1min outside window -> EXCLUDED
               pd.Timestamp("2026-10-01", tz="UTC"),
               pd.Timestamp("2026-12-31", tz="UTC")])
r = pd.Series([1.0, -9.0, -1.0, 2.0])
n, pf = window_pf(e, r, pd.Timestamp("2027-01-01", tz="UTC"))
check("window edge: entry exactly 6mo back INCLUDED, 1-min-earlier EXCLUDED (n=3)", n == 3)
check("PF@c math on synthetic window (1+2)/1 = 3.0", pf is not None and abs(pf - 3.0) < 1e-12)
n2, pf2 = window_pf(e.iloc[[2, 3]], r.iloc[[2, 3]], pd.Timestamp("2026-12-25", tz="UTC"))
check("loser-only subwindow -> PF computed", n2 == 2 and abs(pf2 - 2.0) < 1e-12)
n3, pf3 = window_pf(e.iloc[[0, 3]], r.iloc[[0, 3]], pd.Timestamp("2027-01-01", tz="UTC"))
check("winner-only window (no losers) -> PF None (flagged, not invented)", n3 == 2 and pf3 is None)
t = pd.DataFrame(dict(r=[1.0], entry=[100.0], atr=[50.0]))
check("rc convention: 1.0 - 2*0.0005*100/50 = 0.998",
      abs(cost_adjusted(t).iloc[0] - 0.998) < 1e-12)
check("seq maxDD on [-1, +2, -3] = 3.0", abs(seq_max_dd(pd.Series([-1, 2, -3])) - 3.0) < 1e-12)

print()
if fails:
    print(f"{len(fails)} FAILURE(S): {fails}"); sys.exit(1)
print("ALL DECISION-LOGIC TESTS PASSED")

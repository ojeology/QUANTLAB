#!/usr/bin/env python3
"""Tests for futures infrastructure — synthetic data only, no network, no backtests.
Run: python3 tests/test_futures_infra.py"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rollover import choose_active, splice_raw, panama_adjust, rollover_ledger, prev_session
from futures_costs import cost_r, trade_cost_r
from futures_specs import POINT_VALUE, TICK_VALUE, contract_codes, upcoming_codes

fails = []
def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond: fails.append(name)

days = pd.date_range("2026-01-01", periods=10, freq="D")
def mk(sym, closes, vols):
    return pd.DataFrame(dict(close=closes, volume=vols), index=days)

# Contract A trades all 10 days, volume 1000. Contract B lists day 5, volume 1200 from day 5.
# B's volume exceeds A's for 3 consecutive sessions (days 5,6,7) -> B active from day 7 (k=3).
A = mk("A", [100, 101, 102, 103, 104, 105, 106, 107, 108, 109], [1000]*10)
B = mk("B", [0, 0, 0, 0, 90, 91, 92, 93, 94, 95], [0, 0, 0, 0, 1200, 1200, 1200, 1200, 1200, 1200])
contracts = {"A": A, "B": B}

print("== active-contract selection (volume K-rule, k=3) ==")
active, rolls = choose_active(contracts, k=3)
check("A active from day 1", active.iloc[0] == "A")
check("roll happens on day 7 after 3-session streak (days 5-7)", rolls[1] == days[6])
check("B active on day 7", active.loc[days[6]] == "B")
check("A still active on day 6 (streak incomplete)", active.loc[days[5]] == "A")
check("B stays active through day 10", (active.loc[days[6]:] == "B").all())

print("== raw splice (executable prices only) ==")
raw = splice_raw(contracts, active)
check("raw days 1-6 = contract A closes", np.allclose(raw.loc[days[:6]].values, A.close.loc[days[:6]].values))
check("raw days 7-10 = contract B closes", np.allclose(raw.loc[days[6]:].values, B.close.loc[days[6]:].values))

print("== rollover ledger ==")
led = rollover_ledger(contracts, active, rolls)
check("one roll recorded (A->B)", len(led) == 1 and led.iloc[0]["old"] == "A" and led.iloc[0]["new"] == "B")
check("spread uses PREVIOUS session closes (A6 - B6 = 105 - 91 = 14)", abs(led.iloc[0]["spread"] - 14.0) < 1e-12)

print("== Panama adjustment (indicator-only series) ==")
adj = panama_adjust(raw, led)
raw_jump = raw.loc[days[6]] - raw.loc[days[5]]          # includes the contract spread
adj_jump = adj.loc[days[6]] - adj.loc[days[5]]          # must be pure market move (B7 - B6)
check("raw roll jump includes spread (92 - 105 = -13)", abs(raw_jump - (-13.0)) < 1e-12)
check("adjusted roll jump = B's own move (92 - 91 = 1)", abs(adj_jump - 1.0) < 1e-12)
check("CONTINUITY: adjusted last pre-roll bar == new contract's close there (91)",
      abs(adj.loc[days[5]] - 91.0) < 1e-12)
check("adjusted series equals raw where no rolls occur after (days 7-10)",
      np.allclose(adj.loc[days[6]:].values, raw.loc[days[6]:].values))
check("history shifted by cumulative diff (day1: 100 + (91-105) = 86)", abs(adj.iloc[0] - 86.0) < 1e-12)

print("== edge cases ==")
active2, rolls2 = choose_active({"A": A}, k=3)
check("single contract: active from first bar, no rolls", rolls2[0] == days[0] and len(rolls2) == 1)
check("prev_session returns None at series start", prev_session(pd.Index(days), days[0]) is None)
empty_led = pd.DataFrame(columns=["roll_date", "old", "new", "old_prev_close", "new_prev_close", "spread"])
check("no rolls -> panama returns raw unchanged", np.allclose(panama_adjust(raw, empty_led).values, raw.values))

print("== cost model ==")
check("ES base: 30/(40*50) = 0.015R", abs(cost_r("ES", 30.0, 40.0) - 0.015) < 1e-12)
check("GC conservative table: 55/(25*100) = 0.022R", abs(trade_cost_r("GC", 25.0, "conservative") - 0.022) < 1e-12)
try:
    cost_r("ES", 30.0, 0.0); raised = False
except ValueError:
    raised = True
check("zero ATR raises ValueError (no silent divide-by-zero)", raised)

print("== spec tables & contract codes ==")
check("point values: ES 50, NQ 20, GC 100", POINT_VALUE == {"ES": 50.0, "NQ": 20.0, "GC": 100.0})
check("tick values: ES 12.50, NQ 5.00, GC 10.00", TICK_VALUE == {"ES": 12.50, "NQ": 5.00, "GC": 10.00})
check("GC 2027 codes monthly (GCF27..GCZ27, 12 months)", contract_codes("GC", 2027)[0] == "GCF27" and len(contract_codes("GC", 2027)) == 12)
check("ES 2027 codes quarterly (ESH27,ESM27,ESU27,ESZ27)", contract_codes("ES", 2027) == ["ESH27", "ESM27", "ESU27", "ESZ27"])
u = upcoming_codes("ES", 2026, 12, n=6)
check("ES next codes from Dec-2026 start with ESZ26 then ESH27", u[0] == "ESZ26" and u[1] == "ESH27")
check("GC next codes from Dec-2026 start with GCZ26 then GCF27", upcoming_codes("GC", 2026, 12, n=4)[0] == "GCZ26")
print()
if fails:
    print(f"{len(fails)} FAILURE(S): {fails}"); sys.exit(1)
print("ALL FUTURES-INFRA TESTS PASSED")

"""CONTRACT ROLLOVER ARCHITECTURE — active selection, raw splice, Panama adjustment.
Golden rule (operator-mandated): executable prices are NEVER taken from adjusted series.
  - raw splice      = real, tradable prices of whichever contract is active (contains jumps)
  - panama adjusted = raw + cumulative roll diffs (INDICATOR USE ONLY)
"""
import pandas as pd
import numpy as np

def choose_active(contracts: dict, k: int = 3):
    """Volume-based active-contract selection with a K-session confirmation rule.

    contracts: {sym: DataFrame(index=date, close, volume)} — dated contracts only.
    Rule: the challenger (highest-volume contract on a day other than the incumbent)
    becomes active after its volume exceeds the incumbent's for k consecutive sessions.
    Returns (active: Series date->sym, roll_dates: list of first-active dates).
    """
    idx = sorted(set().union(*[set(c.index) for c in contracts.values()]))
    idx = pd.Index(idx)
    active, roll_dates, streak, challenger = None, [], 0, None
    act = {}
    for d in idx:
        vols = {s: float(c.volume.get(d, np.nan)) for s, c in contracts.items()}
        vols = {s: v for s, v in vols.items() if not np.isnan(v) and v > 0}
        if not vols:
            if active is not None: act[d] = active
            continue
        if active is None:
            active = max(vols, key=vols.get); roll_dates.append(d); act[d] = active; streak = 0
            continue
        others = {s: v for s, v in vols.items() if s != active}
        if not others:
            act[d] = active; streak = 0; continue
        top = max(others, key=others.get)
        if vols[top] > vols[active] and top == challenger:
            streak += 1
        elif vols[top] > vols[active]:
            challenger, streak = top, 1
        else:
            streak = 0; challenger = None
        if streak >= k and top != active:
            active = top; roll_dates.append(d); streak = 0; challenger = None
        act[d] = active
    return pd.Series(act), roll_dates

def prev_session(idx: pd.Index, d) -> pd.Timestamp | None:
    pos = idx.get_loc(d)
    return idx[pos - 1] if isinstance(pos, (int, np.integer)) and pos > 0 else None

def splice_raw(contracts: dict, active: pd.Series):
    """Raw executable-price series from whichever contract is active each day."""
    out = {}
    for d, sym in active.items():
        c = contracts[sym]
        if d in c.index and not np.isnan(c.close.get(d, np.nan)):
            out[d] = float(c.close.get(d))
    return pd.Series(out).sort_index()

def rollover_ledger(contracts: dict, active: pd.Series, roll_dates: list):
    """Per-roll record: old contract, new contract, spread (old_prev - new_prev close).
    The spread is the real, executable roll cost a position crossing the roll pays."""
    rows = []
    for d in roll_dates[1:]:                     # first entry is series start, not a roll
        new_sym = active.get(d)
        old_sym = active.get(prev_session(active.index, d))
        if old_sym is None or new_sym is None or old_sym == new_sym:
            continue
        pi = prev_session(active.index, d)
        old_px = contracts[old_sym].close.get(pi, np.nan)
        new_px = contracts[new_sym].close.get(pi, np.nan)
        rows.append(dict(roll_date=d, old=old_sym, new=new_sym,
                         old_prev_close=old_px, new_prev_close=new_px,
                         spread=old_px - new_px))
    return pd.DataFrame(rows)

def panama_adjust(raw: pd.Series, ledger: pd.DataFrame):
    """Panama (additive) back-adjustment: each roll adds (new_prev - old_prev) to ALL
    bars BEFORE the roll, making the adjusted series continuous at every roll.
    INDICATOR USE ONLY — never executable prices."""
    if ledger is None or len(ledger) == 0:
        return raw.copy()
    adj = raw.copy()
    cum = 0.0
    for _, r in ledger.sort_values("roll_date").iterrows():
        cum += float(r.new_prev_close) - float(r.old_prev_close)
        adj[raw.index < r.roll_date] = raw[raw.index < r.roll_date] + cum
    return adj

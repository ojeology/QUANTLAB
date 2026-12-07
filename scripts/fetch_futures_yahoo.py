"""FUTURES HISTORICAL DATA FETCHER (Yahoo, free tier) — incremental, original-evidence-safe.
Layout (continuous and dated-contract data kept SEPARATE, per operator requirement):
  quantlab_cache/futures/cont/{ROOT}_F_1D.csv       continuous front ('=F'), daily, full history
  quantlab_cache/futures/cont/{ROOT}_F_1H.csv       continuous front, 1H (Yahoo ~730d cap)
  quantlab_cache/futures/contracts/{SYM}.csv        individual dated contracts (currently listed)
Limitations (disclosed): Yahoo '=F' is a front-month continuous splice (NOT back-adjusted);
1H capped ~730 days; expired dated contracts are purged by Yahoo. No paid data is fetched.
"""
import os, sys, glob
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from futures_specs import EXCHANGE, upcoming_codes

ROOTS = ["ES", "NQ", "GC"]
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "quantlab_cache", "futures")
CONT = os.path.join(BASE, "cont"); CONTRACTS = os.path.join(BASE, "contracts")
os.makedirs(CONT, exist_ok=True); os.makedirs(CONTRACTS, exist_ok=True)

def _clean(d: pd.DataFrame) -> pd.DataFrame:
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    return d[~d.index.duplicated(keep="last")].sort_index()

def fetch_incremental(sym, path, interval, period=None):
    """Fetch from the stored last bar forward; merge, dedup, save. Returns (n_new, last_ts)."""
    start = None
    if os.path.exists(path):
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        start = (old.index.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if interval == "1d" else None
    d = yf.download(sym, start=start, period=period, interval=interval,
                    progress=False, auto_adjust=False)
    if d is None or len(d) == 0:
        return 0, (old.index.max() if os.path.exists(path) else None)
    d = _clean(d)
    if interval == "1h" and d.index.tz is not None:
        d.index = d.index.tz_convert("UTC")
    if os.path.exists(path) and interval == "1h":
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        d = pd.concat([old, d]); d = d[~d.index.duplicated(keep="last")].sort_index()
    elif os.path.exists(path) and interval == "1d":
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        d = pd.concat([old, d]); d = d[~d.index.duplicated(keep="last")].sort_index()
    d.to_csv(path)
    return len(d), d.index.max()

def main():
    print("=== CONTINUOUS SERIES ('=F', Yahoo front-month continuous) ===")
    for root in ROOTS:
        sym = f"{root}=F"
        n1, last = fetch_incremental(sym, f"{CONT}/{root}_F_1D.csv", "1d", period="max")
        n2, last1h = fetch_incremental(sym, f"{CONT}/{root}_F_1H.csv", "1h", period="730d")
        print(f"  {sym}: 1D rows={n1} (last {last}) | 1H rows={n2} (last {last1h})")
    print("=== INDIVIDUAL DATED CONTRACTS (currently listed only — Yahoo purges expired) ===")
    for root in ROOTS:
        codes = upcoming_codes(root, 2026, 12, n=6)
        suffix = EXCHANGE[root]
        for code in codes:
            sym = f"{code}.{suffix}"
            try:
                d = yf.download(sym, period="max", interval="1d", progress=False, auto_adjust=False)
                d = _clean(d) if d is not None and len(d) else pd.DataFrame()
            except Exception:
                d = pd.DataFrame()
            if len(d) > 5:
                d.to_csv(f"{CONTRACTS}/{code}.csv")
                print(f"  {sym}: SAVED {d.index.min().date()} -> {d.index.max().date()} ({len(d)} bars)")
            else:
                print(f"  {sym}: no data (skipped)")
    n_c = len(glob.glob(f"{CONTRACTS}/*.csv"))
    print(f"DONE — contracts stored: {n_c} (separate from continuous series)")

if __name__ == "__main__":
    main()

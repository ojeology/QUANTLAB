"""FUTURES INSTRUMENT SPECIFICATIONS — CME Group (ES, NQ, GC)
Static reference table for the futures transfer track. Specs are public CME contract
specifications; costs are the feasibility-report assumptions (base/conservative, retail
all-in, 2026) — pinned per broker before ANY live decision. Research-only.
"""
POINT_VALUE = {"ES": 50.0, "NQ": 20.0, "GC": 100.0}          # USD per 1.0 price point
TICK_SIZE   = {"ES": 0.25, "NQ": 0.25, "GC": 0.10}           # minimum price increment
TICK_VALUE  = {"ES": 12.50, "NQ": 5.00, "GC": 10.00}         # USD per tick
EXCHANGE    = {"ES": "CME", "NQ": "CME", "GC": "CMX"}        # Yahoo suffix root
SESSION     = ("18:00", "17:00")                              # Globex open/close ET (Sun open -> Fri close)
SESSION_NOTE = ("CME trades Sun 18:00 ET -> Fri 17:00 ET with a daily 17:00-18:00 ET "
                "maintenance break; daily bars are session-dated, DST shifts acknowledged.")

# Contract month codes (CME standard): F=Jan G=Feb H=Mar J=Apr K=May M=Jun
# N=Jul Q=Aug U=Sep V=Oct X=Nov Z=Dec. ES/NQ expire quarterly (H,M,U,Z); GC lists all 12.
MONTH_CODES = {"ES": "HMUZ", "NQ": "HMUZ",
               "GC": "FGHJKMNQUVXZ"}

# Cost model (USD round-trip, from FUTURES_TRANSFER_FEASIBILITY.md section 9)
COST_RT_USD = {
    "ES": {"base": 30.0, "conservative": 45.0},   # commission+fees ~$3, spread 1 tick, slip 1-2 ticks
    "NQ": {"base": 14.0, "conservative": 20.0},
    "GC": {"base": 30.0, "conservative": 55.0},
}

def contract_codes(root: str, year: int, months: str = None):
    """All listed contract codes for a root in a year, e.g. GC 2027 -> ['GCF27', ...]."""
    months = months or MONTH_CODES[root]
    return [f"{root}{m}{str(year)[-2:]}" for m in months]

def upcoming_codes(root: str, asof_year: int, asof_month: int, n: int = 6):
    """Next n contract codes (by expiration month) after (asof_year, asof_month).
    ES/NQ expire quarterly (H=Mar, M=Jun, U=Sep, Z=Dec); GC expires every month."""
    months = MONTH_CODES[root]
    if root in ("ES", "NQ"):                       # quarterly: expiry month = (idx+1)*3
        exp = [(y, (months.index(m) + 1) * 3, m) for y in (asof_year - 1, asof_year, asof_year + 1)
               for m in months]
    else:                                          # monthly: expiry month = idx+1
        exp = [(y, months.index(m) + 1, m) for y in (asof_year - 1, asof_year, asof_year + 1)
               for m in months]
    exp = sorted(set(exp))
    nxt = [f"{root}{m}{str(y)[-2:]}" for y, mo, m in exp
           if (y, mo) >= (asof_year, asof_month)][:n]
    return nxt


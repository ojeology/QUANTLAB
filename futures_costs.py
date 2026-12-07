"""FUTURES TRANSACTION-COST MODEL — USD round-trip -> R conversion.
House convention preserved: costs are charged in R (risk units), exactly like the crypto
books (rc = r - cost_R). For futures, R = price-move / ATR(price units), so:

    cost_R = RT_USD / (ATR_price * point_value)

Example (feasibility report section 9): ES, ATR = 40 points, base RT $30
    cost_R = 30 / (40 * 50) = 0.015R
Zero-cost backtests are forbidden; every trade carries a cost in R.
"""
from futures_specs import POINT_VALUE, COST_RT_USD

def cost_r(root: str, rt_usd: float, atr_price: float) -> float:
    """Convert a USD round-trip cost into R for one trade."""
    if atr_price <= 0:
        raise ValueError(f"ATR must be positive, got {atr_price}")
    pv = POINT_VALUE[root]
    return rt_usd / (atr_price * pv)

def trade_cost_r(root: str, atr_price: float, case: str = "base") -> float:
    """Per-trade cost in R using the pinned cost table ('base' or 'conservative')."""
    return cost_r(root, COST_RT_USD[root][case], atr_price)

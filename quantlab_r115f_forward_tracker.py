#!/usr/bin/env python3
"""R115F forward paper tracker (pre-reg: RESEARCH_FRONTIER_R115F.md). PAPER ONLY.
Cell W7/Q8/R3 from R115v2 corrected rerun; 1x accounting; cost-once; rerun any time (idempotent).
Data: bnfut cache (2023-09..2026-09) + CDN extension (monthly funding/klines 2026-10..12,
daily klines Dec). Funding publishes monthly -> rows after last funding asof are price-marked
but funding_pending (excluded from band evaluation until funding lands)."""
import io, pathlib, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

BASE = pathlib.Path("quantlab_cache/bnfut")
EXT = pathlib.Path("quantlab_cache/bnfut_fwd"); EXT.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path("quantlab_output")
SYMS30 = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "LINK", "LTC", "AVAX",
          "DOT", "NEAR", "APT", "SUI", "ATOM", "FIL", "INJ", "ARB", "OP", "ETC",
          "TRX", "XLM", "HBAR", "CRV", "AAVE", "UNI", "TIA", "SEI", "WIF", "PEPE",
          "SHIB", "ORDI", "JUP", "PYTH", "TON", "FET", "LDO", "GRT", "ALGO", "EOS"]
W, Q_MAX, R, COST = 7, 8, 3, 0.0007
WIN0 = pd.Timestamp("2026-12-09")
PAN0 = pd.Timestamp("2026-09-25")
EXT_MONTHS = [(2026, 10), (2026, 11), (2026, 12)]
EXT_DAYS = pd.date_range("2026-12-01", pd.Timestamp.utcnow().tz_localize(None).normalize(), freq="D")

def get(url, tries=2):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.read()
        except Exception:
            time.sleep(0.8 * (k + 1))
    return None

def unzip_rows(blob, cols):
    if not blob:
        return []
    try:
        zf = zipfile.ZipFile(io.BytesIO(blob)); name = zf.namelist()[0]
        df = pd.read_csv(zf.open(name), header=None)
        if not str(df.iloc[0, 0]).replace(".", "").replace("-", "").isdigit():
            df = pd.read_csv(zf.open(name))
        out = []
        for _, r in df.iterrows():
            v = str(r.iloc[0])
            d = v[:10] if "-" in v else pd.to_datetime(int(float(v)), unit="ms").strftime("%Y-%m-%d")
            out.append([d, float(r.iloc[4])] if cols == "kl" else [v, float(r.iloc[-1])])
        return out
    except Exception:
        return []

def ext_rows(s):
    kl, fr = [], []
    for y, m in EXT_MONTHS:
        tag = f"{y}-{m:02d}"
        kl += unzip_rows(get(f"https://data.binance.vision/data/futures/um/monthly/klines/{s}USDT/1d/{s}USDT-1d-{tag}.zip"), "kl")
        fr += unzip_rows(get(f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}USDT/{s}USDT-fundingRate-{tag}.zip"), "fr")
    for d in EXT_DAYS:
        tag = d.strftime("%Y-%m-%d")
        kl += unzip_rows(get(f"https://data.binance.vision/data/futures/um/daily/klines/{s}USDT/1d/{s}USDT-1d-{tag}.zip"), "kl")
    return s, kl, fr

with ThreadPoolExecutor(max_workers=12) as ex:
    jobs = {ex.submit(ext_rows, s): s for s in SYMS30}
    ext_kl, ext_fr = {}, {}
    for f in as_completed(jobs):
        s, kl, fr = f.result()
        ext_kl[s], ext_fr[s] = kl, fr

closes, funds = {}, {}
for s in SYMS30:
    kl_parts, fu_parts = [], []
    fb, ff = BASE / f"{s}_1D.csv", BASE / f"{s}_fund.csv"
    if fb.exists():
        kl_parts.append([[str(r.date)[:10], float(r.close)] for r in pd.read_csv(fb, dtype={"date": str}).itertuples()])
    if ff.exists():
        fd = pd.read_csv(ff)
        fd["ts_ms"] = pd.to_numeric(fd.ts_ms, errors="coerce"); fd["rate"] = pd.to_numeric(fd.rate, errors="coerce")
        fd = fd.dropna(subset=["ts_ms", "rate"])
        fd["d"] = pd.to_datetime(fd.ts_ms, unit="ms").dt.normalize()
        fu_parts.append(list(zip(fd.d.dt.strftime("%Y-%m-%d"), fd.rate)))
    kl_parts.append([[d, c] for d, c in ext_kl.get(s, []) if "-" in str(d)])
    fu_parts.append([(str(v).replace("Z", "").replace("T", " ")[:10] if "-" in str(v) else
                      pd.to_datetime(int(float(v)), unit="ms").strftime("%Y-%m-%d"), r) for v, r in ext_fr.get(s, [])])
    kdf = pd.DataFrame([x for p in kl_parts for x in p], columns=["d", "close"]).drop_duplicates("d").sort_values("d")
    fdf = pd.DataFrame([x for p in fu_parts for x in p], columns=["d", "rate"]).drop_duplicates("d").sort_values("d")
    fdf["d"] = pd.to_datetime(fdf.d)
    if len(kdf):
        closes[s] = pd.Series(kdf.close.values, index=pd.to_datetime(kdf.d))
    if len(fdf):
        funds[s] = fdf.groupby("d").rate.sum()
    pd.DataFrame(kdf).to_csv(EXT / f"{s}_1D_ext.csv", index=False)
    pd.DataFrame(fdf).to_csv(EXT / f"{s}_fund_ext.csv", index=False)

px = pd.DataFrame(closes).sort_index().loc[PAN0:]
fu_raw = pd.DataFrame(funds).reindex(px.index)
scr = (px.loc["2026-10-01":].notna().mean() >= 0.90) & (fu_raw.loc["2026-10-01":].notna().mean() >= 0.90)
univ = [s for s in SYMS30 if scr.get(s, False)]
px = px[univ].ffill()
fu = fu_raw[univ].fillna(0.0)
rets = px.pct_change().fillna(0.0).clip(-0.5, 0.5)
sig = fu.rolling(W, min_periods=5).mean()
D = px.index
print(f"universe F: {len(univ)} -> {univ}")
print(f"price span: {px.index.min().date()} -> {px.index.max().date()} | funding asof: {fu.index[fu.abs().sum(axis=1) > 0].max().date()}")

i_ws = int(np.argmax(D >= WIN0)) if (D >= WIN0).any() else len(D)
fund_last = fu.index[fu.abs().sum(axis=1) > 0].max() if (fu.abs().sum(axis=1) > 0).any() else None
i_fs = 0  # first signal day anchor for CONTEXT rebalances
w = pd.Series(0.0, index=univ)
Q = None
rows = []
for i in range(len(D) - 1):
    t, t1 = D[i], D[i + 1]
    rebal = ((i - i_ws) % R == 0) if i >= i_ws else ((i - i_fs) % R == 0)
    if fund_last is not None and t > fund_last:
        rebal = False  # no real funding yet for t (zero-filled): signal would be diluted -> freeze book (pre-reg R115F)
    wn = None
    if rebal:
        s_ = sig.loc[t].dropna()
        n = len(s_)
        Q = min(Q_MAX, max(3, n // 2)) if n >= 6 else None
        if Q:
            s_ = s_.sort_values()
            wn = pd.Series(0.0, index=univ)
            wn[s_.index[:Q]] = 0.5 / Q
            wn[s_.index[-Q:]] = -0.5 / Q
    cost = COST * float((wn - w).abs().sum()) if wn is not None else 0.0
    if wn is not None:
        w = wn
    r_ = rets.loc[t1]
    f_ = fu.loc[t1]
    price = float((r_ * w).sum())
    fund_short = float(-(w * f_.clip(lower=0)).sum())
    fund_all = float(-(w * f_).sum())
    fund_known = fund_last is not None and t1 <= fund_last
    rows.append(dict(date=t1.date(), signal_asof=t.date(), rebal=int(bool(rebal) and wn is not None), Q=Q if rebal else "",
                     gross_ret=price + fund_all - cost, funding_captured_short=fund_short, cost=cost,
                     funding_known=int(fund_known), phase="OFFICIAL" if t1 >= WIN0 else "CONTEXT",
                     weights="|".join(f"{s}:{w[s]:+.4f}" for s in univ if abs(w[s]) > 1e-9)))
log = pd.DataFrame(rows)
ofc = log[(log.phase == "OFFICIAL") & (log.funding_known == 1)]
if len(ofc):
    eq = (1 + ofc.gross_ret).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    cum = float(eq.iloc[-1] - 1) * 100
    cap = float(ofc.funding_captured_short.sum()) * 100
else:
    dd, cum, cap = 0.0, 0.0, 0.0
print(f"\nOFFICIAL rows (band-eligible): {len(ofc)} | cum_1x {cum:+.2f}% | maxDD_1x {dd * 100:.2f}% | short-leg funding capture {cap:+.3f}%")
pend = log[(log.phase == "OFFICIAL") & (log.funding_known == 0)]
print(f"OFFICIAL rows pending funding (excluded from bands until monthly zip lands): {len(pend)}")
log.to_csv(OUT / "r115f_forward_log.csv", index=False)
reb_rows = log[log.rebal == 1]
last_rebal_asof = reb_rows.iloc[-1].signal_asof if len(reb_rows) else "none-yet"
cur = log.iloc[-1].weights
open(OUT / "r115f_current_weights.csv", "w").write(
    "asof,phase,weights\n" + f"{last_rebal_asof},{log.iloc[-1].phase},{cur}\n")
print(f"\nCURRENT BOOK (signal asof {last_rebal_asof}, frozen until funding lands): {cur}")
print("\nBANDS: PASS = cum>=0 & maxDD<=12% & short-leg capture>0 over official window (eval at horizon, pre-reg R115F)")

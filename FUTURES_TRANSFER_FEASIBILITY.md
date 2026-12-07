# FUTURES_TRANSFER_FEASIBILITY
**Phase 1 — Data & Infrastructure Feasibility Audit · 2026-11-27/12-07 session · read-only research preparation**
Track: test whether R096 (1H crypto champion) and R135 (daily trendline candidate) transfer to CME futures (ES, NQ, GC). **No backtest run, no strategy modified, no capital, no purchases, nothing committed (awaiting approval).**

---

## 1. AVAILABLE DATA SOURCES (probed live this session)

| Source | What it provides | Verified result (this session) | Cost | Verdict |
|---|---|---|---|---|
| **Yahoo `=F` continuous** | Front-month continuous daily OHLCV, 2000→today | ES=F, NQ=F, GC=F: **2000-09→2026-12-07, ~6,620 bars each** (verified live; volumes present) | Free | ✅ PRIMARY free source for daily research |
| **Yahoo 1H intraday** | 1H bars, ~730-day rolling cap | All three: **2024-07-17 → 2026-12-07** (~13.6k bars each) | Free | ⚠ only ~2.4 years — insufficient for 2018–2024 |
| **Yahoo individual dated contracts** | e.g. `GCM27.CMX`, `ESZ26.CME`, `NQH27.CME` | **Active contracts exist with real history** (GCM27: 2021-06→now, 1,368 bars; ESZ26: 2021-09→, 1,312 bars). **Expired contracts are purged** (GCG26.CMX: 404) | Free | ⚠ active contracts only — retroactive 2018 reconstruction impossible from Yahoo |
| **CME CmeWS settlement API** | Daily settlements incl. volume/OI per contract | **HTTP 403 — IP-blocked, explicit anti-scrape terms** | — | ❌ dead from this environment |
| **CFTC COT (Socrata)** | Weekly OI + positioning per contract root | Verified live earlier in project (R122 era) | Free | ✅ OI source for rollover-rule research (weekly granularity) |
| **Databento GLBX.MDP3** | All CME contracts, OHLCV 1s–1d + definitions (expirations) + status | ES/NQ/GC back to **2010-06-06**; **Standard plan $199/mo includes 16+ years of OHLCV**; new accounts get **$125 free credit**; usage-based from $0.50/GB (docs example $280/GB — must call get_cost before buying) | ~$199 (or ~$74 net of credit) | 💰 the named, priced unlock — requires operator approval |
| Sierra Chart / Kibot / CME DataMine / Pinnacle / Norgate | Historical futures packages | e.g. 1y ES 1-min: $26 (Sierra) / $520 (Kibot); DataMine unpublished | Paid | 💰 named alternatives |
| IBKR historical | — | Drops sub-30s bars after 6mo, expired futures after 2y | — | ❌ unsuitable |

## 2. HISTORICAL COVERAGE vs REQUIREMENTS

| Requirement | Free availability | Verdict |
|---|---|---|
| Individual contract OHLCV, daily, 2018→2026 | **Not retroactively obtainable free** (expired contracts purged from Yahoo; CME blocks scraping). Active contracts only (2021→ for several) | ❌ free / 💰 paid unlock |
| Continuous daily 2018→2026 | **Fully covered** (actually 2000→) | ✅ |
| 1H bars 2018→2026 | Only 2024-07→2026-12 free | ❌ free / 💰 paid unlock |
| Expiration dates & contract specs | CME public product pages (manual, free, small table); Databento `definition` schema (paid) | ✅ free (manual) |
| Volume | Present in Yahoo bars (front-month) | ✅ daily / ⚠ 1H only 2.4y |
| Open interest | **Not on Yahoo**; COT weekly (free) | ⚠ weekly-only free |

## 3. DATA COSTS & ACCESS LIMITATIONS

- **Free tier ceiling:** daily research 2000→now ✅ · 1H research 2024-07→now ⚠ · individual-contract execution audit only on currently-listed contracts ⚠ · OI weekly ⚠.
- **The unlock (if approved):** one Databento Standard month ($199; ~$74 with new-user credit; $125 free credit may cover the entire need — **must run their `get_cost` before any purchase**) covers ES/NQ/GC OHLCV + definitions from 2010 — 1H *and* individual contracts *and* expirations in one dataset. This is the cheapest complete path found.
- **Mandate compliance:** no subscription purchased, no account created; all costs documented only.

## 4. CONTRACT ROLLOVER ARCHITECTURE (proposed)

Storage & series — per root (`ES`, `NQ`, `GC`):
1. **Individual contracts** stored raw: `{ROOT}{H,Y}.csv` (e.g. `GCM27.csv`) — never modified after writing.
2. **Active-contract selection:** volume-based (Yahoo) + OI cross-check (COT weekly): the NEXT contract becomes active on the first day it exceeds the current contract's volume for **3 consecutive sessions** (standard practice; K=3 disclosed, tunable only before freezing).
3. **Continuous series (two files, always distinct):**
   - `{ROOT}_cont_raw.csv` — splice of active-contract raw prices (real, executable prices; contains rollover jumps by design).
   - `{ROOT}_cont_adj.csv` — **Panama (additive) back-adjustment**: adjusted price = raw + cumulative rollover diff. Used ONLY for indicator continuity.
4. **Signal generation:** on `cont_adj` where logic is price-level-dependent (R135 pivots/trendlines — drawing lines across a raw rollover gap would be meaningless). R096's features are percentile ranks and ATR-normalized (scale-free) → can run on `cont_raw` directly; adjusted series still recommended for the 1H SVM path for feature consistency.
5. **Execution simulation:** ALWAYS on `cont_raw` of the active contract at real prices. A position held across a rollover is closed on the old contract and reopened on the new at the spread (old − new) charged as an explicit rollover cost — never silently priced from adjusted series.
6. **Golden rule (operator-mandated):** executable profits are NEVER calculated from back-adjusted prices. Adjusted series feed indicators only.
7. **Gaps/missing data:** CME session calendar (Globex Sun 18:00 ET → Fri 17:00 ET, daily 17:00–18:00 maintenance, DST shifts, holidays) → drop non-trading slots; flag bars with volume=0; never forward-fill OHLC within live sessions; treat session boundaries as bar boundaries (1H bars re-indexed on the CME clock, not exchange-local midnight).

## 5. EXISTING CODE REUSABLE (verified this session)

| Component | Location | Reusable? |
|---|---|---|
| Bot-faithful simulator (RR exits, SL-first, time stops, hours window) | `scripts/ql_engine.py::sim_symbol` | ✅ as-is — symbol-agnostic (feats DataFrame + signal mask + cfg) |
| Feature builder (14 lean features, atr14, percentile ranks) | `ql_engine.add_features` | ✅ as-is (scale-free — regime-agnostic) |
| Signal mask + thresholds (walk-forward IS_LOOKBACK=500, RECAL_EVERY=168) | `ql_engine.build_signal_mask`, `compute_thresholds` | ✅ as-is |
| Cost model hook | `ql_engine.cost_adjusted_rs(trades, cost_pct)` | ✅ unchanged; futures cost_pct derived from $ costs ÷ ATR$ (new small converter) |
| Stats, bootstrap, LOAO, Monte-Carlo, max-dd | `ql_engine` (stats_from_trades, bootstrap_pf, loo_symbol_floor, monte_carlo) | ✅ as-is |
| R135 engine (pivots, trendlines, fresh-cross, re-cross exit) | `quantlab_r135_trendline.py` | ✅ logic as-is; input layer becomes continuous-adjusted dailies + active-contract execution layer |
| R096 pipeline (SVM q0.55, 73-symbol sweep, books) | `quantlab_r096_recheck.py` | ✅ pipeline as-is; symbol set = 3 futures roots; data layer new |
| Incremental refresh pattern | `scripts/refresh_okx.py` | ✅ template for the futures fetcher |
| Accounting tests & reporting conventions | `tests/test_accounting.py`; prespec→final-report→commit pattern | ✅ as-is |

## 6. REQUIRED NEW MODULES (design only — none built yet)

1. `scripts/fetch_futures_yahoo.py` — incremental daily+1H fetcher for `=F` and listed dated contracts (refresh_okx pattern; dedup, header sanity).
2. `futures_specs.py` — instrument table: point values (ES $50, NQ $20, GC $100/pt), tick sizes (0.25/0.25/0.10), tick values ($12.50/$5.00/$10.00), sessions, expirations (manual CME table + COT cross-check).
3. `rollover.py` — active selection (volume K-rule + COT OI check), raw splice, Panama adjustment, rollover-cost ledger.
4. `futures_costs.py` — $→R converter: `cost_R = cost_RT_$ / (ATR_price × point_value)`.
5. Gate/report runner — mirrors charter reporting (yearly ledger, halves, holdout).

## 7. R096 TRANSFER SPECIFICATION (no rule changes)

- Preserve: compression-coil definition (BBW/rv percentile ranks), volume-pop trigger, market-wide confirmation gate, SVM RBF q0.55 with the 14 lean features, walk-forward thresholds (IS 500 bars, recal 168), RR ladder exits with SL-first resolution, 1% risk convention, rc cost convention.
- Translate (data handling only): 3 symbols × 1H on the CME clock; rollover-aware continuous series per §4; signal on adjusted series; execution on raw active contract.
- Data dependency: **1H 2018–2024 unavailable free** — see §10 options.

## 8. R135 TRANSFER SPECIFICATION (no rule changes)

- Preserve: w=5 pivot definition (±5-bar extreme, confirmed 5 bars later), 120-day line window, last-two rising/falling pivots, fresh-close-cross entry at close, frozen-line re-cross exit, 10-day time stop, 0.10% RT-equivalent cost in R (re-derived from the futures $ cost model to keep the SAME cost-in-R convention), one open trade per symbol.
- Translate (data handling only): 20-coin set → 3 roots; dailies built from the CME session calendar; signals on `cont_adj` dailies; execution on active-contract raw dailies with rollover-cost ledger entries.
- Free-tier status: **runs on continuous dailies 2018→2026 today**; execution-grade individual-contract audit limited to active contracts until the paid unlock (or forward collection) matures.

## 9. COST MODEL (base case / conservative, retail all-in, 2026)

| Instrument | Commission+fees RT | Spread (ticks) | Slippage RT | Base RT $ | Conservative RT $ | Tick value |
|---|---|---|---|---|---|---|
| ES | $2.50–3.50 | 1 tick ($12.50) | 1–2 ticks | ≈ $27–30 | ≈ $42–45 | $12.50/0.25pt |
| NQ | $2.50–3.50 | 1 tick ($5.00) | 1–2 ticks | ≈ $12–15 | ≈ $17–20 | $5.00/0.25pt |
| GC | $2.70–4.50 | 1–2 ticks ($10–20) | 1–2 ticks | ≈ $23–40 | ≈ $33–55 | $10.00/0.10pt |

Conversion to R: `cost_R = RT$ / (ATR × point_value)` — e.g. ES with ATR 40 pts: base ≈ $30/(40×$50) = 0.015R; GC with ATR $25: base ≈ $30/(25×$100) = 0.012R. **Comparable to the crypto 0.10%-RT convention at daily ATRs — the cost wall (R085–R095, R137) does NOT threaten these frequencies; zero-cost backtests remain forbidden.** Numbers are disclosed assumptions to be pinned per broker before any live decision.

## 10. PROPOSED RESEARCH PROTOCOL (PROPOSED — requires operator approval; NOT existing QuantLab rules)

| Period | Role | R135 (daily) | R096 (1H) |
|---|---|---|---|
| 2018–2022 | development & diagnostics | ✅ free (continuous) | ❌ free-blocked — needs Databento unlock |
| 2023–2024 | validation | ✅ free | ❌ free-blocked |
| 2025–Nov 2026 | **untouched final holdout** | ✅ free | ⚠ free 2024-07→ (overlaps dev if run free) |

Proposed gates (PROPOSED): n ≥ 100 trades · PF@cost ≥ 1.15 · no negative calendar year · both half-period PF ≥ 1.0 · final-holdout PF ≥ 1.10. (Mirror of charter gates + an explicit holdout bar.)

**R096 decision required from operator:** (a) approve the ~$199 (or ~$74 net) Databento unlock → full protocol as specified; (b) run R096 free on the shortened window only (dev 2024-10→2025-09, val+holdout 2025-10→2026-11 — weak, small-n, documented compromise); or (c) record R096-futures as **data-blocked (named feed: Databento GLBX.MDP3)** — the standing R132-style disposition. Recommendation: (a) — cheapest complete path, one-time cost, and it also upgrades R135 to execution-grade.

## 11. KNOWN RISKS & UNRESOLVED QUESTIONS

1. Continuous-series construction is the highest-risk component: a bad splice invalidates every number downstream. Mitigation: rollover dates cross-checked against COT OI crossovers + manual spot-audit of 10 random rollovers before any result is trusted.
2. Yahoo 1H bars are exchange-local-timestamped and DST-shifted (observed); the CME-clock re-index must be tested before R096 runs.
3. Yahoo volume on `=F` = front-month volume; OI is absent — active-selection uses volume primarily, OI weekly cross-check only.
4. Trendline logic on adjusted series assumes Panama adjustment is exact at rollovers; any dividends… (n/a for index futures) / storage-cost… (n/a) — gold has no carry adjustments in Panama; verified approach is standard.
5. Session-time strategy behavior (R096 hour gates) transfers to a market with different liquidity clocks (ETH session thin vs CME RTH) — an empirical question the protocol answers; no pre-tuning allowed.
6. Regime transfer risk: 2024–2026 crypto-era edge may simply not exist in equities/metals — the null hypothesis the protocol is built to test honestly.
7. Unresolved: broker-specific all-in commission table (§9 uses ranges); margin/settlement conventions irrelevant to research but pinned before any live decision.
8. Free continuous data is Yahoo-derived (unofficial); all results on it are labeled diagnostic until cross-verified against a licensed source (the paid unlock provides the cross-check).

## 12. RECOMMENDED NEXT STEP

**Approve one of the R096 data options in §10** (recommend (a): one Databento Standard month, run `get_cost` first, expected ≤ $199). On approval, Phase 2 builds in this order: `futures_specs.py` → `fetch_futures_yahoo.py` (free daily layer, works immediately) → `rollover.py` + splice audit → `futures_costs.py` → R135 transfer run under the proposed protocol → R096 transfer run (once data lands). Every build step lands behind the existing test/report conventions; nothing is committed without approval; no backtest executes until the rollover audit passes.

---
*Probes executed this session: Yahoo continuous (3 roots, verified through 2026-12-07), Yahoo 1H depth (730d cap confirmed), 6 dated-contract symbols (active=live, expired=purged), CME CmeWS (403 anti-scrape), existing GC_F_1D.csv on disk (2000→2026-10-26). No purchases, no backtests, no strategy files touched.*

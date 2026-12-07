# FUTURES TRANSFER — STAGE 3: R096 DATA DECISION (comparison only — nothing purchased)
Prepared 2026-12-07 per staged authorization. The R096 (1H crypto champion) transfer to ES/NQ/GC
needs 1H futures bars 2018→2026. Free coverage verified this session: **1H exists only from
2024-07-17** (Yahoo ~730-day cap). Three paths, exact numbers:

## OPTION 1 — Databento GLBX.MDP3 (full history, paid)
| Item | Verified detail |
|---|---|
| Dataset | CME Globex MDP 3.0 (`GLBX.MDP3`): every CME/CBOT/NYMEX/COMEX contract |
| Coverage | ES/NQ/GC futures + definitions (expirations) **from 2010-06-06** — exceeds the 2018 requirement |
| Schemas | OHLCV bars 1s–1d (L0), trades, definitions, statistics |
| **Exact cost** | **Standard plan $199/month** (May-2026 pricing update); usage-based historical "from $0.50/GB" — but a Databento docs example prices OHLCV-1m at **$280/GB**, so run their `get_cost` BEFORE any purchase |
| **Credit eligibility** | New accounts: **$125 free credit**, expires 6 months after signup; applies to historical downloads or first month of a plan → first Standard month ≈ **$74 net**; the full 1H dataset (2010→, 3 roots) plausibly fits inside one Standard month incl. credit |
| One-time vs recurring | Historical download is one-time; the $199 is a monthly subscription you can cancel after the download month |
| Also unlocks | Execution-grade R135 audit (individual contracts + expirations), CME-clock session handling, OI via statistics schema |

## OPTION 2 — Free shortened window (2024-07 → 2026-12)
| Item | Detail |
|---|---|
| Data on disk now | 13,627 ES / 13,624 NQ / 13,659 GC 1H bars (2024-07-17 → 2026-12-07), fetched & validated |
| Protocol impact | dev(2018–22) and val(2023–24) **impossible**; would collapse to dev ≈ 2024-07→2025-09, val+holdout 2025-10→2026-11 — violating the approved chronological protocol |
| Statistical impact | ~2.3y window ≈ one crypto-era equivalent; n likely < 100 trades on 3 symbols; holdout contaminated by any diagnostic use |
| Verdict | **Weak — documented compromise only; results would be exploratory, not gate-decidable** |

## OPTION 3 — Forward collection (free, slow)
| Item | Detail |
|---|---|
| Mechanism | The built fetcher (`scripts/fetch_futures_yahoo.py`) already stores 1H incrementally; run weekly |
| Timeline | Usable dev window (~1y) by ~2027-12; protocol-compliant validation+holdout not before 2029 |
| Cost | $0 |
| Verdict | **Real but slow; combine with Option 1 if R096-futures matters, or defer R096 and run R135 daily now** |

## RECOMMENDATION (operator decides; nothing purchased)
Run **R135 daily transfer now** (Stage 2 — free data covers its full approved protocol), and treat
R096-futures as **data-blocked pending Option 1**: if the R135 futures result is promising,
one Databento month (~$199/$74-net) un-blocks R096 + upgrades R135 to execution-grade in the
same purchase. If R135-futures fails its gates, R096-futures is unlikely to clear them (same
market, harsher data costs) and Option 3 becomes the free fallback.

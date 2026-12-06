# R087 — SVM keep-rate sweep (more-trades dial)

**Date:** 2026-08-06 | SVM (RBF), 14 features, 73 symbols, walk-forward


## Sweep (q = fraction of signals kept by SVM filter)

| q | trades | t/mo | WR | PF | PF@0.05% | MDD% | prof% | worst | holPF |
|---|---|---|---|---|---|---|---|---|---|
| q0.55 | 326 | 18.4 | 55% | 1.85 | 1.54 | -18.2% | 71% | 2 | 1.50 |
| q0.65 | 351 | 19.8 | 55% | 1.85 | 1.54 | -17.0% | 72% | 2 | 1.45 |
| q0.75 | 370 | 20.9 | 54% | 1.76 | 1.46 | -17.8% | 61% | 2 | 1.37 |
| q0.85 | 380 | 21.5 | 53% | 1.72 | 1.43 | -19.4% | 61% | 2 | 1.33 |
| q0.95 | 387 | 21.7 | 54% | 1.74 | 1.45 | -19.4% | 61% | 2 | 1.33 |
| q1.0 | 541 | 16.5 | 49% | 1.44 | 1.21 | -28.6% | 48% | 3 | 1.33 |

## Verdict

More trades = relax q. Each step up in q adds trades but costs profitable-months and PF. The user can pick their point on this curve.
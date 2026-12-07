# R087 — SVM keep-rate sweep (more-trades dial)

**Date:** 2026-08-06 | SVM (RBF), 14 features, 73 symbols, walk-forward


## Sweep (q = fraction of signals kept by SVM filter)

| q | trades | t/mo | WR | PF | PF@0.05% | MDD% | prof% | worst | holPF |
|---|---|---|---|---|---|---|---|---|---|
| q0.55 | 311 | 17.6 | 57% | 1.98 | 1.65 | -17.1% | 72% | 2 | 1.44 |
| q0.65 | 355 | 20.1 | 55% | 1.87 | 1.55 | -19.1% | 72% | 2 | 1.46 |
| q0.75 | 372 | 21.0 | 54% | 1.76 | 1.46 | -18.4% | 67% | 2 | 1.36 |
| q0.85 | 379 | 21.3 | 54% | 1.75 | 1.45 | -19.0% | 67% | 2 | 1.36 |
| q0.95 | 387 | 21.7 | 54% | 1.76 | 1.46 | -18.4% | 61% | 2 | 1.35 |
| q1.0 | 541 | 16.5 | 49% | 1.44 | 1.21 | -28.6% | 48% | 3 | 1.33 |

## Verdict

More trades = relax q. Each step up in q adds trades but costs profitable-months and PF. The user can pick their point on this curve.
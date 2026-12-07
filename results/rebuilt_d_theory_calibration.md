# Rebuilt Exp D (Round 3): Full-2^B-History Calibration (d^+ > 0), Short-Check Impossibility & Out-of-Sample tau

- **Full-2^B-History 3-State DP Game (B=1..8):** violations = `0/8`, `d^+ > 0` in `8/8` budgets, positive LB in `7/8`, positive info term in `5/8` (true regret min at `B=7`, LB min at `B=8`)
- **Constructive Short-Check Impossibility (B=200, W=150, H=20,000):** `TV_{B+W} = 0.0000`, gain on benign $M_A$ if deploy = `+0.1960`, fallback loss on delayed $M_B$ even if revert = `-0.4426`
- **Out-of-sample `d_occ_obs * dev_tau_fit` vs fresh-seed held-out-probe 25k CRN loss:** Spearman = `+0.3262`

## Full-2^B-History 3-State Calibration (All Budgets B = 1..8, Strictly Positive d^+)

| B | 2^B Hist | TV (Full) | TV (Count) | VOI_post | d+ | Info Term | Thm 1 LB | True Bayes Regret | Reg/LB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.1616 | 0.1616 | 0.0700 | 0.0062 | +0.0525 | +0.0482 | +0.0668 | 1.39x |
| 2 | 4 | 0.2346 | 0.2167 | 0.0700 | 0.0151 | +0.0385 | +0.0335 | +0.0611 | 1.82x |
| 3 | 8 | 0.3010 | 0.3010 | 0.0700 | 0.0242 | +0.0248 | +0.0217 | +0.0570 | 2.63x |
| 4 | 16 | 0.3682 | 0.3614 | 0.0700 | 0.0327 | +0.0116 | +0.0123 | +0.0548 | 4.46x |
| 5 | 32 | 0.4221 | 0.3937 | 0.0700 | 0.0402 | +0.0003 | +0.0061 | +0.0534 | 8.81x |
| 6 | 64 | 0.4718 | 0.4537 | 0.0700 | 0.0466 | -0.0097 | +0.0021 | +0.0523 | 25.15x |
| 7 | 128 | 0.5151 | 0.4840 | 0.0700 | 0.0523 | -0.0183 | +0.0001 | +0.0521 | 866.53x |
| 8 | 256 | 0.5518 | 0.5112 | 0.0700 | 0.0573 | -0.0260 | -0.0004 | +0.0525 | --- |

## Non-Circular Out-of-Sample Recovery Time (`match` on Dev -> Held-Out Probes on Fresh Test Seeds)

| Rival Family | Dev `tau_fit` (from `match`, t<=2.5k) [95% CI] | Fresh Test 25k Loss (Held-Out Probes) [95% CI] |
|---|---:|---:|
| `stationary_eps005` | 93.3 [81.5, 100.7] | +0.0001 [+0.0001, +0.0001] |
| `logit_qre_inertia` | 156.0 [0.0, 436.7] | -0.0001 [-0.0004, +0.0002] |
| `fictitious_play` | 325.7 [71.2, 650.7] | +0.0005 [-0.0000, +0.0011] |
| `q_const_eps005` | 444.9 [297.4, 591.0] | +0.0192 [-0.0044, +0.0426] |
| `q_continuing_decay` | 450.3 [328.2, 572.8] | +0.0271 [-0.0025, +0.0559] |

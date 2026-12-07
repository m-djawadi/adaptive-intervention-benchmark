# Rebuilt Exp D: Theorem 1 Calibration & Recovery-Time Carryover Scaling

- **Exact DP 2-regime game violations:** 0/6 | **Non-vacuous positive RHS:** 6/6 | **Positive info term:** 6/6
- **Combined predictor `d_occ * tau_eff` vs CRN 10k loss:** Spearman = `+0.1485`

## Exact DP Game: Theorem 1 Lower Bound vs. True Bayes-Optimal Regret

| B | TV_B | VOI_post | d+ | Info Term | Thm 1 LB | True Bayes Regret | Tightness Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.150 | 0.060 | 0.000 | +0.0510 | +0.0447 | +0.0695 | +0.0248 |
| 2 | 0.383 | 0.060 | 0.000 | +0.0371 | +0.0311 | +0.0787 | +0.0476 |
| 3 | 0.499 | 0.060 | 0.000 | +0.0301 | +0.0283 | +0.0861 | +0.0578 |
| 4 | 0.567 | 0.060 | 0.000 | +0.0260 | +0.0308 | +0.0823 | +0.0515 |
| 6 | 0.752 | 0.060 | 0.000 | +0.0149 | +0.0391 | +0.0920 | +0.0529 |
| 8 | 0.847 | 0.060 | 0.000 | +0.0092 | +0.0558 | +0.1046 | +0.0488 |

## Empirical Recovery Burden tau_eff Across Calvano Rival Families

| Rival Family | tau_eff [95% CI] | CRN Post-Revert Loss (T=2.5k) [95% CI] |
|---|---:|---:|
| `stationary_eps005` | 50.9 [48.8, 54.1] | +0.0008 [+0.0007, +0.0009] |
| `logit_qre_inertia` | 791.0 [551.5, 1076.5] | -0.0002 [-0.0024, +0.0023] |
| `fictitious_play` | 15140.1 [13251.6, 16915.7] | +0.0092 [+0.0067, +0.0119] |
| `q_const_eps005` | 7721.4 [3614.8, 13335.8] | +0.0550 [+0.0316, +0.0819] |
| `q_continuing_decay` | 12789.3 [3615.2, 27387.5] | +0.0506 [+0.0304, +0.0719] |

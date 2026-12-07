# Stage 3: Opponent Memory Sweep & L1 Policy-Distance Audit

- **Sessions:** 50 | **Post-revert horizon:** 100,000

## Part 3.1: Matched Post-Revert Fallback Loss After B=1,000 Undercut-2

| Opponent parameter config | Post-Revert Loss [95% CI] |
|---|---:|
| `alpha=0.02_eps=0.05_D=0` | -0.0004 [-0.0039, +0.0031] |
| `alpha=0.08_eps=0.05_D=0` | +0.0052 [-0.0149, +0.0242] |
| `alpha=0.15_eps=0.05_D=0` | -0.0057 [-0.0338, +0.0189] |
| `alpha=0.30_eps=0.05_D=0` | +0.0455 [-0.0009, +0.0928] |
| `alpha=0.15_eps=0.01_D=0` | +0.0170 [+0.0027, +0.0329] |
| `alpha=0.15_eps=0.15_D=0` | +0.0089 [-0.0073, +0.0344] |
| `alpha=0.15_eps=0.05_D=250` | -0.0015 [-0.0174, +0.0115] |
| `alpha=0.15_eps=0.05_D=1000` | -0.0000 [-0.0001, +0.0000] |
| `alpha=0.15_eps=0.05_D=3000` | +0.0000 [+0.0000, +0.0000] |
| `fp_decay=0.90` | +0.0252 [+0.0242, +0.0262] |
| `fp_decay=0.99` | +0.0075 [+0.0068, +0.0081] |
| `fp_decay=0.999` | +0.0017 [+0.0014, +0.0020] |

## Part 3.3: Does L1 Policy Distance Predict Fallback Damage? (N = 1400)

- **Spearman(unweighted L1, Q post-revert loss):** `-0.0503` (Pearson `+0.0025`)
- **Spearman(visited-state occupancy divergence, Q loss):** `+0.2549` (Pearson `+0.1686`)
- **Small L1 <= 0.05 false reassurance check (n=1063):** mean loss `+0.0099`, 95th pct `+0.0444`, **worst-case loss `+0.6566`**

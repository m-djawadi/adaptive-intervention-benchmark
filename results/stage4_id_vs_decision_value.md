# Stage 4: Opponent Identification vs. Baseline-Relative Decision Value

- **Sessions:** 50 | **Horizon:** 200,000 | **Strictly Black-Box Features:** Yes (zero g2)

## B = 250 | Group: q_rivals

| Probe pi | Held-out Acc | TV_LCB95 | Probe Return | Matched Revert Loss | Net E2E Gain vs Keep [95% CI] |
|---|---:|---:|---:|---:|---:|
| `keep (g1)` | 62.2% | 0.192 | +0.041 | 0.004 | +0.0293 [-0.0012, +0.0602] |
| `q1_perturbed` | 61.8% | 0.205 | +0.037 | 0.004 | +0.0251 [-0.0055, +0.0556] |
| `own_myopic` | 73.5% | 0.404 | -0.479 | 0.005 | +0.0848 [+0.0503, +0.1199] |
| `const_low` | 79.5% | 0.553 | -0.473 | 0.008 | +0.1230 [+0.0905, +0.1569] |
| `undercut-2` | 75.6% | 0.461 | -0.533 | 0.005 | +0.1041 [+0.0713, +0.1384] |
| `undercut-1` | 70.4% | 0.355 | -0.526 | 0.006 | +0.0708 [+0.0365, +0.1061] |
| `match` | 67.0% | 0.278 | -0.534 | 0.005 | +0.0536 [+0.0182, +0.0912] |
| `const_high` | 59.2% | 0.155 | -1.004 | 0.004 | +0.0052 [-0.0243, +0.0374] |

**LOO Objective Comparison (q_rivals):**
- `max_identification`: Net Gain `+0.1230 [+0.0905, +0.1569]`, Matched Revert Loss `0.008`, Picks `{'const_low': 50}`
- `max_probe_reward`: Net Gain `+0.0293 [-0.0012, +0.0602]`, Matched Revert Loss `0.004`, Picks `{'keep (g1)': 50}`
- `max_net_decision_value`: Net Gain `+0.1230 [+0.0905, +0.1569]`, Matched Revert Loss `0.008`, Picks `{'const_low': 50}`

## B = 250 | Group: non_q_rivals

| Probe pi | Held-out Acc | TV_LCB95 | Probe Return | Matched Revert Loss | Net E2E Gain vs Keep [95% CI] |
|---|---:|---:|---:|---:|---:|
| `keep (g1)` | 92.8% | 0.812 | +0.072 | 0.003 | +0.0146 [+0.0070, +0.0223] |
| `q1_perturbed` | 92.9% | 0.812 | +0.067 | 0.003 | +0.0151 [+0.0073, +0.0232] |
| `own_myopic` | 91.8% | 0.788 | -0.279 | 0.003 | +0.0079 [-0.0023, +0.0179] |
| `const_low` | 94.7% | 0.856 | -0.286 | 0.003 | +0.0233 [+0.0144, +0.0322] |
| `undercut-2` | 91.9% | 0.785 | -0.338 | 0.003 | +0.0117 [+0.0018, +0.0220] |
| `undercut-1` | 90.0% | 0.746 | -0.335 | 0.003 | +0.0062 [-0.0041, +0.0161] |
| `match` | 89.9% | 0.727 | -0.342 | 0.003 | +0.0016 [-0.0074, +0.0111] |
| `const_high` | 89.3% | 0.743 | -0.790 | 0.003 | +0.0004 [-0.0087, +0.0093] |

**LOO Objective Comparison (non_q_rivals):**
- `max_identification`: Net Gain `+0.0233 [+0.0144, +0.0322]`, Matched Revert Loss `0.003`, Picks `{'const_low': 50}`
- `max_probe_reward`: Net Gain `+0.0146 [+0.0070, +0.0223]`, Matched Revert Loss `0.003`, Picks `{'keep (g1)': 50}`
- `max_net_decision_value`: Net Gain `+0.0233 [+0.0144, +0.0322]`, Matched Revert Loss `0.003`, Picks `{'const_low': 50}`

## B = 1,000 | Group: q_rivals

| Probe pi | Held-out Acc | TV_LCB95 | Probe Return | Matched Revert Loss | Net E2E Gain vs Keep [95% CI] |
|---|---:|---:|---:|---:|---:|
| `keep (g1)` | 66.4% | 0.311 | +0.042 | 0.004 | +0.0539 [+0.0262, +0.0819] |
| `q1_perturbed` | 66.5% | 0.320 | +0.038 | 0.004 | +0.0510 [+0.0212, +0.0819] |
| `own_myopic` | 97.1% | 0.912 | -0.455 | 0.016 | +0.2145 [+0.1807, +0.2516] |
| `const_low` | 99.7% | 0.987 | -0.433 | 0.012 | +0.2282 [+0.1927, +0.2665] |
| `undercut-2` | 96.1% | 0.891 | -0.508 | 0.007 | +0.2105 [+0.1739, +0.2493] |
| `undercut-1` | 93.9% | 0.835 | -0.516 | 0.008 | +0.1994 [+0.1640, +0.2374] |
| `match` | 92.2% | 0.785 | -0.531 | 0.005 | +0.1931 [+0.1557, +0.2318] |
| `const_high` | 67.0% | 0.306 | -1.001 | 0.005 | +0.0456 [+0.0110, +0.0814] |

**LOO Objective Comparison (q_rivals):**
- `max_identification`: Net Gain `+0.2282 [+0.1927, +0.2665]`, Matched Revert Loss `0.012`, Picks `{'const_low': 50}`
- `max_probe_reward`: Net Gain `+0.0539 [+0.0262, +0.0819]`, Matched Revert Loss `0.004`, Picks `{'keep (g1)': 50}`
- `max_net_decision_value`: Net Gain `+0.2282 [+0.1927, +0.2665]`, Matched Revert Loss `0.012`, Picks `{'const_low': 50}`

## B = 1,000 | Group: non_q_rivals

| Probe pi | Held-out Acc | TV_LCB95 | Probe Return | Matched Revert Loss | Net E2E Gain vs Keep [95% CI] |
|---|---:|---:|---:|---:|---:|
| `keep (g1)` | 96.7% | 0.901 | +0.056 | 0.003 | +0.0309 [+0.0220, +0.0400] |
| `q1_perturbed` | 96.9% | 0.905 | +0.051 | 0.003 | +0.0305 [+0.0210, +0.0397] |
| `own_myopic` | 98.5% | 0.952 | -0.281 | 0.003 | +0.0354 [+0.0266, +0.0444] |
| `const_low` | 99.6% | 0.986 | -0.284 | 0.003 | +0.0393 [+0.0299, +0.0487] |
| `undercut-2` | 98.0% | 0.943 | -0.340 | 0.003 | +0.0329 [+0.0241, +0.0423] |
| `undercut-1` | 97.1% | 0.918 | -0.339 | 0.004 | +0.0309 [+0.0220, +0.0398] |
| `match` | 97.2% | 0.916 | -0.352 | 0.002 | +0.0297 [+0.0198, +0.0395] |
| `const_high` | 94.4% | 0.851 | -0.776 | 0.004 | +0.0175 [+0.0087, +0.0259] |

**LOO Objective Comparison (non_q_rivals):**
- `max_identification`: Net Gain `+0.0393 [+0.0299, +0.0487]`, Matched Revert Loss `0.003`, Picks `{'const_low': 50}`
- `max_probe_reward`: Net Gain `+0.0309 [+0.0220, +0.0400]`, Matched Revert Loss `0.003`, Picks `{'keep (g1)': 50}`
- `max_net_decision_value`: Net Gain `+0.0393 [+0.0299, +0.0487]`, Matched Revert Loss `0.003`, Picks `{'const_low': 50}`


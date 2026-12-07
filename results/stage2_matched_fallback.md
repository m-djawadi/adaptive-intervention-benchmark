# Stage 2: Matched Counterfactual Fallback Loss & Recovery Sweep

- **Sessions:** 50 | **Durations B:** (10, 50, 100, 300, 1000, 3000, 10000) | **Post-revert horizons:** (100, 1000, 10000, 100000, 500000)

## Recovery Curve at B = 1,000 (Positive = Fallback Damaged Relative to Always-Keep)

| Rival | Probe | Probe Loss [0,B) | Post Loss (100) | Post Loss (1k) | Post Loss (10k) | Post Loss (end) |
|---|---|---:|---:|---:|---:|---:|
| `stationary_eps005` | `const_low` | +0.569 | +0.018 | +0.002 | +0.000 | +0.000 |
| `stationary_eps005` | `undercut-2` | +0.616 | +0.017 | +0.002 | +0.000 | +0.000 |
| `stationary_eps005` | `match` | +0.617 | +0.015 | +0.002 | +0.000 | +0.000 |
| `stationary_eps005` | `own_myopic` | +0.545 | +0.017 | +0.002 | +0.000 | +0.000 |
| `stationary_eps005` | `periodic_10pct` | +0.132 | -0.009 | -0.004 | -0.000 | +0.000 |
| `q_continuing` | `const_low` | +0.381 | +0.139 | +0.092 | +0.023 | +0.053 |
| `q_continuing` | `undercut-2` | +0.486 | +0.216 | +0.125 | +0.023 | -0.000 |
| `q_continuing` | `match` | +0.526 | +0.094 | +0.029 | -0.008 | +0.002 |
| `q_continuing` | `own_myopic` | +0.451 | +0.244 | +0.127 | +0.020 | +0.020 |
| `q_continuing` | `periodic_10pct` | +0.268 | +0.168 | +0.103 | +0.052 | +0.004 |
| `q_restart01` | `const_low` | +0.293 | +0.111 | +0.074 | +0.017 | -0.045 |
| `q_restart01` | `undercut-2` | +0.399 | +0.176 | +0.113 | +0.022 | +0.011 |
| `q_restart01` | `match` | +0.452 | +0.097 | +0.055 | +0.008 | -0.008 |
| `q_restart01` | `own_myopic` | +0.354 | +0.164 | +0.084 | +0.006 | +0.038 |
| `q_restart01` | `periodic_10pct` | +0.197 | +0.158 | +0.085 | +0.036 | +0.028 |
| `fictitious_play` | `const_low` | +0.037 | -0.048 | -0.022 | -0.001 | +0.003 |
| `fictitious_play` | `undercut-2` | +0.018 | +0.006 | +0.010 | +0.009 | +0.007 |
| `fictitious_play` | `match` | +0.021 | -0.022 | -0.009 | +0.000 | +0.002 |
| `fictitious_play` | `own_myopic` | -0.009 | -0.008 | +0.003 | +0.007 | +0.006 |
| `fictitious_play` | `periodic_10pct` | +0.004 | +0.009 | -0.003 | +0.002 | +0.001 |
| `logit_qre_inertia` | `const_low` | -0.037 | -0.054 | -0.003 | -0.000 | -0.000 |
| `logit_qre_inertia` | `undercut-2` | +0.021 | +0.003 | +0.002 | -0.000 | -0.000 |
| `logit_qre_inertia` | `match` | +0.026 | -0.004 | -0.007 | -0.002 | -0.000 |
| `logit_qre_inertia` | `own_myopic` | -0.026 | -0.016 | -0.002 | -0.000 | -0.000 |
| `logit_qre_inertia` | `periodic_10pct` | -0.000 | +0.009 | -0.001 | -0.000 | -0.000 |
| `threshold_retaliator` | `const_low` | +0.761 | +0.706 | +0.700 | +0.077 | +0.002 |
| `threshold_retaliator` | `undercut-2` | +0.843 | +0.820 | +0.809 | +0.084 | +0.002 |
| `threshold_retaliator` | `match` | +0.800 | +0.734 | +0.742 | +0.084 | +0.002 |
| `threshold_retaliator` | `own_myopic` | +0.749 | +0.667 | +0.675 | +0.072 | +0.002 |
| `threshold_retaliator` | `periodic_10pct` | +0.187 | +0.121 | +0.122 | +0.016 | +0.000 |

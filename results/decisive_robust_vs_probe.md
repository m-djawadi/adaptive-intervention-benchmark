# Decisive Benchmark: Robust Mixture/Minimax & Online Controllers vs. Probes

- **Sessions:** 100 | **Opponents:** 1 stationary + 5 adaptive (incl. Fictitious Play, Logit QRE, WoLF-PHC, REINFORCE, Delayed-Q D=2,000)

## Horizon H=2,000

| Method | Info | Stationary | Adaptive (mean of 5) | Balanced 50/50 [95% CI] |
|---|---|---:|---:|---:|
| `always_keep` | Strict black-box | +0.000 | +0.000 | +0.000 [+0.000, +0.000] |
| `random_pick` | Strict black-box | -0.463 | -0.201 | -0.332 [-0.381, -0.284] |
| `passive_log_frozen_br` | Strict black-box | -0.355 | -0.175 | -0.265 [-0.296, -0.236] |
| `seq_halving_b1000` | Strict black-box | -0.099 | -0.040 | -0.069 [-0.073, -0.065] |
| `online_sliding_ucb` | Strict black-box | -0.488 | -0.226 | -0.357 [-0.372, -0.341] |
| `online_exp3` | Strict black-box | -0.473 | -0.226 | -0.349 [-0.369, -0.330] |
| `online_q_relearner` | Strict black-box | -0.093 | -0.061 | -0.077 [-0.085, -0.069] |
| `robust_mixture_50_50_b0` | PI2, no g2 | -0.593 | -0.241 | -0.417 [-0.439, -0.396] |
| `robust_minimax_b0` | PI2, no g2 | -0.528 | -0.194 | -0.361 [-0.387, -0.335] |
| `pi2_twostage_probe_b1000` | PI2, no g2 | -0.222 | -0.087 | -0.155 [-0.163, -0.146] |

## Horizon H=5,000

| Method | Info | Stationary | Adaptive (mean of 5) | Balanced 50/50 [95% CI] |
|---|---|---:|---:|---:|
| `always_keep` | Strict black-box | +0.000 | +0.000 | +0.000 [+0.000, +0.000] |
| `random_pick` | Strict black-box | -0.463 | -0.178 | -0.321 [-0.368, -0.274] |
| `passive_log_frozen_br` | Strict black-box | -0.356 | -0.194 | -0.275 [-0.304, -0.247] |
| `seq_halving_b1000` | Strict black-box | -0.039 | -0.014 | -0.026 [-0.029, -0.024] |
| `online_sliding_ucb` | Strict black-box | -0.370 | -0.169 | -0.269 [-0.280, -0.258] |
| `online_exp3` | Strict black-box | -0.480 | -0.212 | -0.346 [-0.363, -0.329] |
| `online_q_relearner` | Strict black-box | -0.084 | -0.084 | -0.084 [-0.092, -0.076] |
| `robust_mixture_50_50_b0` | PI2, no g2 | -0.593 | -0.208 | -0.400 [-0.421, -0.380] |
| `robust_minimax_b0` | PI2, no g2 | -0.527 | -0.164 | -0.345 [-0.371, -0.321] |
| `pi2_twostage_probe_b1000` | PI2, no g2 | -0.089 | -0.035 | -0.062 [-0.065, -0.058] |

## Horizon H=20,000

| Method | Info | Stationary | Adaptive (mean of 5) | Balanced 50/50 [95% CI] |
|---|---|---:|---:|---:|
| `always_keep` | Strict black-box | +0.000 | +0.000 | +0.000 [+0.000, +0.000] |
| `random_pick` | Strict black-box | -0.462 | -0.119 | -0.290 [-0.336, -0.247] |
| `passive_log_frozen_br` | Strict black-box | -0.356 | -0.198 | -0.277 [-0.304, -0.250] |
| `seq_halving_b1000` | Strict black-box | -0.009 | -0.002 | -0.005 [-0.006, -0.004] |
| `online_sliding_ucb` | Strict black-box | -0.262 | -0.117 | -0.189 [-0.196, -0.182] |
| `online_exp3` | Strict black-box | -0.476 | -0.174 | -0.325 [-0.340, -0.309] |
| `online_q_relearner` | Strict black-box | -0.058 | -0.103 | -0.080 [-0.089, -0.071] |
| `robust_mixture_50_50_b0` | PI2, no g2 | -0.593 | -0.114 | -0.354 [-0.374, -0.333] |
| `robust_minimax_b0` | PI2, no g2 | -0.528 | -0.087 | -0.308 [-0.332, -0.284] |
| `pi2_twostage_probe_b1000` | PI2, no g2 | -0.022 | -0.008 | -0.015 [-0.016, -0.014] |

## Horizon H=200,000

| Method | Info | Stationary | Adaptive (mean of 5) | Balanced 50/50 [95% CI] |
|---|---|---:|---:|---:|
| `always_keep` | Strict black-box | +0.000 | +0.000 | +0.000 [+0.000, +0.000] |
| `random_pick` | Strict black-box | -0.462 | -0.029 | -0.246 [-0.288, -0.206] |
| `passive_log_frozen_br` | Strict black-box | -0.357 | -0.200 | -0.278 [-0.305, -0.252] |
| `seq_halving_b1000` | Strict black-box | +0.000 | -0.001 | -0.000 [-0.001, +0.001] |
| `online_sliding_ucb` | Strict black-box | -0.027 | +0.051 | +0.012 [+0.004, +0.021] |
| `online_exp3` | Strict black-box | -0.347 | -0.042 | -0.195 [-0.207, -0.182] |
| `online_q_relearner` | Strict black-box | +0.039 | -0.046 | -0.004 [-0.020, +0.013] |
| `robust_mixture_50_50_b0` | PI2, no g2 | -0.593 | +0.095 | -0.249 [-0.270, -0.228] |
| `robust_minimax_b0` | PI2, no g2 | -0.528 | +0.042 | -0.243 [-0.267, -0.220] |
| `pi2_twostage_probe_b1000` | PI2, no g2 | -0.002 | -0.002 | -0.002 [-0.003, -0.002] |


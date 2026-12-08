# Round 4 Exp E: Continuous-State Deep RL Domain (PyTorch GPU Online DQN, PPO/Actor-Critic & 2x2 Weight Restoration)

- **Backend:** `cuda` (`NVIDIA GeForce RTX 4060 Ti`) | **Dev Roots:** 80 | **Fresh Test Roots:** 200 | **MLP:** `6 -> 128 -> 128 -> 21` | **Elapsed:** 8209.76s
- **Null control max |error| across all 4 neural branches:** `0.00000000`
- **Neural Rollback Audit:** False-safe short rollbacks `28.8%` | Online DQN canary abort rate `9.3%`

## A. 2x2 Neural State-Restoration Factorial (`s_B in R^6` vs `MLP Weights + Adam + Replay theta_B` at T_rev = 1000)

| Neural Opponent | Probe | Total (1000) | Public s_B (1000) | Neural theta_B (1000) | Neural Share | Post (14700) [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `frozen_mlp_eps005` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `frozen_mlp_eps005` | `undercut_2` | +0.0003 | +0.0003 | +0.0000 | n/a | +0.0000 [-0.0001,+0.0001] |
| `frozen_mlp_eps005` | `const_low_anchor` | -0.0012 | -0.0012 | +0.0000 | n/a | -0.0001 [-0.0002,-0.0000] |
| `online_dqn_replay` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `online_dqn_replay` | `undercut_2` | -0.3125 | +0.0043 | -0.2927 | 93.7% | -0.0262 [-0.0410,-0.0144] |
| `online_dqn_replay` | `const_low_anchor` | +0.0411 | +0.0012 | +0.0358 | 87.1% | -0.0103 [-0.0243,+0.0006] |
| `online_mlp_boltzmann` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `online_mlp_boltzmann` | `undercut_2` | -0.2127 | +0.0305 | -0.2314 | 108.8% | -0.1469 [-0.2226,-0.0644] |
| `online_mlp_boltzmann` | `const_low_anchor` | +0.1401 | -0.0108 | +0.0895 | 63.9% | +0.1269 [+0.0453,+0.2150] |
| `delayed_dqn_target` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `delayed_dqn_target` | `undercut_2` | -0.1470 | -0.0055 | -0.1491 | 101.4% | -0.0046 [-0.0145,+0.0065] |
| `delayed_dqn_target` | `const_low_anchor` | +0.0218 | +0.0129 | +0.0014 | 6.4% | +0.0087 [-0.0032,+0.0207] |
| `online_ppo_ac` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `online_ppo_ac` | `undercut_2` | -0.1154 | -0.0023 | -0.1150 | 99.7% | -0.2047 [-0.2669,-0.1453] |
| `online_ppo_ac` | `const_low_anchor` | +0.6748 | +0.0106 | +0.6454 | 95.6% | +0.1485 [+0.0863,+0.2067] |
| `online_double_dqn_const` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `online_double_dqn_const` | `undercut_2` | -0.2270 | +0.0119 | -0.2141 | 94.3% | -0.0098 [-0.0171,-0.0032] |
| `online_double_dqn_const` | `const_low_anchor` | +0.0431 | +0.0013 | +0.0495 | 114.9% | -0.0037 [-0.0096,+0.0020] |
| `neural_trigger_retaliator` | `keep_mlp` | +0.0000 | +0.0000 | +0.0000 | n/a | +0.0000 [+0.0000,+0.0000] |
| `neural_trigger_retaliator` | `undercut_2` | +0.0696 | -0.0006 | +0.0691 | 99.3% | +0.0047 [+0.0043,+0.0051] |
| `neural_trigger_retaliator` | `const_low_anchor` | +0.0640 | -0.0012 | +0.0637 | 99.5% | +0.0044 [+0.0040,+0.0047] |

## B. Deep RL Method & Canary-Rollback Comparison (H = 20,000, Worst Family First)

| Method | Seen Mean [95% CI] | Seen Harm | Seen Worst Family | Held-Out Mean [95% CI] | Held-Out Harm | Held-Out Worst Family |
|---|---:|---:|---|---:|---:|---|
| `always_keep` | +0.0000 [+0.0000,+0.0000] | 0.0% | `frozen_mlp_eps005` (+0.000) | +0.0000 [+0.0000,+0.0000] | 0.0% | `online_ppo_ac` (+0.000) |
| `gated_probe_exploit` | +0.2560 [+0.2145,+0.2964] | 21.1% | `frozen_mlp_eps005` (-0.009) | +0.1474 [+0.1150,+0.1786] | 21.0% | `online_ppo_ac` (-0.107) |
| `gated_ood_guard` | +0.2477 [+0.2080,+0.2885] | 21.5% | `frozen_mlp_eps005` (-0.009) | +0.1445 [+0.1118,+0.1759] | 21.0% | `online_ppo_ac` (-0.107) |
| `gated_canary_rollback` | +0.1772 [+0.1422,+0.2128] | 20.9% | `frozen_mlp_eps005` (+0.008) | +0.1391 [+0.1077,+0.1699] | 21.0% | `online_ppo_ac` (-0.107) |
| `conservative_ucb_valid` | +0.2303 [+0.2045,+0.2577] | 4.5% | `frozen_mlp_eps005` (+0.093) | +0.1370 [+0.1174,+0.1575] | 15.8% | `neural_trigger_retaliator` (-0.015) |
| `conservative_ucb_oracle_mu0` | +0.4241 [+0.3935,+0.4555] | 0.6% | `frozen_mlp_eps005` (+0.115) | +0.2859 [+0.2656,+0.3065] | 19.7% | `neural_trigger_retaliator` (-0.015) |
| `safe_exploit_gift` | +0.2830 [+0.2540,+0.3120] | 3.8% | `frozen_mlp_eps005` (+0.099) | +0.1669 [+0.1450,+0.1896] | 10.3% | `neural_trigger_retaliator` (-0.010) |
| `tau_safe_probe` | +0.1526 [+0.1311,+0.1729] | 8.8% | `frozen_mlp_eps005` (+0.031) | +0.1320 [+0.1129,+0.1525] | 19.7% | `neural_trigger_retaliator` (-0.022) |

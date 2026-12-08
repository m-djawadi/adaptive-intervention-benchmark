# Round 4 Exp B: Canary-and-Rollback Backfire, Gate Controls & Approval Decision Audit

- **Dev Roots:** 80 | **Fresh Test Roots:** 150 | **H:** 200,000 | **CRN/cell:** 12 | **Elapsed:** 815.38s
- **Canary-and-Rollback Backfire on `q_continuing`:** `gated_probe_exploit` `+0.3424` -> `gated_canary_rollback_2k` `-0.0412` (abort rate `76.0%`, Wilcoxon vs keep `p=0.000000`)
- **Mahalanobis OOD Guard (Held-out 3 families):** Held-out severe harm `28.7%` -> `21.1%`, Held-out gain `+0.0492` -> `+0.0772` (`p=0.000000`)
- **Approval Decision Audit (N=4050):** False-safe short rollbacks `1.3%` | Missed beneficial switches under short canary `88.1%` | False-safe pre-z0 approvals `3.2%` | Top-1 matched `ctrl_offline_gain_reg_ood` vs pre-z0 `ctrl_offline_gain_reg_ood`

## Controlled Gate Variants & Canary Rollback (Worst Family First)

| Variant | Seen Mean [95% CI] | Seen Harm | Seen Worst Family | Held-Out Mean [95% CI] | Held-Out Harm | Held-Out Worst Family | Break-Even p_stat* |
|---|---:|---:|---|---:|---:|---|---:|
| `always_keep` | +0.0000 [+0.0000,+0.0000] | 0.0% | `stationary_eps005` (+0.000) | +0.0000 [+0.0000,+0.0000] | 0.0% | `q_const_eps005` (+0.000) | 100.0% |
| `gated_probe_exploit` | +0.0835 [+0.0659,+0.1018] | 6.0% | `stationary_eps005` (-0.136) | +0.0492 [+0.0303,+0.0676] | 28.7% | `reinforce_pg` (-0.138) | 72.0% |
| `gated_ood_guard` | +0.0741 [+0.0600,+0.0890] | 4.0% | `stationary_eps005` (-0.061) | +0.0772 [+0.0609,+0.0933] | 21.1% | `reinforce_pg` (-0.082) | 84.5% |
| `gated_canary_rollback_2k` | -0.0110 [-0.0161,-0.0060] | 9.1% | `q_continuing` (-0.041) | -0.0139 [-0.0196,-0.0081] | 11.6% | `q_const_eps005` (-0.038) | 0.0% |
| `gated_ood_canary_rollback_2k` | -0.0099 [-0.0148,-0.0052] | 8.1% | `q_continuing` (-0.040) | -0.0137 [-0.0194,-0.0081] | 11.8% | `q_const_eps005` (-0.037) | 0.0% |
| `gated_dev_tuned_canary` | -0.0110 [-0.0161,-0.0060] | 9.1% | `q_continuing` (-0.041) | -0.0139 [-0.0196,-0.0081] | 11.6% | `q_const_eps005` (-0.038) | 0.0% |
| `ctrl_passive_detector` | +0.0583 [+0.0420,+0.0758] | 14.8% | `stationary_eps005` (-0.420) | -0.0880 [-0.1036,-0.0711] | 38.0% | `threshold_retaliator_stoch` (-0.559) | 42.5% |
| `ctrl_probe_uncond_revert` | -0.0032 [-0.0063,-0.0008] | 2.2% | `q_continuing` (-0.011) | -0.0059 [-0.0091,-0.0033] | 3.3% | `q_const_eps005` (-0.014) | 0.0% |
| `ctrl_probe_uncond_deploy` | +0.0964 [+0.0745,+0.1197] | 23.2% | `stationary_eps005` (-0.569) | -0.1596 [-0.1782,-0.1394] | 59.6% | `threshold_retaliator_stoch` (-0.784) | 45.0% |
| `ctrl_gated_no_revcheck` | +0.0835 [+0.0660,+0.1020] | 6.0% | `stationary_eps005` (-0.136) | +0.0492 [+0.0301,+0.0677] | 28.7% | `reinforce_pg` (-0.138) | 72.1% |
| `ctrl_gated_ood_no_revcheck` | +0.0744 [+0.0601,+0.0892] | 4.0% | `stationary_eps005` (-0.061) | +0.0777 [+0.0614,+0.0939] | 21.3% | `reinforce_pg` (-0.082) | 84.5% |
| `ctrl_offline_gain_reg_ood` | +0.1049 [+0.0893,+0.1207] | 6.1% | `stationary_eps005` (-0.100) | +0.0953 [+0.0804,+0.1111] | 22.7% | `reinforce_pg` (-0.089) | 79.8% |

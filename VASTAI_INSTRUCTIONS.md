# Vast.ai Heavy CPU + CUDA GPU Execution Guide (Round 4 Suite)

## 1. Recommended Vast.ai Instance
- **Template:** Official `PyTorch` CUDA template (e.g., `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime` or newer)
- **Hardware:** Any strong multi-core CPU (`16–64+` vCPUs) + 1 NVIDIA GPU (`RTX 4090`, `A100`, `L40S`, or `H100`)
- **Disk:** `20 GB+`

## 2. Upload & Run (3 Commands)
Upload `adaptive_intervention_round4_vastai.zip` to your Vast.ai instance (via Jupyter upload, `scp`, or `rsync`), then run:

```bash
unzip -q adaptive_intervention_round4_vastai.zip
cd adaptive_intervention_benchmark
bash run_round4_vastai.sh
```

> **Tip:** Run inside `tmux` (`tmux new -s r4`) so your SSH session can disconnect safely while it runs.

## 3. What `run_round4_vastai.sh` Runs (`MODE=max`, Default)
1. **`r4_a_mechanism_2x2_and_crn.py`** (`150` fresh untouched test roots `1000-1149`, `40` paired CRN rollouts/cell):
   - Exact **2x2 State-Restoration Factorial** (`(keep s_B, keep theta_B)`, `(probe s_B, keep theta_B)`, `(keep s_B, probe theta_B)`, `(probe s_B, probe theta_B)`),
   - Warm-started equilibrium Fictitious Play vs cold uniform-count diagnostic,
   - Zero-$g_2$ observed-state occupancy divergence audit.
2. **`r4_b_rollback_audit_and_gate_controls.py`** (`80` dev roots `800-879`, `150` fresh test roots `1000-1149`, `12` CRN trajectories/cell):
   - **Canary-and-Rollback Backfire** headline experiment (canonical `2,000`-step canary + dev-tuned canary),
   - **95th-percentile Mahalanobis OOD Guard**,
   - **All 5 Missing Gate Controls** (`passive_detector`, `probe_uncond_revert`, `probe_uncond_deploy`, `gated_no_revcheck`, and matched-offline-data `offline_gain_reg_ood`),
   - **Consequential Rollback Approval Audit** (`short_revert` vs `pre_probe_z0` vs `matched_crn`) + corrected mixture-sampled Clopper--Pearson bounds + prior-free break-even stationary prior $p_{\mathrm{stat}}^*$.
3. **`r4_c_equal_footing_and_safe_exploit.py`** (`80` dev roots, `150` fresh test roots across $H \in \{20\text{k}, 50\text{k}, 100\text{k}, 200\text{k}\}$):
   - **7-point interior tuning grids** across all 13 tunable methods,
   - Repaired **`conservative_ucb_valid`** (longer $B_0$, valid empirical-Bernstein bounds, $\mathrm{gap}_0$-aligned budget) + **`conservative_ucb_oracle_mu0`**,
   - Horizon-matched **`bpr_horizon_matched`**,
   - Principled safe-exploitation competitors: **`safe_exploit_gift`** (Ganzfried & Sandholm 2015), **`fu_conservative_greedy`** (Fu et al. ICML 2022), **`cert_restricted_resp`** (Li & Huang 2026-style), and Theorem 2 **`tau_safe_probe`**,
   - Per-family tables sorted **Worst-Family First** + Matched-Risk Frontier.
4. **`r4_d_bounded_recovery_theory_and_planner.py`**:
   - Randomized-trigger Proposition 2 simulation (`2,000` randomized policies),
   - **Positive Bounded-Recovery Theorem (Theorem 2) + Matching $\Omega(\tau)$ Lower Bound (Theorem 3)**,
   - Exact finite-game Belief-MDP Planner comparison + **Misspecified-$\tau$ Stress Test** + out-of-sample Calvano zoo verification (`5,000` finite systems).
5. **`r4_e_deep_rl_gpu_domain.py`** (**Batched PyTorch CUDA GPU**):
   - Continuous 6D-state contextual pricing market (`s_t in R^6`, `21` prices) with `2-layer 128-128 SiLU MLPs` (`80` dev markets + `200` fresh test markets batched simultaneously on GPU, `25,000` pretraining steps + `20,000` online Deep RL evaluation steps),
   - `7` live neural opponent architectures (`frozen_mlp_eps005`, `online_dqn_replay`, `online_mlp_boltzmann`, `delayed_dqn_target`, and unseen `online_ppo_ac`, `online_double_dqn_const`, `neural_trigger_retaliator`),
   - Exact **2x2 Neural Weight + Adam + Replay Buffer Restoration**, Canary-Rollback Backfire, and Method Comparison.
6. **`r4_f_cross_benchmark_audit.py`** (`150` fresh roots $\times$ `3` independent environments at $H=100{,}000$):
   - **Banchio--Skrzypacz First-Price Sealed-Bid Auctions**, **Common-Pool Resource Congestion Game**, and **Cournot Strategic Substitutes**, plus `benchmark_api.evaluate_matched_crn` verification.

## 4. Download Results Back
When finished, the script creates a single lightweight archive:
```
adaptive_intervention_benchmark/round4_results_bundle.tar.gz
```
Download `round4_results_bundle.tar.gz` to your Mac and share it (or extract into `results/`) so we can regenerate all figures, tables, and the final v4 paper PDF!

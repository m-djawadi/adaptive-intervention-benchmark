# Round 4 Exp D: Positive Bounded-Recovery Theorem, Exact Planner & Misspecification Stress Test

- **Theorem 1 Full-2^B DP:** `8/8` valid, `d_B^+ > 0` in `8/8` | **Finite Systems:** `0/160000` violations
- **Prop 2 Randomized-Trigger Simulation:** `0/2000` violations across randomized policies (min harm/gain slope `2.25`)
- **Calvano Out-of-Sample Carryover Envelope (`dev` -> `fresh test`):** Class 95% envelope `1.6644`, Spearman(dev_tau, held-out 15k loss) = `-0.1068`

## A. Exact Constrained Planner vs Theorem 2 Tau-Screener vs Carryover-Blind Screener

| tau_true | Exact Planner Action | Exact Bayes Gain | Thm 2 Approves | Thm 2 Bayes Gain | Thm 2 Budget Violated | Blind Approves | Blind M_B Return | Blind Budget Violated |
|---:|---|---:|---|---:|---|---|---:|---|
| 2 | `probe_deploy_pos` | +0.0706 | `True` | +0.0878 | `False` | `True` | -0.0102 | `False` |
| 5 | `abstain` | +0.0000 | `True` | +0.0864 | `False` | `True` | -0.0133 | `False` |
| 10 | `abstain` | +0.0000 | `True` | +0.0841 | `False` | `True` | -0.0186 | `False` |
| 25 | `abstain` | +0.0000 | `True` | +0.0770 | `False` | `True` | -0.0342 | `False` |
| 50 | `abstain` | +0.0000 | `False` | +0.0000 | `False` | `True` | -0.0602 | `True` |
| 100 | `abstain` | +0.0000 | `False` | +0.0000 | `False` | `True` | -0.1072 | `True` |

## B. Misspecified-tau Stress Test (`tau_true = 40`, Budget = `0.04`)

| tau_hat / tau_true | Predicted Worst Loss | Approved | Realized M_B Return | Budget Violated |
|---:|---:|---|---:|---|
| 0.00 | 0.0076 | `True` | -0.0499 | `True` |
| 0.10 | 0.0118 | `True` | -0.0499 | `True` |
| 0.25 | 0.0180 | `True` | -0.0499 | `True` |
| 0.50 | 0.0285 | `True` | -0.0499 | `True` |
| 1.00 | 0.0494 | `False` | +0.0000 | `False` |
| 1.50 | 0.0703 | `False` | +0.0000 | `False` |
| 2.00 | 0.0912 | `False` | +0.0000 | `False` |

## C. Calvano Zoo Out-of-Sample Carryover Envelope Verification

| Family | Seen in Dev | Dev tau_fit | Held-Out 15k Loss [95% CI] | Envelope Violation Rate (Nominal <= 5% Seen) |
|---|---|---:|---:|---:|
| `stationary_eps005` | `True` | 1517.5 | +0.0001 [+0.0001, +0.0001] | 0.0% |
| `q_continuing` | `True` | 2119.3 | +0.0234 [+0.0124, +0.0364] | 7.8% |
| `delayed_q_d500` | `True` | 1330.9 | +0.0003 [-0.0002, +0.0011] | 0.2% |
| `fictitious_play` | `True` | 488.3 | +0.0014 [+0.0012, +0.0017] | 0.0% |
| `logit_qre_inertia` | `True` | 728.0 | +0.0004 [+0.0003, +0.0004] | 0.0% |
| `wolf_phc` | `True` | 1325.0 | -0.0025 [-0.0049, -0.0005] | 0.9% |
| `q_const_eps005` | `False` | 2119.3 | +0.0105 [+0.0027, +0.0185] | 6.4% |
| `reinforce_pg` | `False` | 2119.3 | -0.0003 [-0.0005, -0.0000] | 0.0% |
| `threshold_retaliator_stoch` | `False` | 2119.3 | +0.0255 [+0.0244, +0.0266] | 0.9% |

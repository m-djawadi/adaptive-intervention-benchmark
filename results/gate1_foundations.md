# Gate 1 Verification Summary: Foundations Passed (ZERO Violations)

- **H=2, B=1 Counterexample:** `true_regret = 0.0`, repaired lower bound = `-0.25` (aligned = `0.0`)
- **Exact Finite-System Search:** `2,000` systems (`3,738` with $d_B^+ > 0$); Theorem 1 LB violations = `0/64,000`; UB violations = `0/4,000`; Prop 1 matched identity violations = `0/56,000`
- **Matched Prop 1 Error on Calvano:** `9.71e-16`

## Strictly Black-Box Observable TV Lower Confidence Bounds (B = 1,000, Zero g2)

| Rival family | Black-Box TV Point | Valid 95% LCB (TV_LCB95) [95% CI] |
|---|---:|---:|
| `q_continuing` | 0.928 | 0.757 [0.711, 0.795] |
| `wolf_phc` | 0.876 | 0.690 [0.625, 0.748] |
| `fictitious_play` | 0.952 | 0.787 [0.767, 0.805] |
| `delayed_q_d2000` | 0.027 | 0.000 [0.000, 0.000] |

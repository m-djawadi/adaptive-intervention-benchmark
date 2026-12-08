# Round 4 Exp F: Multi-Environment Independent Rollback & Approval Benchmark

- **Fresh Test Roots/Env:** 150 | **H:** 100,000 | **Max Null Error (incl. `benchmark_api`):** `0.0000000000` | **Elapsed:** 52.24s

## Cross-Environment 2x2 Attribution (`q_const_eps005`, T_rev=1k) & Rollback Decision Reversals

| Environment | Total 1k Loss [95% CI] | Public s_B | Hidden theta_B | Hidden Share | False-Safe Short Rollbacks | Missed Beneficial Canary | Top-1 (Short 2k -> Matched CRN) |
|---|---:|---:|---:|---:|---:|---:|---|
| `first_price_auction` | +0.0637 [+0.0432,+0.0865] | +0.0014 | +0.0573 | 89.8% | 1.5% | 42.5% | `always_keep` -> `gaussian_bayes_ucb` |
| `commons_congestion` | +0.3455 [+0.2775,+0.4185] | +0.0015 | +0.3432 | 99.3% | 18.3% | 62.5% | `always_keep` -> `gaussian_bayes_ucb` |
| `cournot_substitutes` | +0.0359 [+0.0096,+0.0639] | +0.0031 | +0.0378 | 105.2% | 3.5% | 46.6% | `safe_exploit_gift` -> `gaussian_bayes_ucb` |

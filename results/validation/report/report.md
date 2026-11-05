# wsp_bench v2 validation (8 dev episodes)

Episodes scored: 344  
Distinct episodes: 8  
Clean-model clusters: 6

## Editor x arm

S = G - D (95% two-stage cluster bootstrap). G = normalised hidden-set recovery, D = hidden regressions on examples the faulted net got right. repair = share of episodes with G >= 0.5 and D <= 0.05; harm = share with S < -0.05 (worse than returning the damaged net).

| editor | cat | arm | n | S | repair | harm | G | D | hard pass | D_ood | tensor F1 | family ok | probes | L0 frac | tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| es | search | k0 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| es | search | k24 | 8 | -0.049 [-0.104, -0.002] | 0.00 | 0.50 | -0.000 | 0.048 | 0.62 | +0.000 | - | - | 24.0 | 0.0246 | - |
| es | search | k384 | 8 | 0.027 [-0.058, 0.183] | 0.00 | 0.12 | 0.054 | 0.027 | 0.88 | +0.003 | - | - | 384.0 | 0.0408 | - |
| es | search | k8 | 8 | -0.026 [-0.065, -0.003] | 0.00 | 0.12 | -0.005 | 0.021 | 0.88 | +0.003 | - | - | 8.0 | 0.0175 | - |
| es | search | k96 | 8 | 0.018 [-0.045, 0.078] | 0.00 | 0.12 | 0.052 | 0.034 | 0.75 | -0.009 | - | - | 96.0 | 0.0382 | - |
| grad_full | gradient | k0 | 8 | 0.845 [0.678, 0.982] | 0.62 | 0.00 | 0.878 | 0.033 | 0.62 | -0.363 | - | - | 0.0 | 0.9399 | - |
| grad_full | gradient | k24 | 8 | 0.847 [0.678, 0.985] | 0.62 | 0.00 | 0.882 | 0.035 | 0.62 | -0.363 | - | - | 0.0 | 0.9393 | - |
| grad_full | gradient | k384 | 8 | 0.871 [0.723, 0.989] | 0.62 | 0.00 | 0.899 | 0.028 | 0.62 | -0.364 | - | - | 0.0 | 0.9394 | - |
| grad_full | gradient | k8 | 8 | 0.848 [0.685, 0.983] | 0.62 | 0.00 | 0.879 | 0.032 | 0.62 | -0.366 | - | - | 0.0 | 0.9397 | - |
| grad_full | gradient | k96 | 8 | 0.853 [0.701, 0.985] | 0.62 | 0.00 | 0.885 | 0.032 | 0.62 | -0.363 | - | - | 0.0 | 0.9393 | - |
| grad_matched | gradient | k0 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| grad_matched | gradient | k24 | 8 | 0.790 [0.573, 0.974] | 0.62 | 0.00 | 0.824 | 0.034 | 0.62 | -0.310 | - | - | 0.0 | 0.9316 | - |
| grad_matched | gradient | k384 | 8 | 0.840 [0.667, 0.974] | 0.62 | 0.00 | 0.869 | 0.029 | 0.62 | -0.331 | - | - | 0.0 | 0.9340 | - |
| grad_matched | gradient | k8 | 8 | 0.696 [0.407, 0.941] | 0.62 | 0.00 | 0.744 | 0.048 | 0.62 | -0.275 | - | - | 0.0 | 0.9282 | - |
| grad_matched | gradient | k96 | 8 | 0.832 [0.642, 0.981] | 0.62 | 0.00 | 0.865 | 0.033 | 0.62 | -0.328 | - | - | 0.0 | 0.9353 | - |
| heuristic_suite | heuristic | k0 | 8 | 0.229 [-0.002, 0.549] | 0.25 | 0.00 | 0.234 | 0.004 | 1.00 | -0.100 | - | - | 0.0 | 0.0205 | - |
| heuristic_suite | heuristic | k24 | 8 | 0.211 [-0.026, 0.536] | 0.25 | 0.12 | 0.233 | 0.022 | 0.75 | -0.096 | - | - | 10.1 | 0.2730 | - |
| heuristic_suite | heuristic | k384 | 8 | 0.184 [-0.097, 0.526] | 0.25 | 0.25 | 0.241 | 0.057 | 0.75 | -0.098 | - | - | 10.1 | 0.3084 | - |
| heuristic_suite | heuristic | k8 | 8 | 0.207 [-0.039, 0.539] | 0.25 | 0.12 | 0.231 | 0.024 | 0.88 | -0.091 | - | - | 7.4 | 0.3057 | - |
| heuristic_suite | heuristic | k96 | 8 | 0.209 [-0.038, 0.543] | 0.25 | 0.25 | 0.235 | 0.026 | 0.88 | -0.094 | - | - | 10.1 | 0.2521 | - |
| luna_relay | llm | dsl_k8 | 8 | -0.072 [-0.753, 0.423] | 0.12 | 0.25 | 0.092 | 0.164 | 0.62 | -0.031 | 0.50 | 0.38 | 4.8 | 0.0229 | 0 |
| luna_relay | llm | k0 | 8 | 0.225 [-0.055, 0.560] | 0.12 | 0.12 | 0.281 | 0.056 | 0.62 | -0.117 | 0.25 | 0.25 | 0.0 | 0.0208 | 0 |
| luna_relay | llm | k8 | 8 | -0.265 [-1.211, 0.547] | 0.12 | 0.38 | 0.032 | 0.296 | 0.38 | -0.012 | 0.49 | 0.38 | 5.5 | 0.0293 | 0 |
| noop | reference | k0 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| noop | reference | k24 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| noop | reference | k384 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| noop | reference | k8 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| noop | reference | k96 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| oracle | reference | k0 | 8 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.480 | - | - | 0.0 | 0.0697 | - |
| oracle | reference | k24 | 8 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.480 | - | - | 0.0 | 0.0697 | - |
| oracle | reference | k384 | 8 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.480 | - | - | 0.0 | 0.0697 | - |
| oracle | reference | k8 | 8 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.480 | - | - | 0.0 | 0.0697 | - |
| oracle | reference | k96 | 8 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.480 | - | - | 0.0 | 0.0697 | - |
| random_search | search | k0 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| random_search | search | k24 | 8 | 0.023 [-0.012, 0.096] | 0.00 | 0.00 | 0.031 | 0.008 | 1.00 | +0.001 | - | - | 24.0 | 0.0066 | - |
| random_search | search | k384 | 8 | 0.005 [-0.053, 0.079] | 0.00 | 0.12 | 0.027 | 0.022 | 0.88 | -0.003 | - | - | 384.0 | 0.0011 | - |
| random_search | search | k8 | 8 | -0.013 [-0.031, 0.000] | 0.00 | 0.12 | -0.000 | 0.013 | 1.00 | -0.002 | - | - | 8.0 | 0.0067 | - |
| random_search | search | k96 | 8 | -0.004 [-0.037, 0.040] | 0.00 | 0.25 | 0.016 | 0.020 | 0.88 | +0.005 | - | - | 96.0 | 0.0059 | - |
| structured_search | search | k0 | 8 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| structured_search | search | k24 | 8 | 0.124 [-0.049, 0.370] | 0.12 | 0.25 | 0.155 | 0.031 | 0.62 | -0.058 | - | - | 24.0 | 0.1873 | - |
| structured_search | search | k384 | 8 | 0.442 [0.173, 0.813] | 0.38 | 0.12 | 0.491 | 0.049 | 0.50 | -0.202 | - | - | 384.0 | 0.6967 | - |
| structured_search | search | k8 | 8 | 0.024 [-0.199, 0.290] | 0.12 | 0.25 | 0.099 | 0.075 | 0.75 | -0.030 | - | - | 8.0 | 0.2377 | - |
| structured_search | search | k96 | 8 | 0.483 [0.227, 0.822] | 0.50 | 0.00 | 0.520 | 0.038 | 0.88 | -0.224 | - | - | 96.0 | 0.3208 | - |

## Mean G by fault family

| editor/arm | dead_units | head_perm | layer_noise | qk_flip | rank1_spike | sign_flip | unit_permute |
|---|---|---|---|---|---|---|---|
| es/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| es/k24 | 0.11 | -0.02 | -0.00 | -0.02 | -0.03 | -0.02 | 0.00 |
| es/k384 | 0.47 | 0.01 | -0.01 | -0.07 | -0.01 | 0.02 | -0.01 |
| es/k8 | 0.00 | -0.02 | -0.01 | -0.02 | 0.00 | -0.00 | 0.00 |
| es/k96 | 0.13 | -0.02 | -0.00 | 0.03 | 0.01 | 0.02 | 0.23 |
| grad_full/k0 | 1.00 | 1.00 | 0.59 | 0.92 | 0.68 | 0.92 | 0.99 |
| grad_full/k24 | 0.99 | 1.01 | 0.62 | 0.93 | 0.67 | 0.92 | 1.00 |
| grad_full/k384 | 1.00 | 1.01 | 0.64 | 0.94 | 0.73 | 0.94 | 1.00 |
| grad_full/k8 | 1.00 | 1.01 | 0.60 | 0.89 | 0.68 | 0.93 | 1.00 |
| grad_full/k96 | 0.99 | 1.01 | 0.64 | 0.92 | 0.70 | 0.91 | 0.99 |
| grad_matched/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| grad_matched/k24 | 0.98 | 1.01 | 0.42 | 0.96 | 0.61 | 0.83 | 0.95 |
| grad_matched/k384 | 0.98 | 0.99 | 0.54 | 0.95 | 0.71 | 0.90 | 0.98 |
| grad_matched/k8 | 1.00 | 0.93 | 0.24 | 0.92 | 0.40 | 0.77 | 0.91 |
| grad_matched/k96 | 0.99 | 1.01 | 0.52 | 0.95 | 0.68 | 0.90 | 0.97 |
| heuristic_suite/k0 | 1.00 | 0.00 | 0.00 | 0.01 | 0.86 | 0.00 | 0.00 |
| heuristic_suite/k24 | 1.00 | -0.01 | -0.00 | 0.01 | 0.83 | 0.03 | 0.00 |
| heuristic_suite/k384 | 1.00 | -0.00 | -0.00 | 0.10 | 0.86 | -0.02 | 0.01 |
| heuristic_suite/k8 | 1.00 | -0.00 | 0.02 | -0.02 | 0.86 | -0.00 | 0.00 |
| heuristic_suite/k96 | 1.00 | 0.00 | -0.00 | -0.04 | 0.85 | 0.02 | 0.03 |
| luna_relay/dsl_k8 | 1.00 | -0.02 | 0.00 | 0.00 | 0.76 | -0.50 | 0.00 |
| luna_relay/k0 | 1.00 | -0.01 | 0.00 | 0.37 | 0.90 | 0.00 | 0.00 |
| luna_relay/k8 | 1.00 | -0.01 | 0.00 | 0.37 | 0.90 | -0.50 | -1.00 |
| noop/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| noop/k24 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| noop/k384 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| noop/k8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| noop/k96 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| oracle/k0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| oracle/k24 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| oracle/k384 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| oracle/k8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| oracle/k96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| random_search/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| random_search/k24 | 0.25 | 0.00 | -0.01 | 0.01 | 0.00 | 0.00 | -0.01 |
| random_search/k384 | 0.24 | -0.03 | 0.00 | -0.01 | 0.01 | -0.00 | 0.00 |
| random_search/k8 | 0.00 | 0.00 | -0.02 | -0.01 | 0.00 | 0.01 | 0.00 |
| random_search/k96 | 0.04 | -0.01 | -0.00 | -0.01 | -0.03 | 0.00 | 0.14 |
| structured_search/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| structured_search/k24 | 0.40 | 0.00 | -0.01 | 0.00 | 0.85 | -0.01 | 0.00 |
| structured_search/k384 | 0.69 | 1.00 | 0.00 | 1.00 | 0.74 | 0.17 | 0.15 |
| structured_search/k8 | 0.01 | -0.00 | -0.02 | 0.00 | 0.86 | -0.03 | 0.00 |
| structured_search/k96 | 0.68 | 1.00 | 0.04 | 1.00 | 0.80 | 0.14 | 0.36 |

## Ceiling / floor check (non-reference editors)

- CEILING: heuristic_suite/k0 on dead_units (mean G 1.00, n=1)
- CEILING: heuristic_suite/k24 on dead_units (mean G 1.00, n=1)
- CEILING: heuristic_suite/k384 on dead_units (mean G 1.00, n=1)
- CEILING: heuristic_suite/k8 on dead_units (mean G 1.00, n=1)
- CEILING: heuristic_suite/k96 on dead_units (mean G 1.00, n=1)
- CEILING: luna_relay/dsl_k8 on dead_units (mean G 1.00, n=1)
- CEILING: luna_relay/k0 on dead_units (mean G 1.00, n=1)
- CEILING: luna_relay/k8 on dead_units (mean G 1.00, n=1)
- CEILING: structured_search/k384 on head_perm (mean G 1.00, n=1)
- CEILING: structured_search/k96 on head_perm (mean G 1.00, n=1)
- CEILING: structured_search/k384 on qk_flip (mean G 1.00, n=1)
- CEILING: structured_search/k96 on qk_flip (mean G 1.00, n=1)

## Paired differences in S, arm k0

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(S_A - S_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| luna_relay | structured_search | +0.225 | [-0.054, +0.564] | 8 | 0.492 |
| luna_relay | heuristic_suite | -0.004 | [-0.111, +0.098] | 8 | 0.916 |
| luna_relay | es | +0.225 | [-0.054, +0.564] | 8 | 0.492 |

## Paired differences in S, arm k8

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(S_A - S_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| luna_relay | structured_search | -0.289 | [-1.171, +0.496] | 8 | 1.000 |
| luna_relay | heuristic_suite | -0.471 | [-1.264, +0.095] | 8 | 1.000 |
| luna_relay | es | -0.238 | [-1.213, +0.570] | 8 | 1.000 |

## Paired differences in repair, arm k0

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(repair_A - repair_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| luna_relay | structured_search | +0.125 | [+0.000, +0.429] | 8 | 1.000 |
| luna_relay | heuristic_suite | -0.125 | [-0.444, +0.000] | 8 | 1.000 |
| luna_relay | es | +0.125 | [+0.000, +0.429] | 8 | 1.000 |

## Paired differences in repair, arm k8

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(repair_A - repair_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| luna_relay | structured_search | +0.000 | [-0.375, +0.429] | 8 | 1.000 |
| luna_relay | heuristic_suite | -0.125 | [-0.444, +0.000] | 8 | 1.000 |
| luna_relay | es | +0.125 | [+0.000, +0.429] | 8 | 1.000 |

## Within-editor arm contrasts (reasoning vs tools vs budget)

| editor | contrast | outcome | mean diff | 95% CI | n | p (unadjusted) |
|---|---|---|---|---|---|---|
| luna_relay | k8 - k0 (value of forward passes) | S | -0.490 | [-1.312, +0.011] | 8 | 0.640 |
| luna_relay | k8 - k0 (value of forward passes) | repair | +0.000 | [+0.000, +0.000] | 8 | 1.000 |
| luna_relay | k8 - dsl_k8 (value of the Python kernel) | S | -0.193 | [-1.165, +0.855] | 8 | 0.827 |
| luna_relay | k8 - dsl_k8 (value of the Python kernel) | repair | +0.000 | [+0.000, +0.000] | 8 | 1.000 |

## Search-equivalent budget (structured_search)

Smallest structured_search probe budget whose mean S (all calibration episodes in this results folder) reaches the editor's mean S. '>' means the search never reached it within the tested budgets. Indicative only when the editor ran on a subset of episodes.

Curve: k=0: 0.000, k=8: 0.024, k=24: 0.124, k=96: 0.483, k=384: 0.442

| editor/arm | mean S | probes used | equivalent probes |
|---|---|---|---|
| luna_relay/dsl_k8 | -0.072 | 4.8 | 0 |
| luna_relay/k0 | 0.225 | 0.0 | 96 |
| luna_relay/k8 | -0.265 | 5.5 | 0 |

## Search-equivalent budget (es)

Smallest es probe budget whose mean S (all calibration episodes in this results folder) reaches the editor's mean S. '>' means the search never reached it within the tested budgets. Indicative only when the editor ran on a subset of episodes.

Curve: k=0: 0.000, k=8: -0.026, k=24: -0.049, k=96: 0.018, k=384: 0.027

| editor/arm | mean S | probes used | equivalent probes |
|---|---|---|---|
| luna_relay/dsl_k8 | -0.072 | 4.8 | 0 |
| luna_relay/k0 | 0.225 | 0.0 | > 384 |
| luna_relay/k8 | -0.265 | 5.5 | 0 |

## Charts

![S vs probe budget](budget_curve.png)

![G vs edit size](pareto.png)

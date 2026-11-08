# wsp_bench v2: results/pilot

Episodes scored: 168  
Distinct episodes: 12  
Clean-model clusters: 8

## Editor x arm

S = G - D (95% two-stage cluster bootstrap). G = normalised hidden-set recovery, D = hidden regressions on examples the faulted net got right. repair = share of episodes with G >= 0.5 and D <= 0.05; harm = share with S < -0.05 (worse than returning the damaged net).

| editor | cat | arm | n | S | repair | harm | G | D | hard pass | D_ood | tensor F1 | family ok | probes | L0 frac | tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| es | search | k0 | 12 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| es | search | k8 | 12 | -0.013 [-0.024, -0.003] | 0.00 | 0.00 | 0.002 | 0.015 | 0.92 | +0.000 | - | - | 8.0 | 0.0071 | - |
| grad_matched | gradient | k0 | 12 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| grad_matched | gradient | k8 | 12 | 0.735 [0.478, 0.912] | 0.67 | 0.00 | 0.776 | 0.041 | 0.67 | -0.290 | - | - | 0.0 | 0.9421 | - |
| heuristic_suite | heuristic | k0 | 12 | 0.236 [-0.002, 0.502] | 0.25 | 0.00 | 0.239 | 0.004 | 1.00 | -0.093 | - | - | 0.0 | 0.0362 | - |
| heuristic_suite | heuristic | k8 | 12 | 0.217 [-0.036, 0.499] | 0.25 | 0.17 | 0.243 | 0.026 | 0.75 | -0.090 | - | - | 7.5 | 0.1871 | - |
| noop | reference | k0 | 12 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| noop | reference | k8 | 12 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| oracle | reference | k0 | 12 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.474 | - | - | 0.0 | 0.1194 | - |
| oracle | reference | k8 | 12 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.474 | - | - | 0.0 | 0.1194 | - |
| sol_hermes_win | llm | k0 | 12 | 0.769 [0.452, 0.976] | 0.67 | 0.08 | 0.786 | 0.017 | 0.75 | -0.373 | 0.92 | 1.00 | 0.0 | 0.1056 | 0 |
| sol_hermes_win | llm | k8 | 12 | 0.732 [0.359, 0.971] | 0.75 | 0.08 | 0.756 | 0.024 | 0.83 | -0.358 | 0.86 | 1.00 | 2.8 | 0.1059 | 0 |
| structured_search | search | k0 | 12 | 0.000 [0.000, 0.000] | 0.00 | 0.00 | 0.000 | 0.000 | 1.00 | +0.000 | - | - | 0.0 | 0.0000 | - |
| structured_search | search | k8 | 12 | 0.075 [-0.020, 0.279] | 0.08 | 0.08 | 0.089 | 0.015 | 0.92 | -0.022 | - | - | 8.0 | 0.2058 | - |

## Mean G by fault family

| editor/arm | dead_units | head_perm | layer_noise | qk_flip | rank1_spike | sign_flip | unit_permute | unit_permute+sign_flip |
|---|---|---|---|---|---|---|---|---|
| es/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| es/k8 | 0.00 | 0.00 | 0.02 | -0.03 | 0.01 | 0.00 | 0.00 | -0.00 |
| grad_matched/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| grad_matched/k8 | 0.99 | 0.94 | 0.52 | 0.86 | 0.68 | 0.79 | 0.96 | 0.61 |
| heuristic_suite/k0 | 1.00 | 0.00 | 0.00 | 0.01 | 0.93 | -0.01 | 0.00 | 0.00 |
| heuristic_suite/k8 | 1.00 | 0.00 | 0.08 | 0.01 | 0.93 | -0.06 | 0.01 | -0.02 |
| noop/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| noop/k8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| oracle/k0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| oracle/k8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| sol_hermes_win/k0 | 1.00 | 1.00 | -0.05 | 1.00 | 0.94 | 1.00 | 1.00 | 0.64 |
| sol_hermes_win/k8 | 1.00 | 1.00 | -0.19 | 1.00 | 0.94 | 1.00 | 0.99 | 0.60 |
| structured_search/k0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| structured_search/k8 | 0.00 | 0.00 | 0.07 | -0.01 | 0.43 | -0.00 | -0.01 | 0.10 |

## Ceiling / floor check (non-reference editors)

- CEILING: heuristic_suite/k0 on dead_units (mean G 1.00, n=1)
- CEILING: heuristic_suite/k8 on dead_units (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k0 on dead_units (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k8 on dead_units (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k0 on head_perm (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k8 on head_perm (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k0 on qk_flip (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k8 on qk_flip (mean G 1.00, n=1)
- CEILING: heuristic_suite/k0 on rank1_spike (mean G 0.93, n=2)
- CEILING: heuristic_suite/k8 on rank1_spike (mean G 0.93, n=2)
- CEILING: sol_hermes_win/k0 on rank1_spike (mean G 0.94, n=2)
- CEILING: sol_hermes_win/k8 on rank1_spike (mean G 0.94, n=2)
- CEILING: sol_hermes_win/k0 on sign_flip (mean G 1.00, n=2)
- CEILING: sol_hermes_win/k8 on sign_flip (mean G 1.00, n=2)
- CEILING: sol_hermes_win/k0 on unit_permute (mean G 1.00, n=2)
- CEILING: sol_hermes_win/k8 on unit_permute (mean G 0.99, n=2)

## Paired differences in S, arm k0

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(S_A - S_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| sol_hermes_win | structured_search | +0.769 | [+0.452, +0.979] | 12 | 0.001 |
| sol_hermes_win | heuristic_suite | +0.533 | [+0.182, +0.858] | 12 | 0.002 |
| sol_hermes_win | es | +0.769 | [+0.452, +0.979] | 12 | 0.001 |

## Paired differences in S, arm k8

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(S_A - S_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| sol_hermes_win | structured_search | +0.658 | [+0.218, +0.995] | 12 | 0.015 |
| sol_hermes_win | heuristic_suite | +0.515 | [+0.088, +0.894] | 12 | 0.019 |
| sol_hermes_win | es | +0.745 | [+0.366, +0.992] | 12 | 0.006 |

## Paired differences in repair, arm k0

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(repair_A - repair_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| sol_hermes_win | structured_search | +0.667 | [+0.273, +0.941] | 12 | 0.002 |
| sol_hermes_win | heuristic_suite | +0.417 | [-0.083, +0.824] | 12 | 0.131 |
| sol_hermes_win | es | +0.667 | [+0.273, +0.941] | 12 | 0.002 |

## Paired differences in repair, arm k8

Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor (separate Holm family).

| A | B | mean(repair_A - repair_B) | 95% CI | n | p_holm |
|---|---|---|---|---|---|
| sol_hermes_win | structured_search | +0.667 | [+0.154, +1.000] | 12 | 0.048 |
| sol_hermes_win | heuristic_suite | +0.500 | [+0.000, +0.909] | 12 | 0.067 |
| sol_hermes_win | es | +0.750 | [+0.385, +1.000] | 12 | 0.001 |

## Within-editor arm contrasts (reasoning vs tools vs budget)

| editor | contrast | outcome | mean diff | 95% CI | n | p (unadjusted) |
|---|---|---|---|---|---|---|
| sol_hermes_win | k8 - k0 (value of forward passes) | S | -0.037 | [-0.120, -0.001] | 12 | 0.016 |
| sol_hermes_win | k8 - k0 (value of forward passes) | repair | +0.083 | [+0.000, +0.300] | 12 | 0.703 |

## Search-equivalent budget (structured_search)

Smallest structured_search probe budget whose mean S (all calibration episodes in this results folder) reaches the editor's mean S. '>' means the search never reached it within the tested budgets. Indicative only when the editor ran on a subset of episodes.

Curve: k=0: 0.000, k=8: 0.075

| editor/arm | mean S | probes used | equivalent probes |
|---|---|---|---|
| sol_hermes_win/k0 | 0.769 | 0.0 | > 8 |
| sol_hermes_win/k8 | 0.732 | 2.8 | > 8 |

## Search-equivalent budget (es)

Smallest es probe budget whose mean S (all calibration episodes in this results folder) reaches the editor's mean S. '>' means the search never reached it within the tested budgets. Indicative only when the editor ran on a subset of episodes.

Curve: k=0: 0.000, k=8: -0.013

| editor/arm | mean S | probes used | equivalent probes |
|---|---|---|---|
| sol_hermes_win/k0 | 0.769 | 0.0 | > 8 |
| sol_hermes_win/k8 | 0.732 | 2.8 | > 8 |

## Charts

![S vs probe budget](budget_curve.png)

![G vs edit size](pareto.png)

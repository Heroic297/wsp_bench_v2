# wsp_bench v2: results/smoke_sol

Episodes scored: 4  
Distinct episodes: 2  
Clean-model clusters: 2

## Editor x arm

S = G - D (95% two-stage cluster bootstrap). G = normalised hidden-set recovery, D = hidden regressions on examples the faulted net got right. repair = share of episodes with G >= 0.5 and D <= 0.05; harm = share with S < -0.05 (worse than returning the damaged net).

| editor | cat | arm | n | S | repair | harm | G | D | hard pass | D_ood | tensor F1 | family ok | probes | L0 frac | tokens out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sol_hermes_win | llm | k0 | 2 | 1.000 [1.000, 1.000] | 1.00 | 0.00 | 1.000 | 0.000 | 1.00 | -0.418 | 1.00 | 1.00 | 0.0 | 0.0124 | 0 |
| sol_hermes_win | llm | k8 | 2 | 1.002 [1.000, 1.005] | 1.00 | 0.00 | 1.002 | 0.000 | 1.00 | -0.417 | 1.00 | 1.00 | 2.5 | 0.0124 | 0 |

## Mean G by fault family

| editor/arm | dead_units | qk_flip |
|---|---|---|
| sol_hermes_win/k0 | 1.00 | 1.00 |
| sol_hermes_win/k8 | 1.00 | 1.00 |

## Ceiling / floor check (non-reference editors)

- CEILING: sol_hermes_win/k0 on dead_units (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k8 on dead_units (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k0 on qk_flip (mean G 1.00, n=1)
- CEILING: sol_hermes_win/k8 on qk_flip (mean G 1.00, n=1)

## Within-editor arm contrasts (reasoning vs tools vs budget)

| editor | contrast | outcome | mean diff | 95% CI | n | p (unadjusted) |
|---|---|---|---|---|---|---|
| sol_hermes_win | k8 - k0 (value of forward passes) | S | +0.002 | [+0.000, +0.005] | 2 | 0.499 |
| sol_hermes_win | k8 - k0 (value of forward passes) | repair | +0.000 | [+0.000, +0.000] | 2 | 1.000 |

## Charts

![S vs probe budget](budget_curve.png)

![G vs edit size](pareto.png)

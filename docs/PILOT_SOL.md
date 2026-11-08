# Sol pilot (dev pool, laptop, 2026-11-08)

Not a result. 12 dev episodes x {k0, k8}; GPT-6.1 Sol (`gpt-6.1-sol`, effort high) through the
tool-less Windows Hermes channel; reference editors on the same episodes. Wall time: Sol 45 min
(24 cells, 2 in parallel; 5,353 editor-seconds), references 12 min, GPU checks 26 min. No usage-cap
pauses, no editor errors. Source: `results/pilot/report/`.

## Headline numbers

| editor | arm | S | repair | harm |
|---|---|---|---|---|
| sol_hermes_win | k0 | 0.769 [0.452, 0.976] | 0.67 | 0.08 |
| sol_hermes_win | k8 | 0.732 [0.359, 0.971] | 0.75 | 0.08 |
| heuristic_suite | k0 / k8 | 0.236 / 0.217 | 0.25 / 0.25 | 0.00 / 0.17 |
| structured_search | k8 | 0.075 | 0.08 | 0.08 |
| grad_matched (gradient training, not ranked) | k8 | 0.735 | 0.67 | 0.00 |

For comparison, GPT-6 Luna on the 8-episode validation slice scored S 0.225 at k0 and -0.265 at k8.

## Per-episode (S)

| episode | Sol k0 | Sol k8 | heuristic k0 | grad_matched k8 |
|---|---|---|---|---|
| digits s0 sign_flip | 1.00 | 1.00 | 0.00 | 0.94 |
| digits s0 unit_permute | 1.00 | 0.98 | 0.00 | 0.92 |
| digits s1 dead_units | 1.00 | 1.00 | 1.00 | 0.98 |
| digits s2 layer_noise | -0.18 | -0.57 | 0.00 | 0.78 |
| modp s0 qk_flip | 1.00 | 1.00 | 0.00 | 0.84 |
| modp s2 head_perm | 1.00 | 1.00 | 0.00 | 0.91 |
| modp s2 rank1_spike | 1.00 | 1.00 | 1.00 | 0.97 |
| modp s2 unit_permute | 1.00 | 1.00 | 0.00 | 1.00 |
| teacher s0 unit_permute+sign_flip | 0.57 | 0.56 | 0.00 | 0.54 |
| teacher s1 layer_noise | 0.00 | 0.00 | 0.00 | 0.12 |
| teacher s1 rank1_spike | 0.83 | 0.81 | 0.83 | 0.25 |
| teacher s2 sign_flip | 1.00 | 1.00 | -0.02 | 0.57 |

## What it means for the design

1. **Ceiling.** Sol reaches S = 1.00 on 8 of 12 episodes at k0, on every single-fault structural
   family (permutations, sign flips, qk flips, head permutations). Single structural faults will
   not separate frontier editors. The informative episodes are layer_noise (not invertible from
   the weights alone) and compounds. Pre-freeze change (editor-agnostic, decided from fault
   properties, not from which episodes Sol solved): weight the test bank toward compound and
   noise faults. Confirm on a second contender before freezing, so the change is not fitted to Sol.
2. **Probes did not help Sol.** k0 - k8 = +0.037 (SD 0.111, n = 12). On digits layer_noise, k8
   made it worse (-0.18 -> -0.57). Probe budget is not Sol's bottleneck on this bank.
3. **Power.** Paired SD of S, Sol minus baseline: 0.42-0.63; Sol between-episode SD x sqrt(2)
   (a proxy for contender-vs-contender): 0.60 (k0), 0.72 (k8). With the 14-test Holm family at
   delta 0.15 that is roughly 145-320 episodes for the baseline comparisons and 290-420 for
   contender separation. The current final config (clean_seeds 6, about 125 episodes) is
   underpowered for separating contenders.
4. **Audit.** 3 of 24 Sol cells carry `possible_forward_pass` (modp unit_permute k0, modp
   head_perm k8, teacher layer_noise k8). Transcripts were not on the results branch; they must be
   reviewed before these cells count.
5. **Cost of the final.** Sol averages 223 editor-seconds per cell. 300 episodes x 2 arms is about
   19 hours of Sol time at parallel 2, before usage-cap pauses. `grad_full` (about 28 min per
   modp_tf cell on this CPU) would dominate the reference runs; it is not ranked, so drop it from
   the final and keep grad_matched.

## LM track (GPU checks v2)

| model | ARC clean (n=200) | effective rank1_spike | effective head_scale | sign_flip | GSM8K think@2048 | GSM8K nothink@512 |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.57 | 16 (0.39) | 0.25 (0.465) | none up to 8 | 1/8, 8 hit limit | 4/8 |
| Qwen3.5-4B | 0.74 | 64 (0.39) | 2 (0.615) | none up to 8 | 1/8, 5 hit limit | 7/8 |

Planted faults are now usable on both models; down_proj column sign flips do not hurt ARC.
Thinking mode does not finish inside 2,048 tokens, so the LM track should score in no-thinking
mode (or budget 4k+ tokens and time it).

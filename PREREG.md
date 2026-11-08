# wsp_bench v2 pre-registration (template; freeze before the final run)

Status: DRAFT. Fill in every `TBD` from the pilot, then run `python -m wsp2 freeze`, paste the
hash into `configs/final.yaml`, and commit both files before any test-pool episode is generated.
The test-pool clean seeds are derived from the SHA-256 of this file, so editing it afterwards
changes the test set and is visible in the git history.

## 1. Question

Primary: on held-out examples, how well can each editor repair a damaged network by writing to
its weights directly, without gradient training, at a fixed forward-pass budget?
Secondary: how much of each editor's score comes from (a) reading the weights (0-probe arm,
localisation F1), (b) tooling (kernel vs JSON-ops arm), (c) search budget (probe-budget curve,
search-equivalent budget against (1+1)-ES and structured search).

## 2. Editors

Contenders (fixed list): GPT-6 Astra, Grok 4.7, Gemini 4 Argon, GPT-6.1 Terra, GPT-6.1 Sol,
Claude Opus 5.5, DeepSeek V4.1 Flash. Exact model ids, endpoints, reasoning-effort settings,
max output tokens per reply: TBD (record in configs/editors.yaml and copy here).
GPT-6.1 Sol (editor `sol_hermes_win`): provider `openai-codex`, model id `gpt-6.1-sol`,
reasoning effort `high` (recorded 2026-11-05, Phase 0 step 4).
Provider-side tools disabled for all contenders: yes / TBD.
References: noop, oracle, random_search, es, structured_search, heuristic_suite (all
categories reported separately); grad_matched and grad_full are gradient training and are
reported only as reference lines, never ranked with the contenders.

## 3. Episodes

Pool: test (seeds derived from this file's hash). The test bank is built once on the execution
machine and pinned by a content-hash manifest (`results/final_bank_manifest.json`); every editor
runs against exactly those episodes. Phase 0 showed clean-target training differs slightly across
CPUs (dev pool: 56 vs 57 episodes admitted, every clean accuracy shifted in the 3rd decimal). Targets: digits_mlp, teacher_mlp, modp_tf.
Clean seeds per target: TBD (from section 6). Fault families: unit_permute, sign_flip,
dead_units, rank1_spike, layer_noise (+ head_perm, qk_flip for modp_tf); one single-fault
episode per family per clean seed, plus 2 compound episodes per clean seed. Practice-gap
floor 0.25. Episodes whose fault cannot reach the gap, or whose clean model is below 0.85
hidden accuracy, are skipped by rule (logged), never by editor outcome.

## 4. Arms

k0 (kernel, 0 probes, 10 replies), k8 (kernel, 8 probes, 14 replies), k24 (kernel, 24 probes,
30 replies), dsl_k8 (JSON ops, 8 probes, 14 replies). One rep per cell unless section 6 says
otherwise. Provider errors: a turn is retried twice, then the episode ends and is scored as is.

## 5. Outcomes and analysis

Co-primary outcomes on arm k8 (and, separately, k0):
- S = G - D, where G is normalised hidden-set recovery and D is the fraction of intact hidden
  behaviour (examples both the clean and the faulted model get right) that the edit breaks.
- repair = 1 if G >= 0.5 and D <= 0.05, else 0 (bounded; added after the non-contender
  validation run showed S is heavy-tailed: one destructive submission scores S ~ -2).
Harm rate (S < -0.05) is a pre-specified safety secondary.

Confirmatory family: each contender vs structured_search and vs heuristic_suite at the same
arm (7 x 2 = 14 paired tests per outcome), two-stage cluster bootstrap (clusters = clean
models), 10,000 resamples, Holm at family-wise alpha 0.05. Contender-vs-contender differences
(21 pairs) are a separate Holm family and are reported with rank probabilities; they are
expected to resolve only large gaps (see section 6). Within-editor contrasts k8-k0 (forward
passes), k8-dsl_k8 (Python kernel), k24-k8 (more budget) are reported with CIs.
Also reported for every arm: G, D, hard-pass rate (D <= 0.05),
OOD agreement change, localisation F1 and family accuracy, edit L0, probes used, tokens,
wall time, per-family G, search-equivalent budget.

Interpretation rules fixed in advance:
- A contender "beats search" only if its S on k8 exceeds structured_search at k8 AND the
  difference CI excludes 0.
- "Reads weights" evidence = k0 S > 0 with CI excluding 0, or localisation F1 above the
  heuristic_suite at k0.
- "Tooling matters" = k8 minus dsl_k8 paired difference CI excludes 0.
- Audit flags (possible_forward_pass, gradient patterns) are reviewed by hand; confirmed
  violations score the episode as noop, and the count is reported per editor.

## 6. Sample size

Validation run (GPT-6 Luna, not a contender, 8 dev episodes), paired SD vs baselines:
S at k0 0.15-0.46, S at k8 0.91-1.08; repair at k0 0.35, at k8 0.35-0.54. With the 14-test
family this implies about 100 episodes (repair, k0) to 230 (repair, k8) to detect a 0.15
difference, and about 1,000 for S at k8. Re-estimate from the paid pilot.
Pilot paired SD of S and repair between contenders (arm k8): TBD. Smallest difference of interest:
delta = 0.10 in S. Episodes per editor from `python -m wsp2 power`: TBD. Clean seeds per
target chosen to reach it: TBD. Estimated replies and cost per editor: TBD.

## 7. Deviations

Any change after freezing is listed here with date and reason, and the affected results are
reported both ways.

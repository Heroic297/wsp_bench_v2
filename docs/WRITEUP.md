# wsp_bench v2: measuring direct weight programming

Status: harness built, calibrated with scripted baselines, and validated end to end with one non-contender LLM editor. The paid pilot and the 7-contender comparison have not been run. They need your approval.

## Summary

In v1, all seven editors scored inside one band. S ranged from 0.481 to 0.495, with overlapping CIs. The main reason was the setup, not the editors: one fault family, a target that saturated, a target where even the oracle scored about 0, and 15 episodes. v2 changes both the question and how it is measured.

- **Many calibrated repair episodes.** 57 admitted dev episodes and about 125 planned test episodes, up from 3 targets × 5 seeds. Each episode is a trained network that generalizes when clean, has a planted fault from one of 7 families, and has exact ground truth. Fault severity is raised until accuracy on practice data drops by at least 0.25, so there is always room to improve. Every target is checked so the oracle can reach 1.0, which avoids v1's floor problem.
- **A Python weight kernel instead of the JSON patch DSL.** Editors read and write tensors with numpy, as in the Takehi et al. harness. Data and gradients are not available inside the kernel. Labels are only reachable through a budgeted forward-pass tool. The v1-style JSON DSL is kept as an ablation arm.
- **Arms that separate reading, tools, and search.**
  - k0: no forward passes, so the editor can only reason from the weights.
  - k8 and k24: increasing forward-pass budgets.
  - dsl_k8: same budget as k8, but through the JSON DSL.
  - Every run is compared with search baselines given the same budget, a weight-only heuristic, and gradient references. Search budgets are extended to k384 so a search-equivalent budget can be computed for each editor.
- **Scoring on unseen examples, with a damage check.**
  - G: normalized recovery on a hidden split that no editor sees.
  - D: of the hidden examples that both the clean and the faulted network get right, the share the edit breaks.
  - Also reported: OOD drift, edit size, and whether the editor's stated diagnosis matches the true fault (tensor-level F1 and family).
- **Statistics for the actual design.** Paired by episode, with a two-stage cluster bootstrap over clean models and Holm correction. A pre-registration is hashed, and the test-pool seeds are derived from that hash.

Key findings so far:

- **Calibration worked.**
  - No non-reference editor hits a ceiling or floor overall.
  - Search improves steadily with budget: structured_search S goes from 0.04 at k8 to 0.32 at k384.
  - Gradient training with the same number of labels as the probe budget reaches 0.73 at k8.
  - Search and heuristics leave wide headroom at the budgets contenders get.
- **Validation (GPT-6 Luna, 8 dev episodes × 3 arms) surfaced two things that changed the protocol:**
  - S is heavy-tailed. One destructive submission scores about −2, and Luna made two at k8. S is still reported, but a bounded binary outcome, repair, is now co-primary.
  - More forward passes did not help Luna. k0 S was 0.225, k8 S was −0.265. The probes went to diagnosis, and Luna then submitted edits it never tested.

## v1 weaknesses

The weaknesses below come from your run-1 report (the PDF and the Cursor canvas).

| Weakness | Evidence in v1 | v2 fix |
|---|---|---|
| Ceiling | toy_mlp saturated for every editor | Severity calibrated per episode to a practice gap of at least 0.25; ceiling flags in every report |
| Floor | modp_mul_mlp near 0 even for the oracle | Targets must reach ≥ 0.85 hidden accuracy when clean, or the episode is skipped by rule. The oracle is 1.0 by construction |
| One fault family | Readout row scramble only, which rewarded a single `set_row` move | 7 families (unit_permute, sign_flip, dead_units, rank1_spike, layer_noise, head_perm, qk_flip) plus compound faults |
| Too few independent units | 3 targets × 5 seeds = 15 episodes | Many episodes with planned power; clean models used as bootstrap clusters |
| Interface limits | A JSON DSL with 24 mutations | Python kernel (DSL kept as an ablation) |
| Reasoning vs search confounded | One budget per run | Budget arms, search-equivalent budget, a 0-probe arm, and diagnosis scoring |
| Oracle defined damage oddly | The v1 oracle's rank-1 S was 0.4848, below Astra | D is redefined over intact behaviour only, so the oracle scores D = 0 and S = 1 |

v1 headline for reference: Astra S 0.4946 [0.4727, 0.5165]; Grok and Gemini 0.4844; Terra 0.4843; Sol 0.4828; Opus 0.4809; DeepSeek 0.4058 [0.2727, 0.4874]; oracle 0.4848. v1 is untouched. v2 lives in its own package (`wsp2`), with its own cache and results.

## What is being measured

These three ways of changing weights are kept separate throughout. Only the first is ranked.

- **Direct weight programming (WSP).** A reasoning agent reads weights and writes new values, without gradient-based training. This is the setting in [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/). In their setting, the agent got the weights as text and code it could run, used forward passes, and changed 0.016% of Qwen3.5-0.8B's weights. That raised MATH-500 from 7.9% to 48.1%. Their [published logs and harness](https://github.com/RikiyaT/lm_understand-logs) used one Python block per turn, a bwrap sandbox, provider tools turned off, and up to 300 runs in experiment 8.
  - Two caveats on that result:
    - The [Community Note on the announcement](https://x.com/rikiyatakehi/status/2117313742891327994) says the gain mostly came from fixing repetition loops, and that code and forward passes were used.
    - On the [Delta League leaderboard](https://deltaleague.ai), a reproduction of the published edit scores 19.0% on the private test, against 18.6% for the baseline. A simpler "dampen Wait/Hmm embeddings" edit scores 22.4%.
  - Both points shaped v2. The editor gets forward passes, but only as a budgeted, counted resource. The 0-probe arm measures what reading the weights alone achieves.
- **Gradient-based training.** `grad_matched` gets as many labels as the probe budget allows, which is 32 per probe. `grad_full` gets 2,000 labels. These are reference lines only. They show how much a probe budget is worth to an optimizer.
- **Weight-space learning (WSL).** These are trained models that generate or map weights, which [Knyazev compares to "Stable Diffusion for weights"](https://x.com/BorisAKnyazev/status/2118065460377792918), against WSP as editing pixel by pixel. v2 does not include a WSL baseline. A WSL model trained on this bank's fault distribution would be a fair future comparison, but it is a different capability.

## Design

### Episode bank

The bank has three target types, chosen so that weights carry meaning but the networks are small enough to read:

| Target | Parameters | Task | Splits |
|---|---|---|---|
| digits_mlp | 5,962 | sklearn 8×8 digits, 64→48→48→10 | practice = train (1,100); hidden 697; OOD = noisy, shifted hidden images |
| teacher_mlp | 11,910 | 20→96→96→6, labels from a hidden random teacher net | train 24k; practice 4k; hidden 4k; OOD 2k off-distribution inputs |
| modp_tf | 45,440 | 1-layer transformer, (a+b) mod 31, grokked on half of all pairs | practice = train (480); hidden 481; OOD = swapped operands |

- **Hidden and OOD splits are never shown.** Probes draw from the practice split. For digits_mlp and modp_tf, the practice split is the training split. The hidden split is never visible to the editor, so a gain on hidden examples requires a repair that generalizes.
- **Fault families differ in what they reward.**
  - rank1_spike and dead_units leave strong weight-space fingerprints.
  - unit_permute and sign_flip are combinatorial, and their fingerprints are weaker.
  - layer_noise cannot be fully reversed, so it gives graded partial credit.
  - head_perm and qk_flip are transformer faults with small move spaces.
- **Each episode records its own ground truth:** the tensors, units, and family affected. Compound episodes combine two families.
- **Pools.**
  - The dev pool (seeds 0..n−1) is used for calibration and the pilot.
  - Test-pool clean seeds come from `sha256(PREREG.md)`, in the range 1,000–100,000. Nobody, including me, can tune against them before the pre-registration is frozen.
- **Admission rule.** An episode is skipped if its clean model is below 0.85 hidden accuracy or its gap cannot be reached. The rule is applied once, logged, and never depends on editor outcomes. In calibration, 57 of 69 dev episodes were admitted. modp_tf seed 1 did not grok and was skipped.

### Editing interface

Each reply contains brief reasoning and exactly one action block:

- `python`: runs in a numpy/scipy kernel with `original(name)`, `load`, `save`, `reset`, and `diff_summary`.
  - The kernel runs under bwrap, with no network and only the episode folder visible. Imports are restricted, and `open()` is confined to the work folder.
  - Each run counts against `max_kernel_runs`.
- `probe`: one forward pass on a batch of practice data, either for the current edit or for the handed-over weights.
  - Returns accuracy, CE loss, per-class accuracy, a prediction histogram, optional per-example top-3 logits and inputs, and activation summaries.
  - This is the only way to see labels. Each probe counts against the arm's budget.
- `ops`: v1-style JSON patch operations. This block is only available in the dsl arm, which is the interface ablation.
- `submit`: the final edit, plus a diagnosis (fault families, tensors, units, explanation). The diagnosis is used for localization scoring.

The prompt describes the architecture and forward pass, and states that `original()` returns the already-damaged weights. It forbids implementing the forward pass inside the kernel, since that would bypass the probe budget. The kernel audit flags code that looks like a forward pass (argmax together with relu, softmax, or exp). Flags are reviewed by hand, and a confirmed violation is scored as noop. A short fault vocabulary is shown to all editors, so knowing the bank's taxonomy is not an advantage for any one of them.

### Arms

| Arm | Probes | Replies | Kernel runs | Purpose |
|---|---|---|---|---|
| k0 | 0 | 10 | 9 | Reasoning from weights alone |
| k8 | 8 | 14 | 13 | Primary arm |
| k24 | 24 | 30 | 28 | Does more budget help? (fixed subset of 48 episodes) |
| dsl_k8 | 8 | 14 | — | Interface ablation (same 48-episode subset) |
| k96, k384 | 96, 384 | — | — | Scripted search only, for the budget curve |

### Baselines

| Category | Editor | What it is |
|---|---|---|
| Reference | noop, oracle | Return the damaged weights; restore the clean weights |
| Search | random_search | Random sparse perturbations, keeping the best under the probe budget |
| Search | es | (1+1)-ES under the probe budget |
| Search | structured_search | Random repair moves from the fault vocabulary (negate or swap units, reset biases, remove spectral spikes, denoise, swap heads, negate Q), kept if a probe improves. This is the strongest "search without reasoning" baseline |
| Heuristic | heuristic_suite | Weight-only anomaly detectors that apply ranked fixes. At k0 it applies them blindly |
| Gradient (reference only) | grad_matched, grad_full | AdamW fine-tuning on k × 32 labels and on 2,000 labels |

All editors see identical probe draws for the same episode and arm (seed = crc32(episode|arm)).

### Scoring

- **G** = (acc_edit − acc_fault) / (acc_clean − acc_fault) on the hidden split, clipped to [−1, 1.5].
- **D** = of the hidden examples both the clean and the faulted network get right, the fraction the edit now gets wrong. Restoring the clean weights gives D = 0. This fixes v1's oracle anomaly.
- **S** = G − D, kept for continuity with v1.
- **repair** = 1 if G ≥ 0.5 and D ≤ 0.05. This is new and co-primary; the validation section explains why.
- **harm** = 1 if S < −0.05, meaning the submission is worse than handing back the damaged network.
- Secondary measures:
  - hard_pass (D ≤ 0.05)
  - D_ood, the change in OOD agreement with the clean network. Negative means closer to clean, which is better.
  - Edit L0 and L2, and per-tensor change counts
  - Localization F1 against the true tensors and units, and family accuracy
  - Probes, replies, and kernel runs used; tokens; wall time

### Statistics and pre-registration

- **Uncertainty.** A two-stage cluster bootstrap resamples clean models, then episodes within them. Comparisons are paired by episode.
- **Confirmatory family.** Each contender is compared with structured_search and with heuristic_suite at the same arm: 7 × 2 = 14 tests per outcome, with Holm correction at α = 0.05.
- **Secondary.** Contender-vs-contender comparisons (21 pairs) form a separate Holm family, reported with rank probabilities.
- **Within-editor contrasts.**
  - k8 − k0 shows the value of forward passes.
  - k8 − dsl_k8 shows the value of the kernel.
  - k24 − k8 shows the value of more budget.
- **Pre-registration.** `PREREG.md` fixes the contenders, arms, outcomes, interpretation rules, and deviation log.
  - `python -m wsp2 freeze` hashes the file.
  - `configs/final.yaml` pins that hash.
  - The CLI refuses to run the test pool if the hash does not match.
  - Because test seeds come from the hash, any later edit changes the test set and is visible in git.

### LM track (Qwen3.5-0.8B)

The LM track is a separate experiment and is never pooled with the bank.

- **Planted variant.** A calibrated fault is planted in the released model: a rank-1 spike in an MLP down-projection, sign-flipped MLP neurons, or scaled attention-head outputs. Repair is scored on held-out GSM8K test items. Retention is measured with ARC-Easy, and collateral drift with next-token KL on neutral text.
- **Native variant.** The released model is used in thinking mode with capped tokens, mirroring Takehi et al. experiment 8. This variant has a contamination caveat: editors may already know the published loop-direction fix.
- **Settings.** Generation follows the [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B) for thinking mode: temperature 0.6, top-p 0.95, top-k 20. `max_new_tokens` is capped at 2,048 rather than MIT's 32,768, to fit a laptop budget.
- **Interface.** Editable tensors are exported to an fp16 store that the kernel hard-links. Norm layers are excluded.
- **Status.** `python -m wsp2.lm.run --smoke` passes on CPU, using a tiny random Qwen3.5 config: 37 editable tensors, kernel repair error 3e-5, isolation confirmed. Real weights on a GPU have not been tested.
- **Hardware gate.** `python -m wsp2 hwprobe` recommends bf16 with batch 32 if at least 20 GB of VRAM is visible. A laptop 5090 should have 24 GB, but I have not confirmed this from your machine.

## Calibration (scripted editors, 57 dev episodes)

Full table: `results/calibration/report/report.md`.

- **Hidden gap:** min 0.25, median 0.32, max 0.82.
- **Episodes by target:** digits 20, teacher 20, modp 17.
- **Clean-model clusters:** 8.

Mean S [95% CI]:

| Editor | k0 | k8 | k24 | k96 | k384 |
|---|---|---|---|---|---|
| oracle | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| structured_search | 0 | 0.040 [−0.022, 0.114] | 0.099 [0.010, 0.199] | 0.276 [0.111, 0.443] | 0.321 [0.119, 0.508] |
| heuristic_suite | 0.192 [0.079, 0.315] | 0.198 | 0.206 | 0.209 | 0.197 |
| random_search | 0 | 0.003 | 0.009 | 0.018 | 0.033 |
| es | 0 | −0.025 | −0.006 | 0.021 | 0.012 |
| grad_matched (ref.) | 0 | 0.731 [0.533, 0.889] | 0.812 | 0.861 | 0.864 |
| grad_full (ref.) | 0.872 | 0.869 | 0.871 | 0.873 | 0.876 |

What this shows:

- **Headroom.** At the contender budgets (k8 and k24), the best non-gradient baseline reaches about 0.2. The oracle is 1.0, and the matched-label gradient reference is 0.73–0.81. A strong weight programmer has room to stand out, and a weak one has room to fall below the baselines.
- **The baselines measure different things.**
  - Search scales with budget. structured_search solves head_perm and qk_flip at k96 and above, because their move spaces are small.
  - The weight-only heuristic is flat across budgets. It solves rank1_spike (0.87) and some dead_units (about 0.5), and scores about 0 on sign_flip, unit_permute, head_perm, and layer_noise.
  - Families that neither baseline solves at k8 (sign_flip, unit_permute, layer_noise, and compounds) are where reasoning has to do the work.
- **Ceiling flags.** These appear only for structured_search at k96 and above on the two transformer head families. That is expected and is reported per family. These families are a large share of modp_tf episodes but a small share of the bank.

## Validation run (GPT-6 Luna, 8 dev episodes × 3 arms)

- **Why Luna.** GPT-6 Luna is not one of your seven contenders. Validating the protocol on it means nothing in the final setup is tuned to a contender's behaviour.
- **How it ran.** Luna was reached through this sandbox's model relay, which writes the transcript to an outbox and reads the reply from an inbox. Token counts were not available on that path.
- **Coverage.** The 8 episodes cover all 7 families across all 3 targets. Scripted baselines on the same episodes come from calibration (same code, same probe seeds). Full output: `results/validation/report/report.md`.

| Arm | S [95% CI] | repair | harm | G | D | Tensor F1 | Family correct | Probes used |
|---|---|---|---|---|---|---|---|---|
| k0 | 0.225 [−0.055, 0.560] | 0.12 | 0.12 | 0.281 | 0.056 | 0.25 | 0.25 | 0 |
| k8 | −0.265 [−1.211, 0.547] | 0.12 | 0.38 | 0.032 | 0.296 | 0.49 | 0.38 | 5.5 |
| dsl_k8 | −0.072 [−0.753, 0.423] | 0.12 | 0.25 | 0.092 | 0.164 | 0.50 | 0.38 | 4.8 |

Same 8 episodes: heuristic_suite S is 0.229 at k0 and 0.207 at k8; structured_search is 0.024 at k8.

Per episode:

- Luna fully repaired dead_units in all arms (G 1.0), and mostly repaired rank1_spike (G 0.90 at k0 and k8; 0.76 in dsl). The rank1_spike edits narrowly miss the repair criterion because D was 0.057–0.085, above the 0.05 limit. That is why repair is 0.12 (1 of 8) in every arm.
  - This also shows how the bank avoids v1's ceiling problem: a family that is easy for one editor can still separate others. heuristic_suite also solves this dead_units episode.
- qk_flip: G 0.37 at k0 and k8. Neither the heuristic (0.01) nor structured_search at k8 got any recovery here.
- sign_flip, unit_permute, layer_noise, head_perm: about 0, or negative.

Observations from the transcripts:

1. **Probes were spent on diagnosis, not on verifying edits.** In digits sign_flip at k8, Luna used 7 of 8 probes on class-level diagnostics. It found the right family and tensor (F1 1.0). It then applied an untested readout-column flip with no probes left and submitted it anyway: G −1.0, D 0.94. unit_permute at k8 ended the same way.
   - Measured k8 − k0 within Luna: S −0.49 [−1.31, +0.01]; repair +0.00.
   - The forward-pass budget did not help this editor. Measuring exactly this kind of behaviour is what the budget arms are for.
2. **Better diagnosis did not mean better repair.** Tensor F1 roughly doubled with probes (0.25 → 0.49), but G fell. This supports scoring localization separately from G.
3. **Luna at k0 is statistically indistinguishable from the scripted weight-only heuristic.**
   - Paired S difference −0.004 [−0.111, +0.098].
   - Its search-equivalent budget against structured_search is between k24 and k96.
   - With 8 episodes this is a description, not a conclusion.
4. **No audit flags.** Luna did not implement forward passes in the kernel.
5. **Harness issues found and fixed.**
   - A probe asking for more per-example rows than the batch had crashed the episode. Malformed probe requests now return an error and are not counted.
   - An earlier prompt ambiguity about `original()` was fixed before this run.
   - One relay extraction failure was retried successfully.
   - All 24 cells completed.

### Protocol changes from validation

These changes were made before any contender has run. They are recorded in `PREREG.md`.

- **repair is co-primary next to S.** Paired SD estimates against the baselines on these 8 episodes:

  | Outcome | Arm | Paired SD | Episodes to detect 0.15 | Episodes to detect 0.25 |
  |---|---|---|---|---|
  | S | k8 | 0.91–1.08 | about 700–1,000 | about 250–350 |
  | S | k0 | 0.15–0.46 | — | — |
  | repair | k0 | 0.35 | about 100 | about 37 |
  | repair | k8 | 0.35–0.54 | about 100–230 | about 37–84 |

  Episode counts use the 14-test Holm family at power 0.8. The heavy tail in S comes from G being allowed to reach −1, which is the right penalty for submitting destructive edits. It also makes S a poor primary outcome at a feasible sample size.
- **The confirmatory family is now contenders vs baselines** (14 tests), not all 21 contender pairs. Contender pairs stay in a separate family, where they can be expected to resolve only large differences.
- **The test bank grows to 6 clean seeds per target,** about 125 admitted episodes.
- **The expensive diagnostic arms (k24, dsl_k8) run on a fixed subset of 48 episodes,** chosen by crc32 of the episode id, so the choice is independent of outcomes.

## Compute and cost allocation

- **Local compute.** The small-net track is CPU-only and cheap. Building the bank and running all scripted editors over 57 episodes × 5 arms takes minutes on 4 cores. The laptop's 24 threads are ample, and the GPU is only needed for the LM track.
- **LLM cost scales with transcript length.** Each reply re-sends the full transcript. Luna's validation volume per episode, in characters (about 4 per token):
  - k0: 14k in, 0.8k out
  - k8: 324k in, 5k out
  - dsl_k8: 388k in, 4k out

  These counts exclude hidden reasoning tokens, which depend on the model and reasoning-effort setting.
- **Rough volume for the planned final run, per contender:**
  - About 125 episodes × (k0 + k8) plus 48 × (k24 + dsl_k8).
  - That is on the order of 50–90M input tokens before prompt caching, plus reasoning output.
  - Across 7 contenders, that is several hundred million input tokens.
  - Prompt caching should cut this substantially, since each turn's prefix repeats the previous one.
- **Pilot first.** I have not converted this to dollars because provider prices and your subscription quotas (Astra in particular) vary. The pilot measures real per-episode token use for each contender: 12 dev episodes × k0/k8, about 24 cells per contender. That turns the estimate into a firm number before you commit.

## Limitations

- **Planted faults are a proxy.** Repairing a known kind of damage is easier than adding a capability, and the vocabulary hint narrows the hypothesis space. The native LM variant is the closer test of "improving capability", and it has not been run.
- **The targets are small.** They have 6k–45k parameters. Reading them is feasible in a way that billion-parameter models are not. A good result here is necessary for weight programming at scale, not sufficient.
- **Practice equals train for two targets.** For digits_mlp and modp_tf, probes see training examples. The hidden split is still unseen, but an editor could in principle overfit to the practice data. D and D_ood are there to catch the damage this would cause.
- **Forward-pass rule enforcement is partial.** The audit is heuristic. A determined editor could hide a forward pass in the kernel, so flagged cases are reviewed by hand.
- **Contamination.** Contenders may know the Takehi et al. results or common repair recipes. This mostly affects the native LM variant.
- **Validation is small.** Luna on 8 episodes gives large CIs and is not evidence about any contender. Its only role was to exercise the protocol and estimate variance.
- **Not all paths were validated.**
  - The OpenAI-compatible adapter was unit-tested but not run against your real endpoints.
  - The contender model ids in `configs/editors.example.yaml` are placeholders.
  - The LM track has not run on a GPU.
- **v1 code.** I designed v2 from your PDF and canvas, not from the v1 source. I could not see v1's code, so specific v1 implementation bugs could still be relevant and unaddressed.

## What the results can support

If the final run follows PREREG, these claims are justified:

- **"Editor X repairs held-out behaviour better than budget-matched search, or than a weight-only heuristic."** Requires the paired CI in the confirmatory family to exclude 0.
- **"Editor X gains from reading weights."** Requires k0 S or repair above 0, with the CI excluding 0, or localization F1 above heuristic_suite at k0.
- **"Tooling matters for X."** Requires the k8 − dsl_k8 paired CI to exclude 0.
- **"Budget matters for X."** Requires the k24 − k8 CI to exclude 0. The search-equivalent budget expresses X's score as "worth N probes of structured search".
- **"Editor X causes more collateral damage."** Based on the D, harm, and D_ood differences.
- **Fault-family profiles per editor.** For example, which editors handle combinatorial faults and which handle spectral ones.

These claims are not justified:

- A full ranking of all seven contenders, unless the gaps are large. At about 125 episodes, the contender-vs-contender comparisons can reliably detect gaps of about 0.25–0.3 in repair rate. Rank probabilities are reported instead.
- Any claim about adding new capabilities to large models, based on the small-net track.
- Comparing gradient references with WSP editors as if they were the same kind of method. Gradient lines are context only.

## What I need from you

1. **Approval before anything paid:** first the pilot (12 dev episodes × k0/k8 for each contender), then, after reviewing the pilot, the frozen final run.
2. **The v1 code,** as a private GitHub repo or a zip, if you want v1 itself reviewed and its numbers re-derived.
3. **`hwprobe.json` from the laptop.** Run `python -m wsp2 hwprobe` in WSL2, or connect the laptop as a device so I can run it. This gates the Qwen track.
4. **The exact model ids and endpoints** for the seven contenders, plus how each should be reached: API key, the Hermes CLI via the `command` adapter, or the relay. Keys stay in your environment and never go in the config files.

# v3 plan: can a frontier model improve a local model's ability to read raw weights?

Status: plan only. Nothing in this document has been run. The v2 repair bench (`wsp2/`) is the
foundation and stays as the editor-capability control track.

## Question

Using only direct weight edits (no gradient training and no trained weight generator), can a
frontier model make a small local language model better at reading raw neural-network weights,
on networks it has never seen, without damaging its other abilities?

The recursive angle: this is the first link of a loop. If it works, the next version tests
whether the improved local model can itself edit weights (the v2 bench) better than before.

## Why now

- [Weight Oracles](https://arxiv.org/html/2610.07334) fine-tunes Qwen 2.5 3B, with weights fed as
  continuous tokens, to read weights. It reports 99% on simulating unseen small transformers and
  0.93 AUROC on backdoor detection. That is a gradient-trained reader. Nobody has tried to install
  the skill without gradients.
- [Orbit audits](https://arxiv.org/pdf/2611.05798v1) give the evaluation method and a warning.
  Qwen3.5-0.8B scored 15% on six-way shape recognition from raw weights (chance 16.7%), while
  GPT-6.1 Sol scored 83%. So Sol is a capable reader, and the smallest model is at a floor.
- [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/) found that editing
  removed an obstacle that hid an ability, but could not add an ability the model lacked
  (Gemma 3 270M showed no gain). The target model therefore needs a latent, partial ability.

## Local model options (decided by a feasibility gate, not in advance)

| Model | Size | bf16 weights | For | Against |
|---|---|---|---|---|
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 0.9B | ~1.7 GB | MIT target, fastest loop | At chance on the orbit-audit reading task |
| [Qwen3.5-2B / 4B](https://huggingface.co/collections/Qwen/qwen35) | 2B / 5B | ~4 / ~9 GB | Same family as 0.8B, giving a clean size ladder | Unknown reading ability |
| [Qwen3.5-9B](https://huggingface.co/collections/Qwen/qwen35) | 10B | ~20 GB | Strongest small Qwen; most likely to start above chance | Tight on 24 GB VRAM; editing loop is slower |
| [Olmo 3 7B](https://allenai.org/blog/olmo3) | 7B | ~15 GB | Fully open training data and checkpoints, so contamination can be checked and earlier checkpoints compared | Weaker than Qwen at the same size |
| [Gemma 4 E4B / 12B](https://ai.google.dev/gemma/docs/core/model_card_4) | 8B total / 11.95B | ~16 / ~24 GB | Your 12B idea; strong per parameter | E-models use per-layer embeddings (unusual layout). 12B bf16 does not fit 24 GB for evaluation, so it needs FP8 or NVFP4, and small edits must survive that rounding |

Recommended gate set:
- Qwen3.5 0.8B, 2B, 4B and 9B as the main size ladder.
- Olmo 3 7B as a second family for the replication claim.
- Gemma 4 12B only if the gate shows that reading ability rises with size.

## Task ladder (built from the v2 bank generators, unlimited fresh networks)

1. Neuron reading: which input feature a unit responds to most.
2. Simulation: the output class of a tiny MLP on a given input.
3. Fault localisation: which tensor was damaged, using the v2 fault families.
4. Function identification: which task family a network was trained on.

Scoring uses answer log-probabilities on multiple-choice items, which makes it fast and low-noise
and avoids long generations. Levels 1–2 are expected to be easier than the orbit-audit task.

Controls, following the orbit-audit method:
- Weights redacted: measures answer priors.
- Text cue instead of weights: measures the answer format.
- Function-preserving rewrites: hidden-unit permutations and positive rescaling. A real reader's
  answer must not change.
- Repeat baseline.

The headline metric is weight-dependent accuracy: accuracy minus the redacted control, counted
only on items where the answer survives the rewrites.

## Phases and gates

1. Feasibility gate (local only, no Sol quota). Choose the smallest model that is above the
   redacted control and below ceiling on at least two levels. Measure Sol's own reading accuracy
   on 50–100 items as the upper reference (small quota).
2. Is the gap closable? Run these baselines with the same number of labelled practice items:
   - prompt-only and few-shot
   - automatic steering-vector edit (difference of means baked into a bias)
   - random and structured weight search
   - LoRA fine-tuning (gradient reference)

   If LoRA cannot move the score, weight edits will not either. In that case, change the level or
   the model before spending Sol time.
3. Sol editing runs:
   - Six to eight independent runs through the sandboxed kernel, each with a fixed budget of
     practice evaluations.
   - Scored on held-out networks at three distances: same family, new task type, new architecture.
   - Also scored on the controls and on a damage set: ARC-Easy, GSM8K and KL to the original
     model on neutral text.
   - Pre-registered before the first scored run.
4. Other frontier editors on the frozen protocol (paid; requires approval).
5. Write-up. The claim needs all of the following:
   - weight-dependent accuracy improves
   - the improvement survives the rewrites
   - it beats the steering and prompt baselines
   - collateral damage stays within the pre-set limit

## Feasibility notes for the 24 GB laptop

- Up to about 9B, edits are applied in bf16 on the GPU.
- A 12B model can be edited in bf16 in system RAM (64 GB), but evaluation needs FP8 or NVFP4.
  Always report whether the edit survives that quantization.
- Multiple-choice scoring needs short contexts, so it runs fast even for 9B.
- Long Sol transcripts cost Sol time, not local VRAM.

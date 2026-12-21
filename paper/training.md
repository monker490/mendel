# Paper 1 training methodology

This note is the training recipe. The study constraints live in [`protocol.md`](protocol.md). The runnable walkthrough is [`notebooks/02_paper1_train.ipynb`](../notebooks/02_paper1_train.ipynb).

## Task

The policy sees one Met image and the prompt `Describe what you see.` It writes free English. Catalog titles, artists, and museum captions are never used as targets, and there is no required thinking format.

Debug model: `Qwen/Qwen2.5-VL-3B-Instruct`.  
Paper model: `Qwen/Qwen3-VL-8B-Instruct` with LoRA rank 64.

## One training step

1. Sample a group of 8 descriptions from the current policy.
2. Score each description.
3. Turn the scores into group advantages.
4. Update LoRA weights with a clipped GRPO loss.

There is no caption cross-entropy loss. The update raises the probability of descriptions with positive advantage and lowers the probability of descriptions with negative advantage. Clipping keeps one step from moving too far.

## Reward

English is scored first, on clarity, fluency, and coherence.

- If English is below `0.55`, or the caption length is outside `[0.5, 2.0]` times the group median, cycle and precision are zero.
- CycleCap reconstructs an image from the description with Stable Diffusion 3, then scores DreamSim similarity to the original.
- Precision splits the description into claims and keeps a claim only if a person could point to it and it is visible.

Default weights: English `0.30`, cycle `0.40`, precision `0.30`.

Each reward is normalized inside the group on its own. The advantage is the weighted sum of those three normalized scores. That keeps one reward from hiding the others.

The judge is frozen `Qwen/Qwen2.5-VL-7B-Instruct`. The reconstruction model is frozen `stabilityai/stable-diffusion-3-medium-diffusers`.

## Stopping

Validation uses greedy captions, not sampled groups. The job stops when any of these happens:

1. Validation reward fails to improve by `min_delta` for `patience` evaluations.
2. Validation English pass rate falls below `0.5`.
3. `max_steps` is reached.

Training reward is logged. It is not the stopping rule, and it is not a paper result. Keep the best validation checkpoint.

Pilot defaults: evaluate every 4 steps, patience 3, `min_delta` 0.005, validation cap 4 images.

## What to watch

Each step writes `outputs/paper1/train/metrics.jsonl` and prints reward, loss, seconds, and a caption preview. After the loop stops, the run keeps `best/`, `last/`, `final/`, and `summary.json`.

A run counts only after held-out tests: English pass rate, DreamSim, pointable precision, SigLIP specificity, caption length, and human pairwise preference.

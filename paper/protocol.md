# Mendel protocol

Paper 1 only. The cutline is the saved image-vocabulary checkpoint. Music, lyrics, and the later listening system start after that checkpoint.

## Claim

A vision-language model can learn more specific, coherent English descriptions of museum objects from raw images alone. The training signal combines CycleCap reconstruction with BalCapRL linguistic quality and pointable precision. Catalog titles, artists, and captions are never used as targets.

## Why this is a paper and not a demo

CycleCap shows that caption-to-image reconstruction can train a captioner without labels. BalCapRL shows that caption RL fails when fluency, correctness, and coverage are collapsed into one score. Neither paper studies museum objects, and BalCapRL still needs reference captions for coverage. Mendel replaces that reference-caption coverage term with CycleCap reconstruction, then tests whether the hybrid produces descriptions that identify the object rather than only its culture type.

## Constraints

- Input is the image and the prompt `Describe what you see.`
- No catalog metadata in the prompt, reward, or training record.
- No required thinking format.
- Metadata may be used only after generation, for analysis.

## Data

Source: Hugging Face `metmuseum/openaccess`, public-domain rows with a primary image.

Split unit: `primaryImage` URL, because many Met records share one photograph. Hash the URL with the experiment seed and assign train/val/test at 90/5/5.

Training records store `object_id`, `image_path`, and `prompt` only.

A local pilot may download a small subset of those images. The full Paper 1 run uses the complete unique-image splits.

## Method

Training details: [`training.md`](training.md).

For each image, sample 8 descriptions.

1. English score: clarity, fluency, and coherence. If the score is below the gate, cycle and precision rewards are zero.
2. Cycle reward: reconstruct an image from the description with a frozen text-to-image model, then score DreamSim similarity to the original.
3. Precision reward: split the description into claims. Count a claim only if a person could point to it and it is visible in the image.
4. Length mask: if description length is outside `[0.5, 2.0]` times the group median length, zero the English reward.
5. Advantage: normalize English, cycle, and precision separately inside the group, then take the weighted sum.

Default weights: English 0.30, cycle 0.40, precision 0.30.

## Policy

Primary: `Qwen/Qwen3-VL-8B-Instruct` with LoRA rank 64.
Debug: `Qwen/Qwen2.5-VL-3B-Instruct`.

## Required ablations

1. Zero-shot instruct baseline
2. CycleCap only
3. English + precision, no reconstruction
4. English + reconstruction, no precision
5. Full hybrid
6. Hybrid with vanilla GRPO instead of decoupled normalization

## Training objective and stopping

This is not supervised caption training. There is no museum caption to copy, so there is no cross-entropy target.

The update is GRPO. For each image the policy writes a group of descriptions. Each description gets English, cycle, and precision scores. Those scores become group advantages. The loss raises the probability of descriptions with positive advantage and lowers the probability of descriptions with negative advantage, with clipping so one step cannot move too far.

Stop when any of these happens:

1. Validation reward does not improve by `min_delta` for `patience` evaluations.
2. Validation English pass rate falls below `stop_english_floor`.
3. `max_steps` is reached.

Training reward alone is not a result. After the loop stops, keep the best validation checkpoint and run the held-out tests.

## Evaluation

Training reward is not a result.

Held-out test metrics:

- English gate pass rate
- DreamSim reconstruction similarity
- Pointable precision
- Specificity: SigLIP retrieval of the source image among 15 same-split distractors
- Caption length
- Human pairwise preference on 100 test images: hybrid vs zero-shot, hybrid vs CycleCap-only

A run counts as successful only if the hybrid beats the zero-shot baseline on human preference and specificity without collapsing English quality.

## Compute

This study needs a multi-GPU node for rollouts, reward models, and text-to-image reconstruction. CPU scoring of the English gate and advantage math can run locally. No paper numbers will be reported from this laptop.

## Venue

Primary target: TMLR, if the method ablations hold on museum images.
Alternate target: ACM Journal on Computing and Cultural Heritage, if the main finding is object-specific museum description rather than a general captioning method.

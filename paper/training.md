# Paper 1 training methodology

This note is the training recipe. The study constraints live in [`protocol.md`](protocol.md). The runnable walkthrough is [`notebooks/02_paper1_train.ipynb`](../notebooks/02_paper1_train.ipynb).

## Task

The policy sees one Met image and the prompt `Describe what you see.` It writes free English. Catalog titles, artists, and museum captions stay out of the prompt, the reward, and the training record. There is no required thinking format.

Each training record has only `object_id`, `image_path`, and `prompt`.

Debug model: `Qwen/Qwen2.5-VL-3B-Instruct`.  
Paper model: `Qwen/Qwen3-VL-8B-Instruct`.

The base vision-language weights stay frozen. Training updates LoRA adapters on the attention `q_proj` and `v_proj` layers, rank 64. The optimizer is AdamW with learning rate `5e-6`.

The judge `Qwen/Qwen2.5-VL-7B-Instruct` and the reconstructor `stabilityai/stable-diffusion-3-medium-diffusers` stay frozen. They score text. They are not trained.

## What one step is for

Supervised caption training would show the model a museum caption and ask it to copy that caption. This loop never does that. The model writes several descriptions of the same image. Better descriptions get a positive advantage. Worse descriptions get a negative advantage. The update makes the better descriptions more likely next time.

## Before the loop starts

1. Load `configs/paper1.yaml`.
2. Read the train and validation manifests.
3. On a debug run, cap validation to `val_limit` images. The pilot uses 4. A full run scores the complete validation split.
4. Check Hugging Face access to the policy, and unless skipped, the judge and CycleCap reconstructor.
5. Load the policy. The CycleCap reconstructor and the judge load on first use.
6. Open a fresh `outputs/paper1/train/metrics.jsonl`.
7. Score the validation images once with the untrained policy, save `start/`, and treat that validation reward as the first best score.

If `max_steps` is unset, the run uses `epochs * number of train images`. The pilot train set has 16 images, so one epoch is 16 steps unless early stopping fires first.

`prepare` stores each photograph with a long side of at most 1280 pixels. Training already resizes to that cap, and the full unique-image set does not fit on the GPU disk as original downloads.

## One training step

Step `t` uses train image `(t - 1) mod N`. After the last train image, the loop wraps around to the first image.

### 1. Sample a group of descriptions

The trainer loads the RGB image and builds the chat prompt: image plus `Describe what you see.`

The policy then generates 8 completions with sampling on, temperature `0.9`, and at most 220 new tokens. Sampling is what makes the 8 texts different. Those 8 texts are the group for this image.

The prompt tokens are discarded. Only the newly generated description is kept.

On a validation check, the policy writes one greedy caption instead: `do_sample=False` is passed explicitly, temperature off, most likely next token each time. The trainer does not inherit `do_sample` from the model's `generation_config`. That is the model's current best single description, used only for scoring progress.

### 2. Score each description

Each of the 8 descriptions is scored on its own. The image is the same for the whole group.

**Length mask.** Count the words in each description. If a description is shorter than half the group median, or longer than twice the group median, its English score is set to 0. This stops the group from being won by a one-word label or a long ramble.

**English.** On a full GPU run, the frozen judge reads the image and the description and returns clarity, fluency, and coherence from 1 to 10. Those three numbers are averaged and scaled to `[0, 1]`. The judge is told to score language only, not whether the description matches the image. The raw judge JSON, including atomic assertions, is saved with the score. If that JSON cannot be parsed, the judge retries. If the retry also fails, the score is recorded as failed with the parse error. A parse failure is not treated as clarity, fluency, and coherency of 1.

If the judge is skipped, a local English heuristic is used instead. That heuristic checks word count, Latin script, repetition, and whether the text looks like sentences. Any non-Latin letters, including a few Chinese characters inside an otherwise English sentence, score 0. A reply that says the model cannot see the image also scores 0. Sampling itself is limited to Latin tokens, and a mixed-script or refusal caption is resampled, so the policy cannot switch into Chinese mid-caption. The user prompt stays `Describe what you see.`

**English gate.** If English is below `0.55`, the description is gated. Cycle and precision are then set to 0. A description has to be readable English before visual match or claim precision can help it.

**CycleCap.** If the description passed the gate, Stable Diffusion 3 draws a new image from the text it actually receives after CLIP 77-token and T5 256-token truncation. DreamSim compares the reconstruction with the original Met image. The cycle score is `1 - DreamSim distance`, clipped to `[0, 1]`. Named markings that truncation dropped lose cycle credit, so a generic prefix cannot keep a high score after the marking is cut. The truncated text SD3 scored is saved with the caption. A description that can rebuild the picture scores higher.

**Precision.** If the description passed the gate, the same judge call that scored English also splits the description into short claims. A claim counts only if a person could point to it in the image and it is actually visible. Precision is the fraction of claims that pass. Named markings such as `"45"` must appear in a verified claim. If the judge marks that marking unverified, or leaves it out, precision cannot stay `1.0`. The saved claims are the record of that check. "A bronze vessel with two handles" can pass. "This object invites contemplation" does not. English stays a language gate for refusals and non-English text. Image accuracy comes from cycle and precision.

Each description now has three numbers: English, cycle, and precision.

The logged `train_reward` is the group average of the weighted sum:

`0.30 * English + 0.40 * cycle + 0.30 * precision`

That number is for watching the run. The weight update uses advantages, not this average.

### 3. Turn scores into advantages

GRPO compares descriptions inside the same group. It does not compare this image with another image.

For English, take the 8 English scores, subtract the group mean, and divide by the group standard deviation. Do the same separately for cycle, and separately for precision. If every description in the group got the same score on one reward, that reward contributes 0 advantage.

The advantage of one description is:

`0.30 * English_z + 0.40 * cycle_z + 0.30 * precision_z`

A positive advantage means this description beat the rest of its group after the three rewards were balanced. A negative advantage means it lost. Because each reward is normalized on its own, a large cycle score cannot hide a weak English or precision score.

### 4. Measure how likely each description is

Likelihood is a teacher-forced score of a caption the model already wrote. The trainer shows the policy the image, the prompt, and the exact caption tokens, then asks: at each caption position, how much probability did you put on the token that actually appears?

Sampling and scoring are separate passes. During sampling, the model writes the caption one token at a time. During scoring, the caption is already known, so every caption token can be scored in one forward pass. The sampling pass ran with gradients off, so the trainer measures likelihood again before the update.

For one description the input is:

1. The Met image
2. The chat prompt, ending at `Describe what you see.`
3. The sampled caption token ids, appended after that prompt

The model does not return one probability for the whole sentence. At every position it returns a score for every token in the vocabulary. Softmax turns those scores into probabilities. The trainer keeps only the probability of the token that actually comes next.

Tiny example, after the prompt:

| Position | Tokens so far | Actual next token | Model probability |
| --- | --- | --- | --- |
| 1 | prompt | `A` | 0.40 |
| 2 | prompt + `A` | `bronze` | 0.25 |
| 3 | prompt + `A bronze` | `vessel` | 0.50 |

The caption probability would be `0.40 * 0.25 * 0.50 = 0.05`. The trainer stores logs of those probabilities, because multiplying many small numbers underflows:

`(log 0.40 + log 0.25 + log 0.50) / 3`

That average log-probability is the likelihood used later. It is usually negative. Closer to 0 means the model found this caption more likely. A large negative number means the caption was surprising.

Only caption tokens count. The prompt is the same for every description of this image, so prompt tokens are masked out. Padding tokens are masked out too. Image tokens inserted by the vision-language processor stay on the prompt side of the mask. The code then averages the kept caption-token log-probs.

This measurement is done twice on the same weights, with dropout off:

- `old`: likelihood with gradients off. This is the policy that wrote the group.
- `new`: likelihood with gradients on. This is the number the loss can change.

On this trainer there is one update per group, so `old` and `new` start equal. The ratio `exp(new - old)` starts at 1. After the LoRA step, the next group is scored on the new weights.

Likelihood is the handle the optimizer can turn. The rewards decide which captions should become more likely. The log-probability is the quantity that moves.

### 5. Update the LoRA weights

For each description:

`ratio = exp(new_logprob - old_logprob)`

The unclipped term is `ratio * advantage`.  
The clipped term uses the same product after the ratio is limited to `[0.8, 1.2]`.

The loss is the negative mean of the smaller of those two terms. Minimizing it raises the probability of positive-advantage descriptions and lowers the probability of negative-advantage descriptions. Clipping stops one update from changing a description's probability by more than 20 percent.

Then:

1. Clear old gradients.
2. Backpropagate the loss through the LoRA weights.
3. Take one AdamW step.

The frozen judge and Stable Diffusion 3 do not receive gradients. Only the policy adapters change.

### 6. Log the step

The trainer appends one JSON line to `metrics.jsonl` and prints it. The line includes step, object id, train reward, loss, the 8 captions, the 8 advantages, and seconds. A short preview of the highest-advantage caption is printed under that line.

## Validation, every 4 steps

Before step 1, the trainer scores the validation images with the untrained policy and writes those captions to the step 0 metrics line. After steps 4, 8, 12, and so on, and also on the last allowed step, the trainer scores the validation images again.

For each validation image it writes one greedy caption, scores that caption with the same English, cycle, and precision rules, and records:

- `val_reward`: average weighted reward
- `val_english_pass`: fraction of validation captions that passed the English gate

Validation does not update weights. It only decides whether to keep going and which checkpoint is best.

The run saves `start/` before training, `last/` on every validation check, and `best/` only when that validation step becomes the new best step. The untrained start score is the first best, so a later checkpoint is kept only if it beats that start score by at least `0.005`. A later score that merely ties the current best does not replace `best/`.

## Stopping

The job stops when any of these happens:

1. Validation English pass rate falls below `0.5`. Reason: `english_collapse`.
2. Validation reward fails to beat the best value by at least `0.005` for 3 validation checks in a row. Reason: `no_val_improvement`.
3. The step count reaches `max_steps`. Reason: `max_steps`.

The start validation score is the previous best. A later validation score has to beat that start score by at least `0.005` to become the new best.

Training reward can rise while validation reward stalls. The run still stops. Training reward is not a paper result.

## After the loop

The trainer saves `final/`, writes `summary.json`, and keeps `best/` as the checkpoint to evaluate. Held-out tests come after that: English pass rate, DreamSim, pointable precision, SigLIP specificity, caption length, and human pairwise preference.

## What to watch while it runs

- Captions should stay readable English.
- Advantages should be mixed: some positive, some negative. If every advantage is 0, the group scores were identical and that step teaches nothing.
- `val_reward` should be the number that decides `best/`.
- `stop_reason` should eventually be `no_val_improvement`, `english_collapse`, or `max_steps`.

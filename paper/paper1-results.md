# Paper 1 debug results

This note compiles the Vast debug runs that exist on disk. These are pilot numbers from `Qwen/Qwen2.5-VL-3B-Instruct`, not journal results. Held-out test evaluation, the zero-shot baseline, and the 8B paper model have not been run.

Sources are the copied metrics under `outputs/paper1/vast-<instance>/`. Values below are taken from those `summary.json` and `metrics.jsonl` files.

## Protocol used by the debug jobs

- Task: Met Open Access image plus the prompt `Describe what you see.`
- Catalog titles, artists, and captions are not used as targets.
- Policy: `Qwen/Qwen2.5-VL-3B-Instruct` with LoRA rank 64.
- Judge, when enabled: `Qwen/Qwen2.5-VL-7B-Instruct`.
- CycleCap reconstructor, when enabled: `stabilityai/stable-diffusion-3-medium-diffusers` plus DreamSim.
- Reward weights: English 0.30, CycleCap/DreamSim 0.40, BalCapRL precision 0.30.
- English gate: 0.55. Length mask: `[0.5, 2.0]` times the group median.
- Pilot split: 16 train images, 4 validation images. Group size 8. `eval_every` 4. `min_delta` 0.005. Patience 3.
- Best checkpoint is saved only when validation sets a new best step.

English-only debug runs skip CycleCap and the judge. English is then the heuristic score, cycle and precision stay 0, and the reward ceiling is 0.30.

CycleCap debug runs so far also skipped the judge. Precision stayed 0, and the reward ceiling was 0.70.

## English-only runs

These jobs used a 24 GB class GPU. Validation English pass rate was 1.0 on every recorded eval.

| Instance | Steps | Stop | Start val | Best val | Best step | Later vals |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 68083609 | 8 | `max_steps` | 0.28232730878668855 | 0.28232730878668855 | 0 | step 4 0.28497987661999535; step 8 0.28202166655688354 |
| 68088297 | 16 | `max_steps` | 0.28137427168033263 | 0.2874582077149041 | 8 | step 4 0.2844086662927312; step 12 0.2852881531059311; step 16 0.28405610636506373 |
| 68206400 | 12 | `no_val_improvement` | 0.2824482180574247 | 0.2824482180574247 | 0 | step 4 0.2833522815164906; step 8 0.2830170884166615; step 12 0.2862250528163357 |

Earlier English-only copies on disk:

| Instance | Steps | Stop | Best val | Best step | Notes |
| --- | ---: | --- | ---: | ---: | --- |
| 67056362 | 8 | `max_steps` | 0.2860636771625112 | 4 | Copied metrics start at step 1; no start val row is in the file. Step 8 val 0.2842701410169907. |
| 68066650 | 8 | `max_steps` | 0.28198450190236674 | 0 | Start val. Step 4 0.2845407224139131; step 8 0.28245644012453724. |
| 68071312 | 8 | `max_steps` | 0.28438319859652816 | 0 | Start val. Step 4 0.28343510597697086; step 8 0.2826190840032073. |

What moved: greedy validation English stayed high, and a few evals rose by less than or slightly more than `min_delta`. Instance 68088297 is the only named English-only run whose best step left 0, at step 8 with val 0.2874582077149041.

What did not move: the English-only reward sat near the 0.30 ceiling. Mean start English on the four validation captions was about 0.94. Cycle and precision were unused. Instance 68206400 stopped at step 12 because later gains stayed below `min_delta` 0.005, including step 12 val 0.2862250528163357 against start 0.2824482180574247.

## CycleCap smokes, judge skipped

Both CycleCap jobs used an 80 GB GPU and installed `sentencepiece` plus `protobuf` so SD3 could load.

### Instance 68448145, 8 steps

- GPU: NVIDIA A100 80GB PCIe
- Job window: 2026-12-28T02:29:38Z to 2026-12-28T02:50:21Z
- Summary: `skip_cycle` false, `skip_judge` true, `best_step` 0, `best_val_reward` 0.5442459743365083, stop `max_steps`

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5442459743365083 | 0.9463842846103623 | 0.6508267223834991 | 0.0 | 1.0 |
| 4 | 0.5409705903591254 | 0.9529981303418804 | 0.6376778781414032 | 0.0 | 1.0 |
| 8 | 0.5459777007795847 | 0.9450952444796686 | 0.6561228185892105 | 0.0 | 1.0 |

Step 8 rose by 0.0017317264430764 over start, which is below `min_delta` 0.005, so best stayed the start checkpoint. Local `start/` and recovered Hub `best/` adapters are 59001752 bytes. `last/` and `final/` from this instance were not recovered after the GPU was destroyed.

### Instance 68482795, 16 steps

- GPU: NVIDIA A100X 81920 MiB
- Job window: 2026-12-28T06:31:38Z to 2026-12-28T07:16:13Z
- Summary: `skip_cycle` false, `skip_judge` true, `best_step` 12, `best_val_reward` 0.5529657921127468, stop `max_steps`
- Copied adapters: `start/`, `best/`, `last/`, and `final/` are each 59001752 bytes
- Metrics file: 132739 bytes

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5452893978512463 | 0.9421388924639014 | 0.6566193252801895 | 0.0 | 1.0 |
| 4 | 0.5366301227742043 | 0.9428510629910916 | 0.6344370096921921 | 0.0 | 1.0 |
| 8 | 0.5489018072233075 | 0.9561853572876831 | 0.6551155000925064 | 0.0 | 1.0 |
| 12 | 0.5529657921127468 | 0.9484443336500028 | 0.6710812300443649 | 0.0 | 1.0 |
| 16 | 0.5407504006365315 | 0.9528416541349143 | 0.6372447609901428 | 0.0 | 1.0 |

What moved: CycleCap scoring lifted validation reward from the English-only band near 0.28 into the mid-0.54 range, because DreamSim cycle scores around 0.65 now enter the weighted sum. On the 16-step run, step 12 beat start by 0.0076763942615005, which cleared `min_delta`, and mean cycle at that eval was 0.6710812300443649.

What did not move: the judge stayed off, so precision remained 0. English pass rate stayed 1.0. Step 16 fell back to 0.5407504006365315, so the saved best is step 12, not the last step. The 8-step smoke did not clear `min_delta`.

SD3 logs truncated CLIP prompts at 77 tokens. Diffusers still sends the caption to T5 with the default 256-token limit. Captions longer than that T5 window can still be cut.

## Blockers cleared

- Vast debug training, result copy, and GPU destroy now complete for English-only and CycleCap jobs.
- `--cycle` turns CycleCap on while the judge stays skipped. `--full-reward` turns both on.
- GPU hosts that cannot reach Hugging Face are skipped.
- Truncated Vast copies can be recovered with chunked SSH reads, and `start/`, `last/`, and `final/` are backed up under `run/` on the Hub.
- SD3 tokenizer dependencies are installed on CycleCap jobs.
- PR #6 merged to `main` at `88254b310b9645f06aee460ba80090b752344269`.

## What remains

- Full-reward debug run: CycleCap on and judge on, still on the 3B debug model.
- Held-out test metrics from the protocol: English pass rate, DreamSim, pointable precision, SigLIP specificity, caption length, and human pairwise preference.
- Zero-shot baseline and the planned ablations.
- Paper model `Qwen/Qwen3-VL-8B-Instruct`.
- No journal numbers are claimed from these debug pilots.

## Full-reward debug

Not run yet. This section will be filled after the 3B smoke with CycleCap and the judge both enabled.

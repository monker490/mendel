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

CycleCap debug runs that skipped the judge left precision at 0, so the reward ceiling was 0.70.

The full-reward debug runs turned both CycleCap and the judge on. English then came from the judge, precision was scored, and the reward ceiling was 1.00.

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

## Full-reward debug, CycleCap and judge on

### Instance 68491086, 8 steps

- Command: `python -m mendel vast-train --debug --full-reward --max-steps 8 --ref main --yes`
- `--cycle` alone would have left the judge skipped, so this smoke used `--full-reward`.
- GPU: NVIDIA A100 80GB PCIe, 81920 MiB
- Job window: 2026-12-28T07:31:09Z to 2026-12-28T08:10:55Z
- Summary: `skip_cycle` false, `skip_judge` false, `best_step` 0, `best_val_reward` 0.7732828450202942, stop `max_steps`
- Copied adapters: `start/`, `best/`, `last/`, and `final/` are each 59001752 bytes
- Metrics file: 68297 bytes
- Job `EXIT` was 0. The instance was destroyed after the copy. Vast was idle afterwards.

The log shows the 3B policy loading 2 checkpoint shards, the 7B judge fetching 5 files and loading 5 shards, and SD3 fetching 26 files and loading all 9 pipeline components. Both the judge and SD3 loaded. No CUDA out-of-memory error was recorded.

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.7732828450202942 | 0.7749999999999999 | 0.6644571125507355 | 0.9166666666666666 | 1.0 |
| 4 | 0.765532809495926 | 0.7500000000000001 | 0.6325820237398148 | 0.9583333333333334 | 1.0 |
| 8 | 0.7639368643472484 | 0.75 | 0.6385509520769119 | 0.945054945054945 | 1.0 |

Train rewards on the eight scored groups stayed in the same band: step 1 0.7607056268623897, step 2 0.8097858868042629, step 3 0.7072940015792846, step 4 0.7582842936686107, step 5 0.6330851471424102, step 6 0.803370251059532, step 7 0.6839379251003266, step 8 0.6219479322433472. Step times were about 164 to 258 seconds.

What moved: turning the judge on added a precision term around 0.92 to 0.96 and replaced the heuristic English score with the judge score. Start validation reward rose from the CycleCap-only band near 0.54 to 0.7732828450202942. Mean start English fell from about 0.94 under the heuristic to 0.775 under the judge. All four validation captions still passed the 0.55 English gate.

What did not move: step 4 val 0.765532809495926 and step 8 val 0.7639368643472484 both stayed below start, so best remained the untrained checkpoint. Eight debug steps did not produce a new best under the full reward.

Some captions also exceeded SD3 T5's default 256-token window, in addition to the CLIP 77-token truncation.

### Instance 68499286, 16 steps

- Command: `python -m mendel vast-train --debug --full-reward --max-steps 16 --ref main --yes`
- Ref: `main` at `88254b310b9645f06aee460ba80090b752344269`
- GPU: NVIDIA A100 80GB PCIe, 81920 MiB
- Job window: 12:33:40 AM PT to 1:45:15 AM PT on 2026-12-28
- Summary: `skip_cycle` false, `skip_judge` false, `best_step` 8, `best_val_reward` 0.792537966966629, stop `max_steps`
- Copied adapters: `start/`, `best/`, `last/`, and `final/` are each 59001752 bytes
- Metrics file: 130063 bytes
- Job `EXIT` was 0. The PC went offline before the local copy. The GPU was later found idle and destroyed. Vast is now empty.

The log shows the 3B policy loading 2 checkpoint shards, the 7B judge fetching 5 files and loading 5 shards, and SD3 fetching 26 files and loading all 9 pipeline components. Both the judge and SD3 loaded. No CUDA out-of-memory error was recorded.

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.571124849319458 | 0.5750000000000001 | 0.480937123298645 | 0.6875 | 0.75 |
| 4 | 0.7707092675140925 | 0.8 | 0.6269963830709457 | 0.9330357142857143 | 1.0 |
| 8 | 0.792537966966629 | 0.825 | 0.6516574174165726 | 0.9479166666666666 | 1.0 |
| 12 | 0.7799504467419215 | 0.75 | 0.6641618311405182 | 0.9642857142857143 | 1.0 |
| 16 | 0.7546131521004897 | 0.7250000000000001 | 0.6540809571743011 | 0.9182692307692308 | 1.0 |

Start English pass was 0.75. Object 216 was gated: English 0.1, cycle 0.0, precision 0.0, gated true, reward 0.03. The other start captions were object 126 reward 0.7519224548339845, object 151 reward 0.653209810256958, and object 205 reward 0.8493671321868896.

Train rewards on the sixteen scored groups: step 1 0.7521637490662662, step 2 0.7255735033750534, step 3 0.547001251578331, step 4 0.596856505228923, step 5 0.3306244277954101, step 6 0.830461511015892, step 7 0.7795988454421361, step 8 0.7045111680030822, step 9 0.5335880043109259, step 10 0.6362444116519047, step 11 0.41370120048522946, step 12 0.5433315299238477, step 13 0.7737419320701006, step 14 0.791253718137741, step 15 0.7627604810680662, step 16 0.47317899882793424. Step times were 142.794 to 224.3 seconds.

What moved: step 4 val 0.7707092675140925 and step 8 val 0.792537966966629 both beat the gated start. Best is step 8 at 0.792537966966629. English pass rose from 0.75 at start to 1.0 at steps 4, 8, 12, and 16. Object 216 left the gate after start.

What did not move: step 12 val 0.7799504467419215 and step 16 val 0.7546131521004897 stayed below the step 8 best, so the saved checkpoint is step 8, not the last step. These remain debug pilot numbers.

Some captions also exceeded SD3 T5's default 256-token window, in addition to the CLIP 77-token truncation.

## Blockers cleared

- Vast debug training, result copy, and GPU destroy now complete for English-only, CycleCap, and full-reward jobs.
- `--cycle` turns CycleCap on while the judge stays skipped. `--full-reward` turns both on.
- GPU hosts that cannot reach Hugging Face are skipped.
- Truncated Vast copies can be recovered with chunked SSH reads, and `start/`, `last/`, and `final/` are backed up under `run/` on the Hub.
- SD3 tokenizer dependencies are installed on CycleCap jobs.
- The 3B debug stack can load the policy, the 7B judge, and SD3 together on an 80 GB GPU.
- PR #6 merged to `main` at `88254b310b9645f06aee460ba80090b752344269`.

## What remains

- Held-out test metrics from the protocol: English pass rate, DreamSim, pointable precision, SigLIP specificity, caption length, and human pairwise preference.
- Zero-shot baseline and the planned ablations.
- A longer full-reward debug run beyond these 16 steps, if the 16-step pilot is still treated as a debug result rather than a paper training run.
- Paper model `Qwen/Qwen3-VL-8B-Instruct`.
- SD3 prompt windows: CLIP 77 tokens and T5 256 tokens can drop the tail of long museum descriptions.
- No journal numbers are claimed from these debug pilots.

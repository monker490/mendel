# Paper 1 debug results

This note compiles the Vast debug runs that exist on disk. These are pilot numbers from `Qwen/Qwen2.5-VL-3B-Instruct`, not journal results. Held-out test evaluation, the zero-shot baseline, and the 8B paper model have not been run.

The earlier full-reward runs used the scoring that was on `main` at `88254b310b9645f06aee460ba80090b752344269`, before the scoring fixes. Instance 68656809 used the first scoring fixes on `cursor/paper1-scoring-fixes-c52c` at `e553c08`. Instance 68668148 used the bugfixed scoring on that branch at `961ab42`. PR #8 later merged those fixes to `main` at `b2c9a16bde883f6babaf8106a3beb5fae4574f7f`, after review commit `96924b8` kept CLIP truncation and spaced digits from hiding named markings. Instance 68668148 was not repeated on that later commit. Instance 68833584 then trained on `main` at `d559de72325f2fe5ede0a569a55a64079925581a`, which already includes those scoring fixes. Scores from the scoring-fix runs are not directly comparable to the earlier overnight run. The two scoring-fix starts are also not a clean comparison, because 68668148 includes the apostrophe, century, and gated `cycle_prompt` fixes. Run 68833584 and run 68668148 share the same start val.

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

The full-reward debug runs turned both CycleCap and the judge on. English then came from the judge, precision was scored, and the reward ceiling was 1.00. The scoring-fix jobs also pinned greedy validation decode and scored cycle on the truncated text SD3 received. The earlier full-reward jobs used the scoring that was on `main` before those fixes.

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

### Instance 68656809, 16 steps, scoring fixes

- Command: `python -m mendel vast-train --debug --max-steps 16 --full-reward --ref cursor/paper1-scoring-fixes-c52c --yes`
- Ref: `cursor/paper1-scoring-fixes-c52c` at `e553c0830529e035a1515e94033c4d5200b2bf8b`
- GPU: NVIDIA A100X, 81920 MiB
- Job window: 5:31:35 PM PT to 6:37:45 PM PT on 2026-12-28
- Summary: `skip_cycle` false, `skip_judge` false, `best_step` 8, `best_val_reward` 0.6901724440710885, stop `max_steps`
- Copied adapters: `start/`, `best/`, `last/`, and `final/` are each 59001752 bytes
- Metrics file: 901197 bytes
- Job `EXIT` was 0. The instance was destroyed after the copy.

This run used the new scoring: validation decode is greedy, cycle is scored on the text SD3 can read, and a named marking that truncation drops loses cycle credit. Start val was 0.44517225742340094, best was 0.6901724440710885 at step 8, and final was 0.6380756752831596 at step 16. These scores are not directly comparable to the earlier overnight run on instance 68499286, which used the earlier scoring and recorded start val 0.571124849319458, best 0.792537966966629 at step 8, and final 0.7546131521004897 at step 16.

The log shows the 3B policy loading 2 checkpoint shards, the 7B judge fetching 5 files and loading 5 shards, and SD3 fetching 26 files and loading all 9 pipeline components. Both the judge and SD3 loaded. The log warned that `do_sample` was `False` while `temperature` was `1e-06`, which matches pinned greedy validation decode. Every validation caption recorded `judge_parse_ok` true.

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.44517225742340094 | 0.65 | 0.1254306435585022 | 0.6666666666666666 | 0.75 |
| 4 | 0.6333059382438659 | 0.775 | 0.3145148456096649 | 0.9166666666666666 | 1.0 |
| 8 | 0.6901724440710885 | 0.75 | 0.4999846816062927 | 0.8839285714285714 | 1.0 |
| 12 | 0.5950086808204651 | 0.85 | 0.18908420205116272 | 0.88125 | 1.0 |
| 16 | 0.6380756752831596 | 0.75 | 0.3362606167793274 | 0.9285714285714286 | 1.0 |

Start English pass was 0.75. Object 216 was gated: English 0.4, cycle 0.0, precision 0.0, gated true, reward 0.12. Its saved `cycle_prompt` is the previous teapot prompt, not the armchair caption. The other start captions were object 126 reward 0.7406890296936035, object 151 reward 0.38, and object 205 reward 0.54.

Train rewards on the sixteen scored groups: step 1 0.5852853615640046, step 2 0.8320366009840598, step 3 0.42691933035850516, step 4 0.6384321801544545, step 5 0.35459291747638155, step 6 0.7989997804164887, step 7 0.5665118157786208, step 8 0.5116418434040888, step 9 0.7148093883480344, step 10 0.6876668445553099, step 11 0.4769061325277601, step 12 0.4685032624006271, step 13 0.5296813637302036, step 14 0.6265377595878782, step 15 0.4954116429885228, step 16 0.5264455830612224. Step times were 156.054 to 223.134 seconds.

Object 126 kept a crack caption through step 8. Start, step 4, and step 8 describe a horizontal crack and do not name a number. Those three evals share cycle 0.5017225742340088, precision 1.0, and reward 0.7406890296936035. Steps 12 and 16 name `"45"` and a hole. `"456"` did not appear. At steps 12 and 16, `cycle_prompt` ends before the `"45"` sentence, and cycle scored 0.0. Precision was 0.9 at step 12 and 1.0 at step 16. The judge marked the `"45"` claim verified at step 16.

Two scoring bugs showed up in this run. Apostrophes were treated as quotes. Step 8 object 216 uses `chair's` twice, stayed ungated, and cycle scored 0.0 after extraction treated the span between those apostrophes as a named detail that the truncated prompt did not contain. Century numbers such as 18 and 19 were treated as named details. Start object 151 names the 18th or 19th century, start object 205 names the 19th century, both `cycle_prompt` strings stop before those numbers, and both ungated cycle scores were 0.0.

What moved: step 4 val 0.6333059382438659 and step 8 val 0.6901724440710885 both beat the gated start. Best is step 8 at 0.6901724440710885. English pass rose from 0.75 at start to 1.0 at steps 4, 8, 12, and 16. Through step 8, object 126 stayed on the crack caption.

What did not move: step 12 val 0.5950086808204651 and step 16 val 0.6380756752831596 stayed below the step 8 best, so the saved checkpoint is step 8, not the last step. After step 8, object 126 named `"45"`, and cycle scored 0.0 because truncation dropped that marking. These remain debug pilot numbers under the new scoring.

### Instance 68668148, 16 steps, bugfixed scoring

- Command: `python -m mendel vast-train --debug --max-steps 16 --full-reward --ref cursor/paper1-scoring-fixes-c52c --yes`
- Ref: `cursor/paper1-scoring-fixes-c52c` at `961ab429313406338028b736e5f0d3fc4bd1c3bf`
- GPU: NVIDIA A100 80GB PCIe, 81920 MiB
- Job window: 6:53:51 PM PT to 7:58:13 PM PT on 2026-12-28
- Summary: `skip_cycle` false, `skip_judge` false, `best_step` 16, `best_val_reward` 0.7626918256282806, stop `max_steps`
- Copied adapters: `start/`, `best/`, `last/`, and `final/` are each 59001752 bytes
- Metrics file: 893702 bytes
- Job `EXIT` was 0. The instance was destroyed after the copy.

This run used the bugfixed scoring at `961ab42`. Run 68656809 used `e553c08`, before the apostrophe, century, and gated `cycle_prompt` fixes, so the two starts are not a clean comparison. The later review commit `96924b8` is on `main` at `b2c9a16`, and this debug run was not repeated on that commit. Start val was 0.6047838095823923. The curve fell at step 4 to 0.45816951990127563, then rose through step 8 0.7195129466056824, step 12 0.7264385056495668, and step 16 0.7626918256282806. Best is step 16. English pass was 0.75, 0.5, 1.0, 1.0, and 1.0.

The log shows the 3B policy loading 2 checkpoint shards, the 7B judge fetching 5 files and loading 5 shards, and SD3 fetching 26 files and loading all 9 pipeline components. Both the judge and SD3 loaded. The log warned that `do_sample` was `False` while `temperature` was `1e-06`, which matches pinned greedy validation decode. Every validation caption recorded `judge_parse_ok` true.

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.6047838095823923 | 0.675 | 0.46404285728931427 | 0.7222222222222222 | 0.75 |
| 4 | 0.45816951990127563 | 0.625 | 0.3016737997531891 | 0.5 | 0.5 |
| 8 | 0.7195129466056824 | 0.8 | 0.49096986651420593 | 0.94375 | 1.0 |
| 12 | 0.7264385056495668 | 0.775 | 0.5082837641239166 | 0.96875 | 1.0 |
| 16 | 0.7626918256282806 | 0.75 | 0.6254795640707016 | 0.9583333333333334 | 1.0 |

Start English pass was 0.75. Object 216 was gated: English 0.3, cycle 0.0, precision 0.0, gated true, reward 0.09, and `cycle_prompt` empty. The other start captions were object 126 reward 0.7281132125854493, object 151 reward 0.7626098696390788, and object 205 reward 0.8384121561050415. Step 4 English pass was 0.5 because objects 151 and 216 were gated, both with empty `cycle_prompt`.

Train rewards on the sixteen scored groups: step 1 0.5781868619690924, step 2 0.8264387404460174, step 3 0.5272979597668899, step 4 0.521240366155451, step 5 0.4400701871657754, step 6 0.6689700752780551, step 7 0.7686468023061752, step 8 0.6182816174200603, step 9 0.27561461968081336, step 10 0.7176603374156085, step 11 0.7264794552326201, step 12 0.7047344571352004, step 13 0.4406286488260541, step 14 0.35881444513797756, step 15 0.4409771343072255, step 16 0.6446746594410439. Step times were 138.992 to 240.753 seconds.

Apostrophes and century numbers no longer zeroed cycle. Start object 205 names the 19th century, `cycle_prompt` stops before that number, and cycle scored 0.7460303902626038. Step 8 object 151 contains `chair's`, stayed ungated, and cycle scored 0.6054123640060425. Step 12 objects 151, 205, and 216 name centuries and keep cycle 0.6733312606811523, 0.7377488613128662, and 0.622054934501648. Step 16 object 151 names the 18th or 19th century and cycle scored 0.6659801006317139. Gated captions saved an empty `cycle_prompt`: start object 216, step 4 object 151, and step 4 object 216.

Object 126 still changed its marking. Start, step 4, and step 16 describe a horizontal crack and share cycle 0.47028303146362305, precision 1.0, and reward 0.7281132125854493. Steps 8 and 12 name `"45"` and a hole. `"456"` did not appear. At steps 8 and 12, `cycle_prompt` ends before the `"45"` sentence, and cycle scored 0.0. Precision was 0.9 at step 8 and 1.0 at step 12.

What moved: after the step 4 drop, validation reward rose at steps 8, 12, and 16. Best is step 16 at 0.7626918256282806. English pass reached 1.0 at steps 8, 12, and 16. Apostrophes, century numbers, and gated `cycle_prompt` recording no longer matched the 68656809 bugs.

What did not move: object 126 still switched between a crack and `"45"`. When `"45"` was truncated, cycle scored 0.0. These remain debug pilot numbers under the bugfixed scoring.

### Instance 68833584, 24 steps, longer debug run

- Command: `python -m mendel vast-train --debug --max-steps 32 --full-reward --ref main --yes`
- Ref: `main` at `d559de72325f2fe5ede0a569a55a64079925581a`
- GPU: NVIDIA A100 80GB PCIe, 81920 MiB
- Local window: 1:25:34 PM PT to 3:09:24 PM PT on 2026-12-29
- GPU job window: 1:26:37 PM PT to 3:06:32 PM PT on 2026-12-29
- Summary: `skip_cycle` false, `skip_judge` false, `best_step` 12, `best_val_reward` 0.7945211696624757, stop `no_val_improvement` at step 24
- Copied adapters: `start/`, `best/`, `last/`, and `final/` are each 59001752 bytes
- Metrics file: 1305807 bytes
- Job `EXIT` was 0. The instance was destroyed after the copy.

This run used the scoring already on `main` at `d559de7`. The command asked for 32 steps. Debug patience 3 stopped the run at step 24, after steps 16, 20, and 24 failed to beat the step 12 best by `min_delta` 0.005. Start val was 0.6047838095823923, the same start as run 68668148. The curve is not monotonic: step 4 rose to 0.7065910947322847, step 8 fell to 0.6323912274837493, step 12 rose to 0.7945211696624757, then steps 16, 20, and 24 fell to 0.732040331363678, 0.6338368356227875, and 0.623090707063675. Best is step 12. English pass was 0.75, 1.0, 0.75, 1.0, 1.0, 0.75, and 0.75.

The best, 0.7945211696624757, beats run 68668148's best of 0.7626918256282806 by 0.03182934403419502. At the shared step 16, this run scored 0.732040331363678, which is lower than 68668148's step 16 best of 0.7626918256282806. The saved checkpoint is step 12, not the last step.

The log shows the 3B policy loading 2 checkpoint shards, the 7B judge fetching 5 files and loading 5 shards, and SD3 fetching 26 files and loading all 9 pipeline components. Both the judge and SD3 loaded. The log warned that `do_sample` was `False` while `temperature` was `1e-06`, which matches pinned greedy validation decode. Every validation caption recorded `judge_parse_ok` true.

| Step | Val reward | Mean English | Mean cycle | Mean precision | English pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.6047838095823923 | 0.675 | 0.46404285728931427 | 0.7222222222222222 | 0.75 |
| 4 | 0.7065910947322847 | 0.775 | 0.49772773683071136 | 0.9166666666666666 | 1.0 |
| 8 | 0.6323912274837493 | 0.775 | 0.4372280687093735 | 0.75 | 0.75 |
| 12 | 0.7945211696624757 | 0.85 | 0.614427924156189 | 0.9791666666666666 | 1.0 |
| 16 | 0.732040331363678 | 0.7000000000000001 | 0.617600828409195 | 0.9166666666666666 | 1.0 |
| 20 | 0.6338368356227875 | 0.75 | 0.4595920890569687 | 0.75 | 0.75 |
| 24 | 0.623090707063675 | 0.7250000000000001 | 0.4514767676591873 | 0.75 | 0.75 |

Start English pass was 0.75. Object 216 was gated: English 0.3, cycle 0.0, precision 0.0, gated true, reward 0.09, and `cycle_prompt` empty. The other start captions were object 126 reward 0.7281132125854493, object 151 reward 0.7626098696390788, and object 205 reward 0.8384121561050415. The later English pass values of 0.75 are object 151 gated at English 0.5, with empty `cycle_prompt`, at steps 8, 20, and 24.

Train rewards on the twenty-four scored groups: step 1 0.6502713626623153, step 2 0.8306908929347991, step 3 0.6436261842467568, step 4 0.6611697661876679, step 5 0.39569646834116146, step 6 0.8007386359146662, step 7 0.7470856520804493, step 8 0.6539478721221288, step 9 0.6275241381471806, step 10 0.6216539165128259, step 11 0.6252337937127976, step 12 0.49842098832130427, step 13 0.5909166061878205, step 14 0.4726508589585622, step 15 0.6021956511338552, step 16 0.33707604910646166, step 17 0.6486100232601166, step 18 0.7839539478222529, step 19 0.4945157197388736, step 20 0.5337036728858947, step 21 0.41014155923678863, step 22 0.7173521995544434, step 23 0.6750226259231568, step 24 0.6201575767993927. Step times were 151.478 to 207.61 seconds.

Object 126 named a crack at the best step. Start, step 12, and step 24 describe a horizontal crack and share cycle 0.47028303146362305, precision 1.0, and reward 0.7281132125854493. Steps 8, 16, and 20 also describe a crack. Step 8 cycle was 0.47255945205688477. Step 4 named `"45"` and a hole. `"456"` did not appear. At step 4, `cycle_prompt` ends before the `"45"` sentence, and cycle scored 0.0. Precision at step 4 was 1.0.

What moved: step 4 and step 12 both beat the gated start. Best is step 12 at 0.7945211696624757, above the earlier 16-step best. At the best step, object 126 was back on the crack caption.

What did not move: the curve fell at step 8 and again after step 12, so the run stopped at step 24 for `no_val_improvement`. Step 16 stayed below run 68668148's step 16. Object 126 still named `"45"` at step 4, and truncation set cycle to 0. These remain debug pilot numbers under the scoring on `main`.

## Blockers cleared

- Vast debug training, result copy, and GPU destroy now complete for English-only, CycleCap, and full-reward jobs.
- `--cycle` turns CycleCap on while the judge stays skipped. `--full-reward` turns both on.
- GPU hosts that cannot reach Hugging Face are skipped.
- Truncated Vast copies can be recovered with chunked SSH reads, and `start/`, `last/`, and `final/` are backed up under `run/` on the Hub.
- SD3 tokenizer dependencies are installed on CycleCap jobs.
- The 3B debug stack can load the policy, the 7B judge, and SD3 together on an 80 GB GPU.
- PR #6 merged to `main` at `88254b310b9645f06aee460ba80090b752344269`.
- PR #8 merged the scoring fixes to `main` at `b2c9a16bde883f6babaf8106a3beb5fae4574f7f`.

## What remains

- Held-out test metrics from the protocol: English pass rate, DreamSim, pointable precision, SigLIP specificity, caption length, and human pairwise preference.
- Zero-shot baseline and the planned ablations.
- Paper model `Qwen/Qwen3-VL-8B-Instruct`.
- SD3 prompt windows: CLIP 77 tokens and T5 256 tokens can drop the tail of long museum descriptions.
- The apostrophe, century, and gated `cycle_prompt` bugs seen on instance 68656809 were fixed before instance 68668148, and those fixes are on `main` at `b2c9a16bde883f6babaf8106a3beb5fae4574f7f`.
- Object 126 still changed its marking. On 68656809 it named `"45"` at steps 12 and 16 after a crack caption through step 8. On 68668148 it was a crack at start, step 4, and step 16, and `"45"` at steps 8 and 12. On 68833584 it named a crack at the best step, and step 4 named `"45"`, where truncation set cycle to 0. That truncation penalty is the merged scoring behavior.
- Instance 68833584 ran past 16 steps and stopped at step 24 for `no_val_improvement`. Best is step 12 at 0.7945211696624757. These remain debug pilot numbers.
- No journal numbers are claimed from these debug pilots.

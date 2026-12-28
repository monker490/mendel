# Paper 1: A Met image vocabulary without catalog labels

## Status

Manuscript skeleton. No results are reported yet.

## Claim

A vision-language model can learn a descriptive vocabulary from Metropolitan Museum of Art images alone. The model sees an artwork and the prompt `Describe what you see.` Training uses GRPO with three rewards: coherent English, CycleCap reconstruction, and pointable precision. Catalog titles, artists, and captions are never used as targets.

This checkpoint is the cutline for later work. Music description begins only after this vocabulary exists.

## Method

1. Split public-domain Met images by shared `primaryImage` URL.
2. Sample 8 descriptions per image.
3. Gate on coherent English.
4. Reconstruct the image from the description and score DreamSim.
5. Score pointable, visible claims.
6. Normalize the three rewards separately, then update the policy.

## Experiments

| ID | System |
| --- | --- |
| B0 | Zero-shot instruct baseline |
| A1 | CycleCap only |
| A2 | English + precision |
| A3 | English + reconstruction |
| A4 | Full hybrid |
| A5 | Hybrid with vanilla GRPO |

## Evaluation

Held-out test metrics: English pass rate, DreamSim, pointable precision, SigLIP specificity, caption length, and human pairwise preference on 100 images.

Success: A4 beats B0 on human preference and specificity, with English quality intact.

## Results

Debug pilot numbers are compiled in [`paper1-results.md`](paper1-results.md). They are not journal results.

## Out of scope

Lyrics, audio, music description, multi-agent streaming, and charts.

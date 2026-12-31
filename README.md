# Mendel

Paper 1 builds a descriptive vocabulary from Metropolitan Museum of Art Open Access images.

The model sees an artwork and the prompt `Describe what you see.` It is trained with GRPO. Catalog titles, artists, and captions are not used as targets. Music description starts only after this image-vocabulary checkpoint exists.

## Reward

1. Coherent English first: clarity, fluency, and coherence.
2. CycleCap visual match: reconstruct an image from the description and compare it with the original using DreamSim.
3. BalCapRL precision: keep claims that are pointable and visible.
4. Decoupled group normalization so one reward cannot hide the others.

Protocol: [`paper/protocol.md`](paper/protocol.md). Training methodology: [`paper/training.md`](paper/training.md). Manuscript skeleton: [`paper/paper1.md`](paper/paper1.md). Debug run narrative: [`paper/paper1-results.md`](paper/paper1-results.md).

## Notebook

Start with [`notebooks/01_met_ingest.ipynb`](notebooks/01_met_ingest.ipynb). It shows how a Met photograph becomes a model input: image plus `Describe what you see.`

Then open [`notebooks/02_paper1_train.ipynb`](notebooks/02_paper1_train.ipynb). It runs the training scripts and prints progress.

## Setup

```bash
python -m pip install -e .[dev,data]
python -m pytest
```

Optional Hugging Face login, once, in a terminal. Do not put the token in a notebook:

```bash
python -c "from huggingface_hub import login; login()"
```

## Paper 1 local pilot

```bash
python -m mendel build-splits --config configs/paper1.yaml --limit 240 --out data/paper1/splits
python -m mendel prepare-pilot --config configs/paper1.yaml
```

The full unique-image splits omit `--limit` and use `prepare` instead of `prepare-pilot`:

```bash
python -m mendel build-splits --config configs/paper1.yaml --out data/paper1/splits
python -m mendel prepare --config configs/paper1.yaml
```

Training, CycleCap reconstruction, and the zero-shot VLM baseline need a GPU and `pip install -e .[train]`.

## Training loop

GRPO samples descriptions, scores them, and updates LoRA weights from group advantages. The recipe is in [`paper/training.md`](paper/training.md).

```bash
python -m mendel train --config configs/paper1.yaml --debug --max-steps 8
```

The job writes `outputs/paper1/train/metrics.jsonl`, `start/`, `best/`, `last/`, and `final/`. It scores validation once before training, then stops on stalled validation reward, English collapse, or `max_steps`. `--push-to-hub aryslansid/mendel-paper1` uploads the best checkpoint to the repo root, plus `run/metrics.jsonl`, `run/summary.json`, and `run/start`, `run/last`, and `run/final` backups.

## Automated Vast GPU job

This laptop does not train. One command rents a Vast GPU, clones this repo, trains, stores the results, and destroys the instance.

Dry run, no charge:

```bash
python -m mendel vast-train --debug --max-steps 8
```

Actual smoke run:

```bash
python -m mendel vast-train --debug --max-steps 8 --yes
```

The remote machine clones the current git branch, unless `--ref` is set. Hugging Face credentials are copied over SSH and are not printed. If the job fails, logs are still copied locally and the instance is destroyed. If training files were written but the local copy fails, the instance is kept until those files can be copied. Results go to the private Hugging Face repo `aryslansid/mendel-paper1` and `outputs/paper1/vast-<instance>/`. The first smoke leaves CycleCap and the judge off. Use `--cycle` to turn CycleCap on while the judge stays skipped, after this Hugging Face account can download `stabilityai/stable-diffusion-3-medium-diffusers`. Use `--full-reward` only when both CycleCap and the judge should run, and only on a GPU with enough memory.

`--paper` is the non-debug switch. It loads `Qwen/Qwen3-VL-8B-Instruct`, builds the full unique-image splits, downloads the full train, validation, and test images, and scores the complete validation split. Leaving off `--debug` is not enough, because Vast debug still defaults to on. `--paper` without `--max-steps` trains for one epoch of the full train split, unless early stopping fires first. CycleCap and the judge still stay off unless `--full-reward` is set. A paper run stores 1280-pixel images, requests 200 GB of disk, and allows 72 hours. Debug CycleCap still requests 100 GB and 24 hours.

```bash
python -m mendel vast-train --paper --full-reward --ref main
```

## Current status

The Paper 1 data path, English evaluation, reward math, GRPO loop, and tests run locally. CycleCap debug runs with the judge skipped have finished: an 8-step smoke kept the start checkpoint, and a 16-step run set a new best at step 12. An 8-step full-reward debug run loaded the judge and SD3; validation did not beat the start score. A 16-step full-reward debug run set a new best at step 8. No journal numbers are claimed yet.

#!/usr/bin/env bash
# Runs on the rented GPU. Do not put tokens in this file.
set -euo pipefail

ROOT="${MENDEL_ROOT:-/workspace/mendel}"
OUT="${MENDEL_OUT:-$ROOT/outputs/paper1/train}"
HUB_REPO="${MENDEL_HUB_REPO:-}"
CONFIG="${MENDEL_CONFIG:-configs/paper1.yaml}"
SPLIT_LIMIT="${MENDEL_SPLIT_LIMIT:-240}"

cd "$ROOT"
mkdir -p "$OUT" /workspace/job
exec > >(tee -a /workspace/job/run.log) 2>&1

echo "gpu job start: $(date -u +%FT%TZ)"
nvidia-smi
if [[ -n "${MENDEL_HUB_REPO:-}" && -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is required to upload results"
  exit 1
fi
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("image torch cannot see CUDA")
PY
python -m pip install -e . --no-deps
python -m pip install "transformers>=4.51" "accelerate>=0.33" "peft>=0.12" "diffusers>=0.30" "dreamsim>=0.2" "huggingface_hub>=0.24" "datasets>=3.0" "ipywidgets>=8.1" "pyarrow>=16.0" "numpy>=1.26" "pillow>=10.0" "pyyaml>=6.0" "requests>=2.31"

python -m mendel build-splits --config "$CONFIG" --limit "$SPLIT_LIMIT" --out data/paper1/splits
python -m mendel prepare-pilot --config "$CONFIG"

train_args=(python -m mendel train --config "$CONFIG" --out "$OUT")
if [[ "${MENDEL_DEBUG:-1}" == "1" ]]; then
  train_args+=(--debug)
fi
if [[ -n "${MENDEL_MAX_STEPS:-}" ]]; then
  train_args+=(--max-steps "$MENDEL_MAX_STEPS")
fi
if [[ "${MENDEL_SKIP_CYCLE:-1}" == "1" ]]; then
  train_args+=(--skip-cycle)
fi
if [[ "${MENDEL_SKIP_JUDGE:-1}" == "1" ]]; then
  train_args+=(--skip-judge)
fi
if [[ -n "$HUB_REPO" ]]; then
  train_args+=(--push-to-hub "$HUB_REPO")
fi

"${train_args[@]}"

if [[ -n "$HUB_REPO" ]]; then
  python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo = os.environ["MENDEL_HUB_REPO"]
out = Path(os.environ.get("MENDEL_OUT", "outputs/paper1/train"))
api = HfApi()
api.create_repo(repo, exist_ok=True, private=True)
for name in ("metrics.jsonl", "summary.json"):
    path = out / name
    if path.exists():
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"run/{name}",
            repo_id=repo,
        )
print(f"uploaded run files to {repo}")
PY
fi

echo "gpu job done: $(date -u +%FT%TZ)"
touch /workspace/job/DONE

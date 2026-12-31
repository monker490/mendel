#!/usr/bin/env bash
# Runs on the rented GPU. Do not put tokens in this file.
set -euo pipefail

strip_cr() {
  printf '%s' "${1//$'\r'/}"
}

ROOT="$(strip_cr "${MENDEL_ROOT:-/workspace/mendel}")"
OUT="$(strip_cr "${MENDEL_OUT:-$ROOT/outputs/paper1/train}")"
HUB_REPO="$(strip_cr "${MENDEL_HUB_REPO:-}")"
CONFIG="$(strip_cr "${MENDEL_CONFIG:-configs/paper1.yaml}")"
SPLIT_LIMIT="$(strip_cr "${MENDEL_SPLIT_LIMIT:-240}")"
MENDEL_DEBUG="$(strip_cr "${MENDEL_DEBUG:-1}")"
MENDEL_MAX_STEPS="$(strip_cr "${MENDEL_MAX_STEPS:-}")"
MENDEL_SKIP_CYCLE="$(strip_cr "${MENDEL_SKIP_CYCLE:-1}")"
MENDEL_SKIP_JUDGE="$(strip_cr "${MENDEL_SKIP_JUDGE:-1}")"
MENDEL_EVAL_ONLY="$(strip_cr "${MENDEL_EVAL_ONLY:-0}")"
HF_TOKEN="$(strip_cr "${HF_TOKEN:-}")"
export MENDEL_HUB_REPO="$HUB_REPO"
export MENDEL_OUT="$OUT"
export MENDEL_CONFIG="$CONFIG"
export HF_TOKEN

cd "$ROOT"
mkdir -p "$OUT" /workspace/job
exec > >(tee -a /workspace/job/run.log) 2>&1

export PYTHONUNBUFFERED=1
echo "gpu job start: $(date -u +%FT%TZ)"
nvidia-smi
if [[ -n "$HUB_REPO" && -z "$HF_TOKEN" ]]; then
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
# Keep the image CUDA torch. Newer wheels pull torch 2.16, which this driver cannot run.
CONSTRAINTS="$(mktemp)"
printf 'torch==2.4.0\ntorchvision==0.19.0\n' > "$CONSTRAINTS"
# Debug stays on the smoke-tested stack. The paper model Qwen3-VL needs transformers 4.57.
transformers_pin="transformers==4.51.3"
accelerate_pin="accelerate==1.2.1"
peft_pin="peft==0.14.0"
hub_pin="huggingface_hub==0.30.2"
tokenizers_pin=""
if [[ "${MENDEL_DEBUG}" != "1" ]]; then
  transformers_pin="transformers==4.57.1"
  accelerate_pin="accelerate==1.10.1"
  peft_pin="peft==0.18.0"
  hub_pin="huggingface_hub==0.34.4"
  tokenizers_pin="tokenizers==0.22.1"
fi
pkgs=(
  "$transformers_pin"
  "$accelerate_pin"
  "$peft_pin"
  "$hub_pin"
  "datasets==3.2.0"
)
if [[ -n "$tokenizers_pin" ]]; then
  pkgs+=("$tokenizers_pin")
fi
pkgs+=(
  "ipywidgets==8.1.5"
  "pyarrow==18.1.0"
  "numpy==1.26.4"
  "pillow==10.4.0"
  "pyyaml==6.0.2"
  "requests==2.32.3"
  "hf_xet"
)
if [[ "${MENDEL_SKIP_CYCLE}" != "1" ]]; then
  # SD3's T5 tokenizer needs sentencepiece and protobuf. The debug image does not ship them.
  pkgs+=("diffusers==0.32.2" "dreamsim==0.2.1" "sentencepiece==0.2.0" "protobuf==5.29.3")
fi
python -m pip install -c "$CONSTRAINTS" "${pkgs[@]}"
rm -f "$CONSTRAINTS"
python - <<'PY'
import torch
print("torch after install", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
if not torch.__version__.startswith("2.4"):
    raise SystemExit(f"refusing torch upgrade: {torch.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA disappeared after pip install")
PY
python - <<'PY'
import os
from mendel.config import load_config
from mendel.hub import require_training_models

cfg = load_config(os.environ.get("MENDEL_CONFIG", "configs/paper1.yaml"))
require_training_models(
    cfg,
    debug=os.environ.get("MENDEL_DEBUG", "1") == "1",
    skip_cycle=os.environ.get("MENDEL_SKIP_CYCLE", "1") == "1",
    skip_judge=os.environ.get("MENDEL_SKIP_JUDGE", "1") == "1",
)
print("model access ok", flush=True)
PY
python - <<'PY'
import os
import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

print("transformers", transformers.__version__, flush=True)
if os.environ.get("MENDEL_DEBUG", "1") != "1" and "qwen3_vl" not in CONFIG_MAPPING:
    raise SystemExit("Qwen3-VL needs transformers>=4.57.0")
PY

if [[ "${MENDEL_EVAL_ONLY}" == "1" ]]; then
  python -m mendel build-splits --config "$CONFIG" --out data/paper1/splits
  python -m mendel prepare --config "$CONFIG" --only val
  eval_args=(python -m mendel eval-val --config "$CONFIG" --out "$OUT")
  if [[ "${MENDEL_SKIP_CYCLE}" == "1" ]]; then
    eval_args+=(--skip-cycle)
  fi
  if [[ "${MENDEL_SKIP_JUDGE}" == "1" ]]; then
    eval_args+=(--skip-judge)
  fi
  "${eval_args[@]}"
else
if [[ "${MENDEL_DEBUG}" == "1" ]]; then
  python -m mendel build-splits --config "$CONFIG" --limit "$SPLIT_LIMIT" --out data/paper1/splits
  python -m mendel prepare-pilot --config "$CONFIG"
else
  python -m mendel build-splits --config "$CONFIG" --out data/paper1/splits
  python -m mendel prepare --config "$CONFIG"
fi

train_args=(python -m mendel train --config "$CONFIG" --out "$OUT")
if [[ "${MENDEL_DEBUG}" == "1" ]]; then
  train_args+=(--debug)
fi
if [[ -n "${MENDEL_MAX_STEPS}" ]]; then
  train_args+=(--max-steps "$MENDEL_MAX_STEPS")
fi
if [[ "${MENDEL_SKIP_CYCLE}" == "1" ]]; then
  train_args+=(--skip-cycle)
fi
if [[ "${MENDEL_SKIP_JUDGE}" == "1" ]]; then
  train_args+=(--skip-judge)
fi
if [[ -n "$HUB_REPO" ]]; then
  train_args+=(--push-to-hub "$HUB_REPO")
fi

"${train_args[@]}"
fi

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
for name in ("start", "last", "final"):
    folder = out / name
    if folder.is_dir():
        api.upload_folder(
            folder_path=str(folder),
            path_in_repo=f"run/{name}",
            repo_id=repo,
        )
print(f"uploaded run files to {repo}")
PY
fi

echo "gpu job done: $(date -u +%FT%TZ)"
touch /workspace/job/DONE

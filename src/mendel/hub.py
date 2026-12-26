from __future__ import annotations

from typing import Any


def require_hub_file(repo_id: str, filename: str) -> None:
    """Fail before a GPU job if a required Hugging Face file cannot be downloaded."""
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception as exc:
        raise RuntimeError(
            f"cannot download {filename} from {repo_id}. "
            f"If this is a gated model, accept access at https://huggingface.co/{repo_id} "
            f"with the same Hugging Face account used for this job. Original error: {exc}"
        ) from exc


def require_training_models(
    cfg: dict[str, Any],
    *,
    debug: bool,
    skip_cycle: bool,
    skip_judge: bool,
) -> None:
    policy = str(cfg["debug_policy_model"] if debug else cfg["policy_model"])
    require_hub_file(policy, "config.json")
    if not skip_judge:
        require_hub_file(str(cfg["judge_model"]), "config.json")
    if not skip_cycle:
        require_hub_file(str(cfg["text_to_image_model"]), "model_index.json")

from __future__ import annotations

from mendel.baseline import require_train_stack


def train_paper1() -> None:
    """Paper 1 GRPO entry point. Full training runs on a GPU node."""
    require_train_stack()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Paper 1 GRPO needs a CUDA GPU for rollouts, CycleCap reconstruction, and judge scoring."
        )
    raise NotImplementedError(
        "GPU training loop is the next Paper 1 implementation step after the pilot manifests exist."
    )

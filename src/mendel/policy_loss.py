from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def weighted_reward(
    english: float,
    cycle: float,
    precision: float,
    weights: dict[str, float],
) -> float:
    return (
        float(weights["english"]) * float(english)
        + float(weights["cycle"]) * float(cycle)
        + float(weights["precision"]) * float(precision)
    )


def grpo_clip_loss(
    new_logprobs: Sequence[float],
    old_logprobs: Sequence[float],
    advantages: Sequence[float],
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.0,
    ref_logprobs: Sequence[float] | None = None,
) -> dict[str, float]:
    """Clipped GRPO objective for one group of sampled descriptions.

    The model is trained to raise the probability of descriptions with positive
    advantage and lower the probability of descriptions with negative advantage.
    Clipping stops one update from moving too far. Optional KL keeps the policy
    near the frozen reference model.
    """
    new = np.asarray(new_logprobs, dtype=np.float64)
    old = np.asarray(old_logprobs, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    if not (new.shape == old.shape == adv.shape):
        raise ValueError("logprobs and advantages must have the same group size")
    if new.size == 0:
        raise ValueError("group is empty")

    ratio = np.exp(new - old)
    unclipped = ratio * adv
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_loss = float(-np.minimum(unclipped, clipped).mean())

    kl = 0.0
    if kl_beta and ref_logprobs is not None:
        ref = np.asarray(ref_logprobs, dtype=np.float64)
        if ref.shape != new.shape:
            raise ValueError("reference logprobs must match the group size")
        kl = float(np.mean(new - ref))

    total = policy_loss + float(kl_beta) * kl
    return {
        "loss": total,
        "policy_loss": policy_loss,
        "kl": kl,
        "mean_ratio": float(ratio.mean()),
        "mean_advantage": float(adv.mean()),
    }

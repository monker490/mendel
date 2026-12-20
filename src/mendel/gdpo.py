from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _normalize(values: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    std = float(values.std())
    if std < eps:
        return np.zeros_like(values)
    return (values - values.mean()) / (std + eps)


def decoupled_advantages(
    reward_table: Mapping[str, Sequence[float]],
    weights: Mapping[str, float],
) -> np.ndarray:
    """Normalize each reward inside the group, then take the weighted sum."""
    names = list(weights)
    if not names:
        raise ValueError("weights must name at least one reward")
    length = len(reward_table[names[0]])
    advantages = np.zeros(length, dtype=np.float64)
    for name in names:
        values = np.asarray(reward_table[name], dtype=np.float64)
        if values.shape != (length,):
            raise ValueError(f"reward {name} has the wrong group size")
        advantages += float(weights[name]) * _normalize(values)
    return advantages


def vanilla_advantages(
    reward_table: Mapping[str, Sequence[float]],
    weights: Mapping[str, float],
) -> np.ndarray:
    names = list(weights)
    length = len(reward_table[names[0]])
    summed = np.zeros(length, dtype=np.float64)
    for name in names:
        summed += float(weights[name]) * np.asarray(reward_table[name], dtype=np.float64)
    return _normalize(summed)

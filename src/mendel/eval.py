from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def retrieval_rank(
    caption_embedding: np.ndarray,
    image_embeddings: np.ndarray,
    target_index: int,
) -> int:
    """Return 1-based rank of the source image for a caption embedding."""
    caption = caption_embedding / (np.linalg.norm(caption_embedding) + 1e-8)
    images = image_embeddings / (
        np.linalg.norm(image_embeddings, axis=1, keepdims=True) + 1e-8
    )
    scores = images @ caption
    order = np.argsort(-scores)
    return int(np.where(order == target_index)[0][0]) + 1


def mean_reciprocal_rank(ranks: Sequence[int]) -> float:
    if not ranks:
        return 0.0
    return float(np.mean([1.0 / rank for rank in ranks]))

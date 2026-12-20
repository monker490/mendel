import numpy as np

from mendel.eval import mean_reciprocal_rank, retrieval_rank


def test_retrieval_rank_prefers_matching_image() -> None:
    caption = np.array([1.0, 0.0, 0.0])
    images = np.array(
        [
            [0.1, 0.9, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 0.2, 0.8],
        ]
    )
    assert retrieval_rank(caption, images, target_index=1) == 1
    assert mean_reciprocal_rank([1, 2]) == 0.75

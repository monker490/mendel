import numpy as np

from mendel.gdpo import decoupled_advantages, vanilla_advantages


def test_decoupled_advantages_keep_tradeoffs() -> None:
    weights = {"english": 0.5, "cycle": 0.5}
    # Two rollouts can share the same summed reward and still differ by tradeoff.
    table = {
        "english": [0.9, 0.3, 0.5],
        "cycle": [0.2, 0.8, 0.5],
    }
    vanilla = vanilla_advantages(table, weights)
    decoupled = decoupled_advantages(table, weights)
    assert np.isclose(vanilla[0], vanilla[1])
    assert not np.isclose(decoupled[0], decoupled[1])


def test_zero_variance_group_gives_zero_advantage() -> None:
    table = {"english": [0.7, 0.7, 0.7], "cycle": [0.2, 0.2, 0.2]}
    advantages = decoupled_advantages(table, {"english": 0.3, "cycle": 0.7})
    assert np.allclose(advantages, 0.0)

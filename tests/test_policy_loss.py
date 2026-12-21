from mendel.policy_loss import grpo_clip_loss, weighted_reward


def test_positive_advantage_and_higher_new_logprob_lowers_loss_signal() -> None:
    # Same old policy, one sample became more likely and has positive advantage.
    improved = grpo_clip_loss(
        new_logprobs=[-0.2, -1.0],
        old_logprobs=[-0.5, -1.0],
        advantages=[1.0, -1.0],
        clip_eps=0.2,
    )
    worse = grpo_clip_loss(
        new_logprobs=[-0.8, -1.0],
        old_logprobs=[-0.5, -1.0],
        advantages=[1.0, -1.0],
        clip_eps=0.2,
    )
    assert improved["loss"] < worse["loss"]


def test_clipping_limits_ratio() -> None:
    stats = grpo_clip_loss(
        new_logprobs=[2.0],
        old_logprobs=[0.0],
        advantages=[1.0],
        clip_eps=0.2,
    )
    assert stats["mean_ratio"] > 1.2
    assert stats["policy_loss"] == -1.2


def test_weighted_reward_uses_paper_weights() -> None:
    score = weighted_reward(1.0, 0.5, 0.0, {"english": 0.3, "cycle": 0.4, "precision": 0.3})
    assert abs(score - 0.5) < 1e-9

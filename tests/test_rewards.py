from mendel.rewards import RewardConfig, score_group


GOOD = "A bronze vessel stands on a wooden shelf. The rim is worn and the body is dark green."
BETTER = (
    "A dark green bronze vessel stands on a wooden shelf. "
    "The rim is chipped, and two handles rise above the body."
)
BAD = "vessel vessel vessel vessel vessel vessel vessel vessel"


def test_english_gate_zeros_visual_rewards() -> None:
    scored, _ = score_group(
        image="unused",
        captions=[BAD, GOOD, BETTER],
        cycle_fn=lambda image, text: 0.9,
        precision_fn=lambda image, text: 0.8,
    )
    assert scored[0].gated is True
    assert scored[0].cycle == 0.0
    assert scored[0].precision == 0.0
    assert scored[1].gated is False
    assert scored[1].cycle == 0.9


def test_mixed_script_cannot_keep_a_lenient_english_score() -> None:
    mixed = (
        "A dark green bronze vessel stands on a wooden shelf. "
        "The rim is chipped, and two handles rise above the body 神话."
    )
    scored, _ = score_group(
        image="unused",
        captions=[mixed, GOOD, BETTER],
        english_fn=lambda text: 0.99,
        cycle_fn=lambda image, text: 0.9,
        precision_fn=lambda image, text: 0.8,
    )
    assert scored[0].english == 0.0
    assert scored[0].gated is True
    assert scored[0].cycle == 0.0


def test_better_cycle_score_gets_higher_advantage() -> None:
    scored, advantages = score_group(
        image="unused",
        captions=[GOOD, BETTER, GOOD],
        config=RewardConfig(english_gate=0.4),
        cycle_fn=lambda image, text: 0.2 if text == GOOD else 0.8,
        precision_fn=lambda image, text: 0.5,
    )
    assert advantages[1] > advantages[0]
    assert scored[1].cycle == 0.8


def test_short_but_usable_caption_is_not_length_gated() -> None:
    long = (
        "A dark green bronze vessel stands on a wooden shelf. "
        "The rim is chipped, and two handles rise above the body. "
        "The surface has a dull patina and a small dent near the base."
    )
    short = "A dark green bronze vessel stands on a wooden shelf with a chipped rim."
    scored, _ = score_group(
        image="unused",
        captions=[short, long, long, long, long, long, long, long],
        config=RewardConfig(length_ratio_low=0.35, english_gate=0.4),
        cycle_fn=lambda image, text: 0.5,
        precision_fn=lambda image, text: 0.5,
    )
    assert scored[0].gated is False
    assert scored[0].length_masked is False

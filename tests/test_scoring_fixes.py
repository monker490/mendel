import inspect

from mendel.cycle import dropped_named_details, score_cycle_text, sd3_visible_text
from mendel.generate import greedy_generation_kwargs
from mendel.judge import (
    JUDGE_MAX_NEW_TOKENS,
    judge_with_retries,
    linguistic_score,
    parse_judge_payload,
    precision_score,
)
from mendel.train import PolicyTrainer


APPLE_PREFIX = (
    "The image is a black-and-white photograph of an object that resembles an apple. "
    "The object has a smooth, rounded shape with a slightly concave top and a flat bottom. "
    "There is a small hole in the center of the top surface, which appears to be a natural "
    "feature or a mark made by a tool. The object has a shiny, reflective surface, suggesting "
    "it might be made of metal or another polished material. The background is plain and white, "
    "which contrasts sharply with the object, making it stand out clearly."
)
CAPTION_45 = APPLE_PREFIX + ' There are some markings on the object, including the number "45" prominently displayed near the top center.'
CAPTION_456 = APPLE_PREFIX + ' There are some markings on the object, including the number "456" prominently displayed near the top center.'


def test_greedy_decode_passes_do_sample_false() -> None:
    kwargs = greedy_generation_kwargs(max_new_tokens=220)
    assert kwargs["do_sample"] is False
    source = inspect.getsource(PolicyTrainer.greedy_caption)
    assert "greedy_generation_kwargs" in source
    assert "do_sample=True" not in source


def test_truncated_tail_does_not_receive_cycle_credit_for_dropped_marking() -> None:
    visible = sd3_visible_text(CAPTION_45)
    assert "45" not in visible
    assert dropped_named_details(CAPTION_45, visible) == ["45"]
    raw_cycle = 0.53
    scored, recorded = score_cycle_text(CAPTION_45, raw_cycle, visible)
    assert recorded == visible
    assert scored < raw_cycle
    assert scored == 0.0


def test_precision_cannot_stay_one_for_contradictory_unverified_markings() -> None:
    verified_generic = {
        "atomic_assertions": [
            {"text": "an object that resembles an apple", "is_verified": True},
            {"text": "plain white background", "is_verified": True},
        ],
        "clarity_score": 8,
        "fluency_score": 8,
        "coherency_score": 8,
        "parse_ok": True,
    }
    marked_45 = {
        **verified_generic,
        "atomic_assertions": verified_generic["atomic_assertions"]
        + [{"text": 'the number "45"', "is_verified": False}],
    }
    marked_456 = {
        **verified_generic,
        "atomic_assertions": verified_generic["atomic_assertions"]
        + [{"text": 'the number "456"', "is_verified": False}],
    }
    omitted_45 = dict(verified_generic)
    assert precision_score(marked_45, caption=CAPTION_45) < 1.0
    assert precision_score(marked_456, caption=CAPTION_456) < 1.0
    assert precision_score(omitted_45, caption=CAPTION_45) < 1.0
    assert precision_score(verified_generic) == 1.0


def test_judge_parse_failure_is_retried_or_recorded() -> None:
    good = """
    {
      "atomic_assertions": [{"text": "a bronze vessel", "is_verified": true}],
      "clarity_score": 8,
      "fluency_score": 8,
      "coherency_score": 8
    }
    """
    truncated = '{"atomic_assertions": [{"text": "a long museum caption"'
    attempts = {"n": 0}

    def recovers() -> str:
        attempts["n"] += 1
        return truncated if attempts["n"] == 1 else good

    recovered = judge_with_retries(recovers)
    assert recovered["parse_ok"] is True
    assert recovered["parse_attempts"] == 2
    assert linguistic_score(recovered) == 0.8

    failed = judge_with_retries(lambda: truncated)
    assert failed["parse_ok"] is False
    assert failed["parse_error"]
    assert failed["raw_payload"] == truncated
    assert linguistic_score(failed) != 0.1
    assert linguistic_score(failed) == 0.0
    silent = parse_judge_payload(truncated)
    assert silent["parse_ok"] is False
    assert "clarity_score" not in silent
    assert JUDGE_MAX_NEW_TOKENS > 400

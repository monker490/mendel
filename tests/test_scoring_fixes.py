import inspect

from mendel.claims import detail_in_text, named_details
from mendel.cycle import dropped_named_details, score_cycle_text, sd3_visible_text
from mendel.generate import greedy_generation_kwargs
from mendel.judge import (
    JUDGE_MAX_NEW_TOKENS,
    judge_with_retries,
    linguistic_score,
    parse_judge_payload,
    precision_score,
)
from mendel.rewards import ScoredCaption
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


def test_apostrophes_are_not_quoted_named_details() -> None:
    caption = (
        "The chair's luxurious appearance is clear. "
        "The legs add to the chair's classic and refined aesthetic."
    )
    assert named_details(caption) == []
    scored, _ = score_cycle_text(caption, 0.62)
    assert scored == 0.62


def test_century_numbers_are_not_named_details_but_quoted_markings_are() -> None:
    century = (
        "The chair has a classic look, possibly the 18th or 19th century, "
        "and the teapot is possibly from the 19th century."
    )
    assert named_details(century) == []
    scored, _ = score_cycle_text(century, 0.54)
    assert scored == 0.54
    assert named_details(CAPTION_45) == ["45"]
    assert named_details(CAPTION_456) == ["456"]
    visible = sd3_visible_text(CAPTION_45)
    scored_marked, _ = score_cycle_text(CAPTION_45, 0.53, visible)
    assert scored_marked == 0.0


def test_gated_caption_does_not_keep_previous_cycle_prompt() -> None:
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.cycle_fn = type(
        "Cycle",
        (),
        {
            "cycle_prompts": {"previous teapot caption": "previous teapot prompt"},
            "last_cycle_prompt": "previous teapot prompt",
        },
    )()
    trainer.judge = None
    trainer.skip_judge = True
    gated = ScoredCaption(
        text="The image shows an armchair with a rich, ornate design.",
        english=0.4,
        cycle=0.0,
        precision=0.0,
        gated=True,
        length_masked=False,
    )
    trainer._attach_score_details(image=None, scored=[gated])
    assert gated.cycle_prompt == ""
    assert gated.cycle_prompt != "previous teapot prompt"


def test_clip_spaced_digits_still_count_as_the_named_marking() -> None:
    assert detail_in_text("45", "the number 4 5 is visible")
    assert not detail_in_text("45", "the number 4 56 is visible")
    caption = 'A short caption with the number "45" on the rim.'
    visible = 'a short caption with the number 4 5 on the rim.'
    assert dropped_named_details(caption, visible) == []
    scored, _ = score_cycle_text(caption, 0.61, visible)
    assert scored == 0.61


class _SpacedClipTokenizer:
    def __call__(
        self,
        text: str,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, list[str]]:
        pieces = list(text)
        if truncation and max_length is not None:
            pieces = pieces[: int(max_length)]
        return {"input_ids": pieces}

    def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:
        return " ".join(ids)


class _PlainTokenizer:
    def __call__(
        self,
        text: str,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, list[str]]:
        pieces = text.split()
        if truncation and max_length is not None:
            pieces = pieces[: int(max_length)]
        return {"input_ids": pieces}

    def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:
        return " ".join(ids)


def test_clip_truncation_wins_even_when_decoded_text_is_longer() -> None:
    caption = CAPTION_45
    visible = sd3_visible_text(
        caption,
        clip_tokenizer=_SpacedClipTokenizer(),
        t5_tokenizer=_PlainTokenizer(),
    )
    assert "45" not in visible.replace(" ", "")
    assert visible != caption
    scored, recorded = score_cycle_text(caption, 0.53, visible)
    assert recorded == visible
    assert scored == 0.0


def test_judge_json_missing_scores_is_a_recorded_parse_failure() -> None:
    parsed = parse_judge_payload('{"atomic_assertions": []}')
    assert parsed["parse_ok"] is False
    assert parsed["parse_error"]
    assert linguistic_score(parsed) == 0.0
    assert linguistic_score(parsed) != 0.1

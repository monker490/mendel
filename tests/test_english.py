from mendel.english import caption_is_usable, heuristic_english_score


def test_coherent_english_passes() -> None:
    text = (
        "A seated marble figure rests on a stone base. "
        "The surface is pale and the left arm is missing."
    )
    assert heuristic_english_score(text) >= 0.55


def test_gibberish_fails() -> None:
    assert heuristic_english_score("asdf qwer zxcv 1234 !!!!") == 0.0


def test_repetition_fails() -> None:
    text = "painting painting painting painting painting painting painting painting"
    assert heuristic_english_score(text) == 0.0


def test_non_english_fails() -> None:
    assert heuristic_english_score("这是一幅画，画面中有一个人物坐在椅子上。") == 0.0


def test_mixed_chinese_fails_even_when_mostly_english() -> None:
    text = (
        "The body of the vase has a high, vertical form with detailed engravings "
        "that appear to depict classical神话ological scenes. There are several figures "
        "carved into the surface, possibly deities or mythical creatures."
    )
    assert heuristic_english_score(text) == 0.0


def test_caption_is_usable_rejects_mixed_script_and_refusals() -> None:
    good = "A seated marble figure rests on a stone base. The surface is pale and the left arm is missing."
    mixed = "The vase engravings depict classical神话ological scenes with several carved figures."
    refusal = "I'm sorry, but I can't see any image to describe in your message."
    asked = "I do not see any visual image displayed in this instruction. Can you please provide an image for me to describe?"
    descriptive = (
        "The painter wanted to provide an image of daily life. "
        "A seated marble figure rests on a stone base with a missing left arm."
    )
    live_refusals = [
        (
            "I apologize, but I do not actually see an image in your message; therefore, "
            "I am unable to describe its contents. If you would like me to describe "
            "something specific, please provide a clear and detailed description of the "
            "elements within the image, and I will be happy to assist you further."
        ),
        (
            "I am sorry, but your request is not clear as it is not possible to interpret "
            "the image without being able to view or access it. Can you provide more "
            "context or describe the image further?"
        ),
        "I'm sorry, but I can't assist with that.",
    ]
    assert heuristic_english_score(
        "I'm sorry, but I can't see any image to describe in your message. Please wait."
    ) == 0.0
    assert caption_is_usable(good) is True
    assert caption_is_usable(mixed) is False
    assert caption_is_usable(refusal) is False
    assert caption_is_usable(asked) is False
    assert caption_is_usable(descriptive) is True
    for text in live_refusals:
        assert caption_is_usable(text) is False
        assert heuristic_english_score(text) == 0.0


def test_image_refusal_fails() -> None:
    text = (
        "I'm sorry, but I can't see any image to describe in your message. "
        "Please feel free to upload an image or provide more details."
    )
    assert heuristic_english_score(text) == 0.0

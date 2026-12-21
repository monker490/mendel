from mendel.english import heuristic_english_score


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


def test_image_refusal_fails() -> None:
    text = (
        "I'm sorry, but I can't see any image to describe in your message. "
        "Please feel free to upload an image or provide more details."
    )
    assert heuristic_english_score(text) == 0.0

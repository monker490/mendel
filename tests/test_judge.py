from PIL import Image

from mendel.judge import image_cache_key, linguistic_score, parse_judge_json, precision_score


def test_judge_scores() -> None:
    parsed = parse_judge_json(
        """
        {
          "atomic_assertions": [
            {"text": "a bronze vessel", "is_verified": true},
            {"text": "inviting the viewer", "is_verified": false}
          ],
          "clarity_score": 8,
          "fluency_score": 7,
          "coherency_score": 9
        }
        """
    )
    assert precision_score(parsed) == 0.5
    assert linguistic_score(parsed) == 0.8


def test_image_cache_key_is_stable_for_equal_images() -> None:
    left = Image.new("RGB", (4, 4), color=(12, 34, 56))
    right = Image.new("RGB", (4, 4), color=(12, 34, 56))
    other = Image.new("RGB", (4, 4), color=(1, 2, 3))
    assert image_cache_key(left) == image_cache_key(right)
    assert image_cache_key(left) != image_cache_key(other)

from mendel.judge import linguistic_score, parse_judge_json, precision_score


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

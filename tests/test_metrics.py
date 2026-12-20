from mendel.metrics import score_caption_row, summarize_scores


def test_evaluate_summary_counts_english_passes() -> None:
    rows = [
        score_caption_row(
            {
                "object_id": 1,
                "caption": "A pale marble figure stands on a stone base. The left arm is missing.",
            },
            english_gate=0.55,
            min_words=8,
            max_words=220,
        ),
        score_caption_row(
            {"object_id": 2, "caption": "figure figure figure figure figure figure figure figure"},
            english_gate=0.55,
            min_words=8,
            max_words=220,
        ),
    ]
    summary = summarize_scores(rows)
    assert summary["n"] == 2
    assert summary["english_pass_rate"] == 0.5
    assert rows[0]["english_pass"] is True
    assert rows[1]["english_pass"] is False

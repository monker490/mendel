from mendel.train import summarize_eval_rows


def test_summarize_eval_rows_averages_reward_parts() -> None:
    rows = [
        {"reward": 0.8, "english": 0.9, "cycle": 0.7, "precision": 0.6, "gated": False},
        {"reward": 0.2, "english": 0.1, "cycle": 0.0, "precision": 0.0, "gated": True},
    ]
    summary = summarize_eval_rows(rows)
    assert summary["n_scored"] == 2
    assert summary["val_reward"] == 0.5
    assert summary["val_english_pass"] == 0.5
    assert summary["val_english"] == 0.5
    assert summary["val_cycle"] == 0.35
    assert summary["val_precision"] == 0.3

from mendel.loop import run_training_loop
from mendel.stopping import EarlyStopping


def test_training_loop_stops_on_patience() -> None:
    records = [{"object_id": 1, "image_path": "a.jpg", "prompt": "Describe what you see."}]
    val = [{"object_id": 2, "image_path": "b.jpg", "prompt": "Describe what you see."}]
    updates = []

    def sample_fn(record):
        return ["A dark bronze vessel stands on a wooden shelf."]

    def score_fn(record, captions):
        return captions, [0.0], 0.4

    def update_fn(record, captions, advantages):
        updates.append(record["object_id"])
        return {"loss": 0.1}

    def eval_fn(val_records):
        return {"val_reward": 0.4, "val_english_pass": 0.9}

    result = run_training_loop(
        records,
        val,
        sample_fn=sample_fn,
        score_fn=score_fn,
        update_fn=update_fn,
        eval_fn=eval_fn,
        stopper=EarlyStopping(patience=2, min_delta=0.01, english_floor=0.5, max_steps=10),
        max_steps=10,
        eval_every=2,
    )
    assert result["stop_reason"] == "no_val_improvement"
    assert result["steps"] == 6
    assert len(updates) == 6
    assert result["history"][0]["seconds"] >= 0

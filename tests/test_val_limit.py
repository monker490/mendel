from mendel.train import select_val_records


def test_debug_run_caps_validation_at_four() -> None:
    records = [{"object_id": index} for index in range(10)]
    kept = select_val_records(records, debug=True, val_limit=4)
    assert [row["object_id"] for row in kept] == [0, 1, 2, 3]


def test_full_run_keeps_the_complete_validation_split() -> None:
    records = [{"object_id": index} for index in range(10)]
    kept = select_val_records(records, debug=False, val_limit=4)
    assert kept == records
    assert len(kept) == 10

from mendel.splits import build_split_records


def test_split_drops_labels_and_duplicate_images() -> None:
    rows = [
        {
            "objectID": 1,
            "primaryImage": "https://images.example/a.jpg",
            "title": "Secret Title",
            "artistDisplayName": "Secret Artist",
        },
        {
            "objectID": 2,
            "primaryImage": "https://images.example/a.jpg",
            "title": "Another Title",
        },
        {
            "objectID": 3,
            "primaryImage": "https://images.example/b.jpg",
            "title": "Third Title",
        },
        {"objectID": 4, "primaryImage": ""},
    ]
    splits = build_split_records(
        rows,
        seed=17,
        train=0.9,
        val=0.05,
        prompt="Describe what you see.",
    )
    records = splits["train"] + splits["val"] + splits["test"]
    assert len(records) == 2
    for record in records:
        assert set(record) == {"object_id", "image_url", "prompt"}
        assert "title" not in record
        assert record["prompt"] == "Describe what you see."

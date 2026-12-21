from mendel.hub import require_hub_file, require_training_models


def test_require_hub_file_explains_gated_access(monkeypatch) -> None:
    def boom(**kwargs):
        raise RuntimeError("403 gated")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", boom)
    try:
        require_hub_file("stabilityai/stable-diffusion-3-medium-diffusers", "model_index.json")
    except RuntimeError as exc:
        text = str(exc)
        assert "stable-diffusion-3-medium-diffusers" in text
        assert "accept access" in text
    else:
        raise AssertionError("expected gated download to fail")


def test_require_training_models_skips_cycle_and_judge(monkeypatch) -> None:
    seen: list[tuple[str, str]] = []

    def fake_download(*, repo_id: str, filename: str) -> str:
        seen.append((repo_id, filename))
        return filename

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    require_training_models(
        {
            "debug_policy_model": "debug-policy",
            "policy_model": "paper-policy",
            "judge_model": "judge",
            "text_to_image_model": "sd3",
        },
        debug=True,
        skip_cycle=True,
        skip_judge=True,
    )
    assert seen == [("debug-policy", "config.json")]

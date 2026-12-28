from pathlib import Path

from mendel.hub import require_hub_file, require_training_models
from mendel.train import upload_run_to_hub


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


def test_require_training_models_checks_judge_and_cycle(monkeypatch) -> None:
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
        skip_cycle=False,
        skip_judge=False,
    )
    assert seen == [
        ("debug-policy", "config.json"),
        ("judge", "config.json"),
        ("sd3", "model_index.json"),
    ]


def test_upload_run_to_hub_uploads_checkpoint_backups(monkeypatch, tmp_path: Path) -> None:
    uploaded: list[tuple[str, str]] = []

    class FakeApi:
        def create_repo(self, repo_id, exist_ok=True, private=True) -> None:
            uploaded.append(("repo", repo_id))

        def upload_folder(self, folder_path, repo_id, path_in_repo=None) -> None:
            uploaded.append((path_in_repo or ".", Path(folder_path).name))

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id) -> None:
            uploaded.append((path_in_repo, Path(path_or_fileobj).name))

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    for name in ("best", "start", "last", "final"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    summary = {"steps": 8}
    upload_run_to_hub(tmp_path, "aryslansid/mendel-paper1", summary)
    assert summary["hub_repo"] == "aryslansid/mendel-paper1"
    assert ("repo", "aryslansid/mendel-paper1") in uploaded
    assert (".", "best") in uploaded
    assert ("run/metrics.jsonl", "metrics.jsonl") in uploaded
    assert ("run/summary.json", "summary.json") in uploaded
    assert ("run/start", "start") in uploaded
    assert ("run/last", "last") in uploaded
    assert ("run/final", "final") in uploaded

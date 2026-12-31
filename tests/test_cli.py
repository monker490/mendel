from pathlib import Path

from mendel.cli import prepare, prepare_pilot, vast_train


def _capture_vast_train(monkeypatch):
    seen: dict[str, object] = {}

    def fake_run(args):
        seen["skip_cycle"] = bool(args.skip_cycle)
        seen["skip_judge"] = bool(args.skip_judge)
        seen["debug"] = bool(args.debug)
        seen["max_steps"] = args.max_steps
        seen["paper"] = bool(args.paper)
        return seen

    monkeypatch.setattr("mendel.cli.run_vast_train", fake_run)
    return seen


def test_vast_train_defaults_skip_cycle_and_judge(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8"])
    assert seen["skip_cycle"] is True
    assert seen["skip_judge"] is True
    assert seen["debug"] is True
    assert seen["max_steps"] == 8


def test_vast_train_cycle_keeps_judge_skipped(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8", "--cycle", "--skip-judge"])
    assert seen["skip_cycle"] is False
    assert seen["skip_judge"] is True
    assert seen["debug"] is True


def test_vast_train_cycle_alone_keeps_judge_skipped(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8", "--cycle"])
    assert seen["skip_cycle"] is False
    assert seen["skip_judge"] is True
    assert seen["debug"] is True


def test_vast_train_full_reward_enables_cycle_and_judge(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8", "--full-reward"])
    assert seen["skip_cycle"] is False
    assert seen["skip_judge"] is False
    assert seen["debug"] is True


def test_vast_train_omitting_debug_keeps_debug_default(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--full-reward", "--ref", "main"])
    assert seen["debug"] is True
    assert seen["max_steps"] == 8
    assert seen["paper"] is False


def test_vast_train_paper_sets_remote_debug_off(monkeypatch) -> None:
    from types import SimpleNamespace

    from mendel.vast_job import remote_env_file

    seen = _capture_vast_train(monkeypatch)
    vast_train(["--paper", "--full-reward", "--ref", "main"])
    assert seen["debug"] is False
    monkeypatch.setattr("mendel.vast_job.hf_token", lambda: "hf_test_token")
    text = remote_env_file(
        SimpleNamespace(
            hub_repo="aryslansid/mendel-paper1",
            debug=False,
            max_steps=None,
            skip_cycle=False,
            skip_judge=False,
            config="configs/paper1.yaml",
        )
    )
    assert "export MENDEL_DEBUG=0\n" in text
    assert "export MENDEL_MAX_STEPS=''\n" in text


def test_vast_train_paper_selects_full_run_defaults(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--paper", "--full-reward", "--ref", "main"])
    assert seen["debug"] is False
    assert seen["paper"] is True
    assert seen["max_steps"] is None
    assert seen["skip_cycle"] is False
    assert seen["skip_judge"] is False


def test_vast_train_paper_without_full_reward_keeps_cycle_and_judge_off(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--paper"])
    assert seen["debug"] is False
    assert seen["skip_cycle"] is True
    assert seen["skip_judge"] is True
    assert seen["max_steps"] is None


def test_prepare_downloads_every_split_row(monkeypatch, tmp_path: Path) -> None:
    seen: dict[str, int | None] = {}

    def fake_prepare(split_path, image_dir, out_path, limit=None):
        seen[Path(split_path).stem] = limit
        return [{"object_id": 1}]

    monkeypatch.setattr("mendel.cli.prepare_split_file", fake_prepare)
    monkeypatch.setattr("mendel.cli.load_config", lambda _path: {"pilot": {"download_train": 16, "download_val": 4, "download_test": 8}})
    prepare(["--splits", str(tmp_path), "--images", str(tmp_path / "images"), "--out", str(tmp_path / "manifests")])
    assert seen == {"train": None, "val": None, "test": None}


def test_vast_train_eval_only_uses_paper_full_reward(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)

    def fake_run(args):
        seen["skip_cycle"] = bool(args.skip_cycle)
        seen["skip_judge"] = bool(args.skip_judge)
        seen["debug"] = bool(args.debug)
        seen["max_steps"] = args.max_steps
        seen["paper"] = bool(args.paper)
        seen["eval_only"] = bool(args.eval_only)
        return seen

    monkeypatch.setattr("mendel.cli.run_vast_train", fake_run)
    vast_train(["--eval-only", "--ref", "main"])
    assert seen["eval_only"] is True
    assert seen["paper"] is True
    assert seen["debug"] is False
    assert seen["skip_cycle"] is False
    assert seen["skip_judge"] is False


def test_prepare_only_val_skips_train_and_test(monkeypatch, tmp_path: Path) -> None:
    seen: dict[str, int | None] = {}

    def fake_prepare(split_path, image_dir, out_path, limit=None):
        seen[Path(split_path).stem] = limit
        return [{"object_id": 1}]

    monkeypatch.setattr("mendel.cli.prepare_split_file", fake_prepare)
    monkeypatch.setattr("mendel.cli.load_config", lambda _path: {})
    prepare(
        [
            "--splits",
            str(tmp_path),
            "--images",
            str(tmp_path / "images"),
            "--out",
            str(tmp_path / "manifests"),
            "--only",
            "val",
        ]
    )
    assert seen == {"val": None}


def test_prepare_pilot_keeps_download_caps(monkeypatch, tmp_path: Path) -> None:
    seen: dict[str, int | None] = {}

    def fake_prepare(split_path, image_dir, out_path, limit=None):
        seen[Path(split_path).stem] = limit
        return [{"object_id": 1}]

    monkeypatch.setattr("mendel.cli.prepare_split_file", fake_prepare)
    monkeypatch.setattr("mendel.cli.load_config", lambda _path: {"pilot": {"download_train": 16, "download_val": 4, "download_test": 8}})
    prepare_pilot(["--splits", str(tmp_path), "--images", str(tmp_path / "images"), "--out", str(tmp_path / "manifests")])
    assert seen == {"train": 16, "val": 4, "test": 8}

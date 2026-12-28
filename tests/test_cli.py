from mendel.cli import vast_train


def _capture_vast_train(monkeypatch):
    seen: dict[str, bool] = {}

    def fake_run(args):
        seen["skip_cycle"] = bool(args.skip_cycle)
        seen["skip_judge"] = bool(args.skip_judge)
        seen["debug"] = bool(args.debug)
        return seen

    monkeypatch.setattr("mendel.cli.run_vast_train", fake_run)
    return seen


def test_vast_train_defaults_skip_cycle_and_judge(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8"])
    assert seen == {"skip_cycle": True, "skip_judge": True, "debug": True}


def test_vast_train_cycle_keeps_judge_skipped(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8", "--cycle", "--skip-judge"])
    assert seen == {"skip_cycle": False, "skip_judge": True, "debug": True}


def test_vast_train_cycle_alone_keeps_judge_skipped(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8", "--cycle"])
    assert seen == {"skip_cycle": False, "skip_judge": True, "debug": True}


def test_vast_train_full_reward_enables_cycle_and_judge(monkeypatch) -> None:
    seen = _capture_vast_train(monkeypatch)
    vast_train(["--debug", "--max-steps", "8", "--full-reward"])
    assert seen == {"skip_cycle": False, "skip_judge": False, "debug": True}

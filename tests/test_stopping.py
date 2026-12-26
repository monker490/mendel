from mendel.stopping import EarlyStopping


def test_stops_when_validation_reward_stalls() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.01, english_floor=0.5, max_steps=20)
    first = stopper.update(step=4, val_reward=0.40, val_english_pass=0.9)
    second = stopper.update(step=8, val_reward=0.401, val_english_pass=0.9)
    third = stopper.update(step=12, val_reward=0.402, val_english_pass=0.9)
    assert first.stop is False
    assert second.stop is False
    assert third.stop is True
    assert third.reason == "no_val_improvement"


def test_stops_on_english_collapse() -> None:
    stopper = EarlyStopping(patience=3, english_floor=0.5)
    decision = stopper.update(step=4, val_reward=0.8, val_english_pass=0.2)
    assert decision.stop is True
    assert decision.reason == "english_collapse"


def test_start_score_is_the_initial_best() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.01, english_floor=0.5, max_steps=20)
    stopper.seed(step=0, val_reward=0.40)
    worse = stopper.update(step=4, val_reward=0.30, val_english_pass=0.9)
    stalled = stopper.update(step=8, val_reward=0.31, val_english_pass=0.9)
    assert worse.stop is False
    assert worse.best_metric == 0.40
    assert stalled.stop is True
    assert stalled.reason == "no_val_improvement"
    assert stopper.best_step == 0


def test_tied_validation_score_does_not_become_a_new_best() -> None:
    stopper = EarlyStopping(patience=3, min_delta=0.005, english_floor=0.5, max_steps=8)
    stopper.seed(step=0, val_reward=0.40)
    tied = stopper.update(step=4, val_reward=0.40, val_english_pass=0.9)
    assert tied.best_metric == 0.40
    assert stopper.best_step == 0


def test_improvement_resets_patience() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.01, english_floor=0.4)
    stopper.update(step=4, val_reward=0.30, val_english_pass=0.8)
    stopper.update(step=8, val_reward=0.30, val_english_pass=0.8)
    decision = stopper.update(step=12, val_reward=0.40, val_english_pass=0.8)
    assert decision.stop is False
    assert decision.best_metric == 0.40

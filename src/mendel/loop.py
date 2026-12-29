from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from mendel.stopping import EarlyStopping


def _score_metrics_row(item: Any) -> dict[str, Any]:
    if not hasattr(item, "text"):
        return {"text": str(item)}
    return {
        "text": item.text,
        "english": getattr(item, "english", None),
        "cycle": getattr(item, "cycle", None),
        "precision": getattr(item, "precision", None),
        "gated": getattr(item, "gated", None),
        "length_masked": getattr(item, "length_masked", None),
        "cycle_prompt": getattr(item, "cycle_prompt", None),
        "judge_json": getattr(item, "judge_json", None),
        "judge_raw": getattr(item, "judge_raw", None),
        "atomic_assertions": getattr(item, "atomic_assertions", None),
        "judge_parse_ok": getattr(item, "judge_parse_ok", None),
        "judge_parse_error": getattr(item, "judge_parse_error", None),
    }

SampleFn = Callable[[dict[str, Any]], list[str]]
ScoreFn = Callable[[dict[str, Any], list[str]], tuple[list[Any], list[float], float]]
UpdateFn = Callable[[dict[str, Any], list[str], list[float]], dict[str, float]]
EvalFn = Callable[[Sequence[dict[str, Any]]], dict[str, float]]
LogFn = Callable[[dict[str, Any]], None]


def run_training_loop(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    *,
    sample_fn: SampleFn,
    score_fn: ScoreFn,
    update_fn: UpdateFn,
    eval_fn: EvalFn,
    stopper: EarlyStopping,
    max_steps: int,
    eval_every: int,
    log_fn: LogFn | None = None,
) -> dict[str, Any]:
    """Run GRPO steps until max steps or early stopping.

    The loop itself does not need a GPU. Tests inject fake sample, score, and
    update functions. The GPU trainer supplies the real ones.
    """
    if not train_records:
        raise ValueError("train_records is empty")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if eval_every < 1:
        raise ValueError("eval_every must be at least 1")

    history: list[dict[str, Any]] = []
    stop_reason = "max_steps"
    last_step = 0

    for step in range(1, max_steps + 1):
        step_started = time.perf_counter()
        record = train_records[(step - 1) % len(train_records)]
        captions = sample_fn(record)
        scored, advantages, group_reward = score_fn(record, captions)
        update_stats = update_fn(record, captions, advantages)
        last_step = step

        row: dict[str, Any] = {
            "step": step,
            "object_id": record.get("object_id"),
            "train_reward": group_reward,
            "loss": update_stats.get("loss"),
            "captions": captions,
            "advantages": advantages,
            "n_scored": len(scored),
            "scores": [_score_metrics_row(item) for item in scored],
            "seconds": round(time.perf_counter() - step_started, 3),
        }

        should_eval = step % eval_every == 0 or step == max_steps
        if should_eval:
            val_metrics = eval_fn(val_records)
            decision = stopper.update(
                step=step,
                val_reward=float(val_metrics["val_reward"]),
                val_english_pass=float(val_metrics["val_english_pass"]),
            )
            row.update(val_metrics)
            row["stop_reason"] = decision.reason
            row["best_val_reward"] = decision.best_metric
            history.append(row)
            if log_fn:
                log_fn(row)
            if decision.stop:
                stop_reason = decision.reason
                break
        else:
            history.append(row)
            if log_fn:
                log_fn(row)

    return {
        "steps": last_step,
        "stop_reason": stop_reason,
        "best_val_reward": stopper.best_metric,
        "best_step": stopper.best_step,
        "history": history,
    }

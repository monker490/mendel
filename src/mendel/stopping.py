from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopDecision:
    stop: bool
    reason: str
    best_metric: float
    bad_evals: int


class EarlyStopping:
    """Stop when validation reward stops improving, or English collapses."""

    def __init__(
        self,
        *,
        patience: int = 3,
        min_delta: float = 0.005,
        english_floor: float = 0.5,
        max_steps: int | None = None,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.english_floor = english_floor
        self.max_steps = max_steps
        self.best_metric = float("-inf")
        self.bad_evals = 0
        self.best_step = 0

    def seed(self, *, step: int, val_reward: float) -> None:
        """Treat the untrained validation score as the first best checkpoint."""
        self.best_metric = float(val_reward)
        self.best_step = int(step)
        self.bad_evals = 0

    def update(
        self,
        *,
        step: int,
        val_reward: float,
        val_english_pass: float,
    ) -> StopDecision:
        if val_english_pass < self.english_floor:
            return StopDecision(
                stop=True,
                reason="english_collapse",
                best_metric=self.best_metric,
                bad_evals=self.bad_evals,
            )

        improved = val_reward > (self.best_metric + self.min_delta)
        if improved:
            self.best_metric = val_reward
            self.best_step = step
            self.bad_evals = 0
        else:
            self.bad_evals += 1

        if self.bad_evals >= self.patience:
            return StopDecision(
                stop=True,
                reason="no_val_improvement",
                best_metric=self.best_metric,
                bad_evals=self.bad_evals,
            )
        if self.max_steps is not None and step >= self.max_steps:
            return StopDecision(
                stop=True,
                reason="max_steps",
                best_metric=self.best_metric,
                bad_evals=self.bad_evals,
            )
        return StopDecision(
            stop=False,
            reason="continue",
            best_metric=self.best_metric,
            bad_evals=self.bad_evals,
        )

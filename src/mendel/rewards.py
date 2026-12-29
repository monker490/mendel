from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from mendel.english import (
    contains_non_english_script,
    heuristic_english_score,
    is_image_refusal,
    tokenize,
)
from mendel.gdpo import decoupled_advantages

CycleFn = Callable[[Any, str], float]
PrecisionFn = Callable[[Any, str], float]
EnglishFn = Callable[[str], float]


@dataclass
class RewardConfig:
    english_gate: float = 0.55
    min_words: int = 8
    max_words: int = 220
    length_ratio_low: float = 0.5
    length_ratio_high: float = 2.0
    weights: dict[str, float] = field(
        default_factory=lambda: {"english": 0.30, "cycle": 0.40, "precision": 0.30}
    )


@dataclass
class ScoredCaption:
    text: str
    english: float
    cycle: float
    precision: float
    gated: bool
    length_masked: bool
    judge_json: dict[str, Any] | None = None
    judge_raw: str | None = None
    atomic_assertions: list[Any] | None = None
    judge_parse_ok: bool | None = None
    judge_parse_error: str | None = None
    cycle_prompt: str | None = None


def length_mask(texts: Sequence[str], low: float, high: float) -> list[bool]:
    lengths = [max(len(tokenize(text)), 1) for text in texts]
    center = float(median(lengths))
    flags = []
    for length in lengths:
        ratio = length / center
        flags.append(ratio < low or ratio > high)
    return flags


def score_group(
    image: Any,
    captions: Sequence[str],
    *,
    config: RewardConfig | None = None,
    english_fn: EnglishFn | None = None,
    cycle_fn: CycleFn | None = None,
    precision_fn: PrecisionFn | None = None,
) -> tuple[list[ScoredCaption], list[float]]:
    cfg = config or RewardConfig()
    english_fn = english_fn or (
        lambda text: heuristic_english_score(
            text, min_words=cfg.min_words, max_words=cfg.max_words
        )
    )
    masks = length_mask(captions, cfg.length_ratio_low, cfg.length_ratio_high)
    scored: list[ScoredCaption] = []

    for text, masked in zip(captions, masks, strict=True):
        english = 0.0 if masked else float(english_fn(text))
        if contains_non_english_script(text) or is_image_refusal(text):
            english = 0.0
        gated = english < cfg.english_gate
        if gated:
            cycle = 0.0
            precision = 0.0
        else:
            cycle = float(cycle_fn(image, text)) if cycle_fn else 0.0
            precision = float(precision_fn(image, text)) if precision_fn else 0.0
        scored.append(
            ScoredCaption(
                text=text,
                english=english,
                cycle=cycle,
                precision=precision,
                gated=gated,
                length_masked=masked,
            )
        )

    table = {
        "english": [item.english for item in scored],
        "cycle": [item.cycle for item in scored],
        "precision": [item.precision for item in scored],
    }
    advantages = decoupled_advantages(table, cfg.weights)
    return scored, advantages.tolist()


def advantages_from_scored(scored: Sequence[ScoredCaption], config: RewardConfig | None = None) -> list[float]:
    cfg = config or RewardConfig()
    table = {
        "english": [item.english for item in scored],
        "cycle": [item.cycle for item in scored],
        "precision": [item.precision for item in scored],
    }
    return decoupled_advantages(table, cfg.weights).tolist()

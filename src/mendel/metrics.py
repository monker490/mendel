from __future__ import annotations

from statistics import mean
from typing import Any

from mendel.english import contains_non_english_script, heuristic_english_score, is_image_refusal, tokenize


def score_caption_row(
    row: dict[str, Any],
    *,
    english_gate: float,
    min_words: int,
    max_words: int,
) -> dict[str, Any]:
    caption = str(row.get("caption") or "")
    english = heuristic_english_score(caption, min_words=min_words, max_words=max_words)
    if contains_non_english_script(caption) or is_image_refusal(caption):
        english = 0.0
    return {
        "object_id": row.get("object_id"),
        "caption": caption,
        "english": english,
        "english_pass": english >= english_gate,
        "n_words": len(tokenize(caption)),
    }


def summarize_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "n": 0,
            "english_mean": 0.0,
            "english_pass_rate": 0.0,
            "length_mean": 0.0,
        }
    return {
        "n": float(len(rows)),
        "english_mean": float(mean(row["english"] for row in rows)),
        "english_pass_rate": float(mean(1.0 if row["english_pass"] else 0.0 for row in rows)),
        "length_mean": float(mean(row["n_words"] for row in rows)),
    }

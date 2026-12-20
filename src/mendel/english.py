from __future__ import annotations

import re
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_RE = re.compile(r"[.!?]")
NON_LATIN_RE = re.compile(r"[^\x00-\x7F]")

FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "at",
    "to",
    "with",
    "from",
    "by",
    "for",
    "is",
    "are",
    "was",
    "were",
    "this",
    "that",
    "it",
    "its",
    "as",
    "into",
    "over",
    "under",
}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(text)]


def repetition_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 1.0
    counts = Counter(tokens)
    most_common = counts.most_common(1)[0][1]
    return most_common / len(tokens)


def english_features(text: str) -> dict[str, float]:
    stripped = text.strip()
    tokens = tokenize(stripped)
    n_words = len(tokens)
    n_chars = max(len(stripped), 1)
    latin_ratio = 1.0 - (len(NON_LATIN_RE.findall(stripped)) / n_chars)
    function_ratio = (
        sum(token in FUNCTION_WORDS for token in tokens) / n_words if n_words else 0.0
    )
    unique_ratio = (len(set(tokens)) / n_words) if n_words else 0.0
    has_sentence = 1.0 if SENTENCE_RE.search(stripped) else 0.0
    return {
        "n_words": float(n_words),
        "latin_ratio": latin_ratio,
        "function_ratio": function_ratio,
        "unique_ratio": unique_ratio,
        "repetition_ratio": repetition_ratio(tokens),
        "has_sentence": has_sentence,
    }


def heuristic_english_score(
    text: str,
    *,
    min_words: int = 8,
    max_words: int = 220,
) -> float:
    """Cheap coherent-English score in [0, 1] for local gating and tests."""
    features = english_features(text)
    n_words = features["n_words"]
    if n_words < min_words or n_words > max_words:
        return 0.0
    if features["latin_ratio"] < 0.9:
        return 0.0
    if features["repetition_ratio"] > 0.35:
        return 0.0
    if features["unique_ratio"] < 0.45:
        return 0.0

    score = 0.0
    score += 0.30 * min(features["function_ratio"] / 0.18, 1.0)
    score += 0.25 * min(features["unique_ratio"] / 0.70, 1.0)
    score += 0.20 * features["has_sentence"]
    score += 0.15 * features["latin_ratio"]
    score += 0.10 * (1.0 - min(features["repetition_ratio"] / 0.35, 1.0))
    return max(0.0, min(score, 1.0))

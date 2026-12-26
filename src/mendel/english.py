from __future__ import annotations

import re
import unicodedata
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_RE = re.compile(r"[.!?]")
NON_LATIN_RE = re.compile(r"[^\x00-\x7F]")
CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")
REFUSAL_RE = re.compile(
    r"("
    r"can(?:no)?['’]?t see (?:any |the |an )?image"
    r"|do not see (?:any |the |an )?(?:visual )?image"
    r"|don't see (?:any |the |an )?(?:visual )?image"
    r"|don't have (?:any |a )?specific image"
    r"|do not have (?:any |a )?(?:specific )?image"
    r"|no image to describe"
    r"|please (?:provide|upload) (?:an |the )?image"
    r"|provide (?:an |the )?image for me"
    r"|upload (?:an |the )?image"
    r"|do not actually see (?:any |the |an )?(?:visual )?image"
    r"|don't actually see (?:any |the |an )?(?:visual )?image"
    r"|unable to describe"
    r"|not possible to interpret the image"
    r"|without being able to (?:view|see|access)"
    r"|can(?:no)?['’]?t assist with"
    r"|cannot assist with"
    r")",
    re.IGNORECASE,
)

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


def contains_non_english_script(text: str) -> bool:
    """True when the caption uses Chinese or any other non-Latin letters."""
    if CJK_RE.search(text):
        return True
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        if name and not name.startswith("LATIN"):
            return True
    return False


def is_image_refusal(text: str) -> bool:
    """True when the model says it cannot see the image instead of describing it."""
    return REFUSAL_RE.search(text) is not None


def caption_is_usable(text: str) -> bool:
    """True when a sampled caption is English and actually tries to describe the image."""
    stripped = text.strip()
    return bool(stripped) and not contains_non_english_script(stripped) and not is_image_refusal(stripped)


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
    if contains_non_english_script(text) or is_image_refusal(text):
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

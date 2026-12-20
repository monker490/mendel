from __future__ import annotations

import json
from typing import Any

PRECISION_PROMPT = """You are scoring a description of an image.

Description:
{caption}

Break the description into the shortest factual claims. Keep every claim, including subjective or meta statements.

For each claim, set is_verified to true only if BOTH are true:
1. A person could physically point to the thing, attribute, or location in the image.
2. The claim is actually visible in the image.

Then score the English of the description from 1 to 10 on clarity, fluency, and coherency. Judge language only, not image accuracy.

Return only JSON:
{{
  "atomic_assertions": [{{"text": "...", "is_verified": true}}],
  "clarity_score": 1,
  "fluency_score": 1,
  "coherency_score": 1
}}
"""


def parse_judge_json(payload: str) -> dict[str, Any]:
    text = payload.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[-1]
    return json.loads(text)


def linguistic_score(parsed: dict[str, Any]) -> float:
    scores = [
        float(parsed["clarity_score"]),
        float(parsed["fluency_score"]),
        float(parsed["coherency_score"]),
    ]
    return max(0.0, min(sum(scores) / 30.0, 1.0))


def precision_score(parsed: dict[str, Any]) -> float:
    assertions = parsed.get("atomic_assertions") or []
    if not assertions:
        return 0.0
    verified = sum(1 for item in assertions if item.get("is_verified") is True)
    return verified / len(assertions)

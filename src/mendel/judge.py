from __future__ import annotations

import hashlib
import json
from typing import Any

from mendel.claims import detail_in_text, named_details
from mendel.generate import trim_completion_ids

# Long captions produce many atomic claims. 400 tokens truncated that JSON.
JUDGE_MAX_NEW_TOKENS = 1200
JUDGE_PARSE_ATTEMPTS = 2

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
        if text.endswith("```"):
            text = text[: -3]
        text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise TypeError("judge payload is not a JSON object")
    return parsed


def failed_judge_parse(payload: str, error: BaseException | str) -> dict[str, Any]:
    reason = str(error).strip() or error.__class__.__name__
    return {
        "atomic_assertions": [],
        "parse_ok": False,
        "parse_error": reason,
        "raw_payload": payload,
    }


def parse_judge_payload(payload: str) -> dict[str, Any]:
    try:
        parsed = parse_judge_json(payload)
        missing = [
            key
            for key in ("atomic_assertions", "clarity_score", "fluency_score", "coherency_score")
            if key not in parsed
        ]
        if missing:
            raise KeyError(f"judge JSON missing {', '.join(missing)}")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return failed_judge_parse(payload, exc)
    parsed = dict(parsed)
    parsed["parse_ok"] = True
    parsed["parse_error"] = None
    parsed["raw_payload"] = payload
    parsed.setdefault("atomic_assertions", [])
    return parsed


def judge_with_retries(generate_payload: Any, *, attempts: int = JUDGE_PARSE_ATTEMPTS) -> dict[str, Any]:
    """Parse judge JSON, regenerating on failure. A failed parse is recorded, never scored as 1/1/1."""
    last: dict[str, Any] | None = None
    tries = max(int(attempts), 1)
    for attempt in range(1, tries + 1):
        payload = str(generate_payload())
        parsed = parse_judge_payload(payload)
        parsed["parse_attempts"] = attempt
        if parsed.get("parse_ok"):
            return parsed
        last = parsed
    assert last is not None
    last["parse_attempts"] = tries
    return last


def linguistic_score(parsed: dict[str, Any]) -> float:
    if parsed.get("parse_ok") is False:
        return 0.0
    scores = [
        float(parsed["clarity_score"]),
        float(parsed["fluency_score"]),
        float(parsed["coherency_score"]),
    ]
    return max(0.0, min(sum(scores) / 30.0, 1.0))


def _claim_covers_detail(detail: str, claim: str) -> bool:
    return detail_in_text(detail, claim)


def precision_score(parsed: dict[str, Any], caption: str | None = None) -> float:
    if parsed.get("parse_ok") is False:
        return 0.0
    assertions = list(parsed.get("atomic_assertions") or [])
    details = named_details(caption) if caption else []
    extra_unverified: list[dict[str, Any]] = []
    for detail in details:
        verified = any(
            item.get("is_verified") is True and _claim_covers_detail(detail, str(item.get("text", "")))
            for item in assertions
        )
        if verified:
            continue
        already_listed = any(_claim_covers_detail(detail, str(item.get("text", ""))) for item in assertions)
        if not already_listed:
            extra_unverified.append({"text": detail, "is_verified": False})
    claims = assertions + extra_unverified
    if not claims:
        return 0.0
    verified_n = sum(1 for item in claims if item.get("is_verified") is True)
    score = verified_n / len(claims)
    unverified_named = [
        detail
        for detail in details
        if not any(
            item.get("is_verified") is True and _claim_covers_detail(detail, str(item.get("text", "")))
            for item in assertions
        )
    ]
    if unverified_named:
        # A named marking the judge did not verify cannot keep precision at 1.0.
        score = min(score, verified_n / (verified_n + len(unverified_named)) if verified_n else 0.0)
        if score >= 1.0:
            score = 0.0
    return score


def image_cache_key(image: Any) -> str:
    """Stable judge-cache key. `id(image)` is unsafe after the image is freed."""
    from PIL import Image

    if isinstance(image, Image.Image):
        digest = hashlib.sha1(image.tobytes()).hexdigest()
        return f"{image.size[0]}x{image.size[1]}:{digest}"
    return str(image)


class JudgeScorer:
    """Frozen VLM judge for English quality and pointable precision."""

    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.model_name,
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
        )
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def _prepare_image(self, image: Any) -> Any:
        from PIL import Image

        if not isinstance(image, Image.Image):
            from pathlib import Path

            from mendel.data import load_rgb

            return load_rgb(Path(image))
        from mendel.data import MAX_IMAGE_SIDE

        prepared = image.copy()
        prepared.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        return prepared

    def _generate_payload(self, image: Any, caption: str) -> str:
        import torch

        prompt = PRECISION_PROMPT.format(caption=caption)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[text], images=[image], return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=JUDGE_MAX_NEW_TOKENS,
                do_sample=False,
            )
        tokenizer = self._processor.tokenizer
        completion_ids = trim_completion_ids(
            [int(token_id) for token_id in output_ids[0, inputs["input_ids"].shape[1] :].tolist()],
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
        )
        return self._processor.decode(completion_ids, skip_special_tokens=True)

    def judge(self, image: Any, caption: str) -> dict[str, Any]:
        self._load()
        image = self._prepare_image(image)
        cache_key = (image_cache_key(image), caption)
        if cache_key in self._cache:
            return self._cache[cache_key]
        parsed = judge_with_retries(lambda: self._generate_payload(image, caption))
        self._cache[cache_key] = parsed
        return parsed

    def english(self, image: Any, caption: str) -> float:
        return linguistic_score(self.judge(image, caption))

    def precision(self, image: Any, caption: str) -> float:
        return precision_score(self.judge(image, caption), caption=caption)

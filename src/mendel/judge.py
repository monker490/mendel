from __future__ import annotations

import hashlib
import json
from typing import Any

from mendel.generate import trim_completion_ids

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

    def judge(self, image: Any, caption: str) -> dict[str, Any]:
        self._load()
        import torch
        from PIL import Image

        if not isinstance(image, Image.Image):
            from pathlib import Path

            from mendel.data import load_rgb

            image = load_rgb(Path(image))
        else:
            from mendel.data import MAX_IMAGE_SIDE

            image = image.copy()
            image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        cache_key = (image_cache_key(image), caption)
        if cache_key in self._cache:
            return self._cache[cache_key]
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
            output_ids = self._model.generate(**inputs, max_new_tokens=400)
        tokenizer = self._processor.tokenizer
        completion_ids = trim_completion_ids(
            [int(token_id) for token_id in output_ids[0, inputs["input_ids"].shape[1] :].tolist()],
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
        )
        payload = self._processor.decode(completion_ids, skip_special_tokens=True)
        try:
            parsed = parse_judge_json(payload)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            parsed = {
                "atomic_assertions": [],
                "clarity_score": 1,
                "fluency_score": 1,
                "coherency_score": 1,
            }
        self._cache[cache_key] = parsed
        return parsed

    def english(self, image: Any, caption: str) -> float:
        return linguistic_score(self.judge(image, caption))

    def precision(self, image: Any, caption: str) -> float:
        return precision_score(self.judge(image, caption))

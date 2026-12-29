from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from mendel.claims import detail_in_text, named_details

CLIP_MAX_TOKENS = 77
T5_MAX_TOKENS = 256

_CLIP_TOKEN_RE = re.compile(r"\d|[A-Za-z]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")
_WORD_RE = re.compile(r"\S+")


def approx_clip_tokens(text: str) -> list[str]:
    """CLIP-like pieces: words, punctuation, and digits split apart."""
    return _CLIP_TOKEN_RE.findall(text or "")


def approx_t5_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text or "")


def _decode_prefix(text: str, tokens: list[str], keep: int) -> str:
    if keep <= 0:
        return ""
    if keep >= len(tokens):
        return text
    # Walk the original string so the kept prefix stays readable.
    remaining = keep
    end = 0
    for match in _CLIP_TOKEN_RE.finditer(text):
        remaining -= 1
        end = match.end()
        if remaining <= 0:
            break
    prefix = text[:end].rstrip()
    return prefix if prefix else " ".join(tokens[:keep])


def truncate_to_token_limit(
    text: str,
    *,
    max_tokens: int,
    tokenizer: Any = None,
    approx_tokens: Callable[[str], list[str]] | None = None,
) -> str:
    caption = text or ""
    if tokenizer is not None:
        encoded = tokenizer(
            caption,
            truncation=True,
            max_length=int(max_tokens),
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        decoded = tokenizer.decode(input_ids, skip_special_tokens=True)
        return str(decoded).strip()
    tokenize = approx_tokens or approx_clip_tokens
    tokens = tokenize(caption)
    if len(tokens) <= int(max_tokens):
        return caption
    if tokenize is approx_t5_tokens:
        words = tokens[: int(max_tokens)]
        # Rebuild from the original by consuming the kept words in order.
        kept = 0
        end = 0
        for match in _WORD_RE.finditer(caption):
            kept += 1
            end = match.end()
            if kept >= int(max_tokens):
                break
        return caption[:end].rstrip() if end else " ".join(words)
    return _decode_prefix(caption, tokens, int(max_tokens))


def _encoder_truncated(
    text: str,
    *,
    max_tokens: int,
    tokenizer: Any = None,
    approx_tokens: Callable[[str], list[str]] | None = None,
) -> bool:
    caption = text or ""
    if tokenizer is not None:
        encoded = tokenizer(caption, truncation=False, add_special_tokens=True)
        input_ids = encoded["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return len(input_ids) > int(max_tokens)
    tokenize = approx_tokens or approx_clip_tokens
    return len(tokenize(caption)) > int(max_tokens)


def sd3_visible_text(
    caption: str,
    *,
    clip_tokenizer: Any = None,
    t5_tokenizer: Any = None,
) -> str:
    """Text SD3 can actually read after CLIP 77-token and T5 256-token truncation."""
    clip_text = truncate_to_token_limit(
        caption,
        max_tokens=CLIP_MAX_TOKENS,
        tokenizer=clip_tokenizer,
        approx_tokens=approx_clip_tokens,
    )
    t5_text = truncate_to_token_limit(
        caption,
        max_tokens=T5_MAX_TOKENS,
        tokenizer=t5_tokenizer,
        approx_tokens=approx_t5_tokens,
    )
    # CLIP's 77-token window is the tighter SD3 limit. Prefer that truncated
    # text even when CLIP decoding inserts spaces and makes the string longer.
    if _encoder_truncated(
        caption,
        max_tokens=CLIP_MAX_TOKENS,
        tokenizer=clip_tokenizer,
        approx_tokens=approx_clip_tokens,
    ):
        return clip_text
    if _encoder_truncated(
        caption,
        max_tokens=T5_MAX_TOKENS,
        tokenizer=t5_tokenizer,
        approx_tokens=approx_t5_tokens,
    ):
        return t5_text
    return caption


def dropped_named_details(caption: str, visible: str) -> list[str]:
    return [detail for detail in named_details(caption) if not detail_in_text(detail, visible)]


def penalize_truncated_claims(cycle: float, caption: str, visible: str) -> float:
    """Drop cycle credit for named markings that SD3 never received."""
    details = named_details(caption)
    if not details:
        return float(cycle)
    dropped = dropped_named_details(caption, visible)
    if not dropped:
        return float(cycle)
    kept = len(details) - len(dropped)
    return float(cycle) * (kept / len(details))


def score_cycle_text(caption: str, raw_cycle: float, visible: str | None = None) -> tuple[float, str]:
    scored_text = visible if visible is not None else sd3_visible_text(caption)
    return penalize_truncated_claims(raw_cycle, caption, scored_text), scored_text


class CycleScorer:
    """CycleCap reward: reconstruct from text, then compare with DreamSim."""

    def __init__(
        self,
        text_to_image_model: str,
        device: str = "cuda",
        seed: int = 17,
    ) -> None:
        self.text_to_image_model = text_to_image_model
        self.device = device
        self.seed = seed
        self._pipe = None
        self._dreamsim = None
        self._preprocess = None
        self._recon_cache: dict[str, Image.Image] = {}
        self.last_cycle_prompt: str | None = None
        self.cycle_prompts: dict[str, str] = {}

    def _load(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers import StableDiffusion3Pipeline
        from dreamsim import dreamsim

        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self._pipe = StableDiffusion3Pipeline.from_pretrained(
            self.text_to_image_model,
            torch_dtype=dtype,
        ).to(self.device)
        if hasattr(self._pipe, "enable_vae_slicing"):
            self._pipe.enable_vae_slicing()
        self._dreamsim, self._preprocess = dreamsim(pretrained=True, device=self.device)

    def visible_prompt(self, caption: str) -> str:
        clip_tokenizer = None
        t5_tokenizer = None
        if self._pipe is not None:
            clip_tokenizer = getattr(self._pipe, "tokenizer", None)
            t5_tokenizer = getattr(self._pipe, "tokenizer_3", None)
        return sd3_visible_text(
            caption,
            clip_tokenizer=clip_tokenizer,
            t5_tokenizer=t5_tokenizer,
        )

    def reconstruct(self, caption: str, out_path: Path | None = None) -> Image.Image:
        self._load()
        visible = self.visible_prompt(caption)
        cached = self._recon_cache.get(visible)
        if cached is not None and out_path is None:
            return cached
        import torch

        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        image = self._pipe(visible, generator=generator).images[0]
        self._recon_cache[visible] = image
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
        return image

    def similarity(self, original: Image.Image, reconstructed: Image.Image) -> float:
        self._load()
        left = self._preprocess(original.convert("RGB")).to(self.device)
        right = self._preprocess(reconstructed.convert("RGB")).to(self.device)
        distance = float(self._dreamsim(left, right))
        return max(0.0, 1.0 - distance)

    def __call__(self, image: Any, caption: str) -> float:
        if not isinstance(image, Image.Image):
            from mendel.data import load_rgb

            image = load_rgb(Path(image))
        else:
            from mendel.data import MAX_IMAGE_SIDE

            image = image.copy()
            image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        self._load()
        visible = self.visible_prompt(caption)
        reconstructed = self.reconstruct(caption)
        raw = self.similarity(image, reconstructed)
        score = penalize_truncated_claims(raw, caption, visible)
        self.last_cycle_prompt = visible
        self.cycle_prompts[caption] = visible
        return score

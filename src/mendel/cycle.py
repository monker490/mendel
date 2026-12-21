from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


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

    def reconstruct(self, caption: str, out_path: Path | None = None) -> Image.Image:
        cached = self._recon_cache.get(caption)
        if cached is not None and out_path is None:
            return cached
        self._load()
        import torch

        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        image = self._pipe(caption, generator=generator).images[0]
        self._recon_cache[caption] = image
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
        reconstructed = self.reconstruct(caption)
        return self.similarity(image, reconstructed)

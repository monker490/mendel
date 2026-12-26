from __future__ import annotations

from pathlib import Path
from typing import Any

from mendel.data import load_rgb, read_jsonl, write_jsonl
from mendel.generate import latin_logits_processor, trim_completion_ids


def require_train_stack() -> None:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Paper 1 baseline and training need the train extra on a GPU machine: "
            "pip install -e .[train]"
        ) from exc


def generate_caption(model: Any, processor: Any, image_path: str, prompt: str, device: str) -> str:
    image = load_rgb(Path(image_path))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=220,
        logits_processor=latin_logits_processor(processor.tokenizer),
    )
    tokenizer = processor.tokenizer
    completion_ids = trim_completion_ids(
        [int(token_id) for token_id in output_ids[0, inputs["input_ids"].shape[1] :].tolist()],
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
    )
    return processor.decode(completion_ids, skip_special_tokens=True).strip()


def run_baseline(
    manifest_path: Path,
    out_path: Path,
    *,
    model_name: str,
    max_new_tokens: int = 220,
) -> list[dict[str, Any]]:
    require_train_stack()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )
    model = AutoModelForImageTextToText.from_pretrained(model_name).to(device)
    model.eval()

    rows = []
    for record in read_jsonl(manifest_path):
        caption = generate_caption(
            model,
            processor,
            record["image_path"],
            record["prompt"],
            device,
        )
        rows.append(
            {
                "object_id": record["object_id"],
                "image_path": record["image_path"],
                "prompt": record["prompt"],
                "caption": caption,
                "model": model_name,
            }
        )
    write_jsonl(out_path, rows)
    return rows

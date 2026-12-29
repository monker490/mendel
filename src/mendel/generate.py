from __future__ import annotations

from typing import Any

from mendel.english import contains_non_english_script

_PROCESSOR_CACHE: dict[int, tuple[Any, Any]] = {}
SEQUENCE_KEYS = ("attention_mask", "mm_token_type_ids", "token_type_ids")


def greedy_generation_kwargs(
    *,
    max_new_tokens: int,
    logits_processor: Any = None,
) -> dict[str, Any]:
    """Validation decode settings. Pin greedy search so a Hub generation_config cannot turn sampling on."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
    }
    if logits_processor is not None:
        kwargs["logits_processor"] = logits_processor
    return kwargs


def with_eos(token_ids: list[int], eos_id: int | None) -> list[int]:
    ids = [int(token_id) for token_id in token_ids]
    if eos_id is not None and (not ids or ids[-1] != int(eos_id)):
        ids.append(int(eos_id))
    return ids


def trim_completion_ids(
    token_ids: list[int],
    *,
    eos_id: int | None = None,
    pad_id: int | None = None,
) -> list[int]:
    """Keep generated tokens through the first end token and drop later padding."""
    trimmed: list[int] = []
    for token_id in token_ids:
        value = int(token_id)
        if eos_id is not None and value == int(eos_id):
            trimmed.append(value)
            break
        if pad_id is not None and value == int(pad_id):
            break
        trimmed.append(value)
    return trimmed


def _token_piece(tokenizer: Any, token_id: int) -> str:
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    to_string = getattr(tokenizer, "convert_tokens_to_string", None)
    if callable(convert) and callable(to_string):
        token = convert(token_id)
        if isinstance(token, list):
            token = token[0] if token else ""
        if not token:
            return ""
        return str(to_string([token]))
    return str(tokenizer.decode([token_id], skip_special_tokens=False))


def banned_non_latin_token_ids(tokenizer: Any) -> list[int]:
    banned: list[int] = []
    vocab_size = len(tokenizer)
    for token_id in range(vocab_size):
        piece = _token_piece(tokenizer, token_id)
        if piece and contains_non_english_script(piece):
            banned.append(token_id)
    return banned


def latin_logits_processor(tokenizer: Any) -> Any:
    """Keep sampling on Latin tokens so Qwen cannot switch into Chinese mid-caption."""
    cached = _PROCESSOR_CACHE.get(id(tokenizer))
    if cached is not None and cached[0] is tokenizer:
        return cached[1]

    from transformers import LogitsProcessor, LogitsProcessorList

    banned = banned_non_latin_token_ids(tokenizer)

    class _LatinOnly(LogitsProcessor):
        def __init__(self) -> None:
            self._banned = banned
            self._banned_tensor = None

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if not self._banned:
                return scores
            if self._banned_tensor is None or self._banned_tensor.device != scores.device:
                import torch

                self._banned_tensor = torch.tensor(self._banned, device=scores.device)
            scores[:, self._banned_tensor] = float("-inf")
            return scores

    processor = LogitsProcessorList([_LatinOnly()])
    _PROCESSOR_CACHE[id(tokenizer)] = (tokenizer, processor)
    return processor

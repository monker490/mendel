from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mendel.baseline import require_train_stack
from mendel.config import load_config
from mendel.cycle import CycleScorer
from mendel.data import load_rgb, read_jsonl
from mendel.english import caption_is_usable, heuristic_english_score
from mendel.generate import (
    SEQUENCE_KEYS,
    greedy_generation_kwargs,
    latin_logits_processor,
    trim_completion_ids,
    with_eos,
)
from mendel.hub import require_training_models
from mendel.judge import JudgeScorer
from mendel.loop import run_training_loop
from mendel.policy_loss import grpo_clip_loss, weighted_reward
from mendel.rewards import RewardConfig, ScoredCaption, advantages_from_scored, score_group
from mendel.stopping import EarlyStopping


def select_val_records(
    records: list[dict[str, Any]],
    *,
    debug: bool,
    val_limit: int | None,
) -> list[dict[str, Any]]:
    """Debug runs keep the pilot cap. Full runs score the whole validation split."""
    if not debug:
        return list(records)
    limit = 4 if not val_limit else int(val_limit)
    return list(records)[:limit]


def reward_config_from_yaml(cfg: dict[str, Any]) -> RewardConfig:
    reward = cfg["reward"]
    return RewardConfig(
        english_gate=float(reward["english_gate"]),
        min_words=int(reward["min_words"]),
        max_words=int(reward["max_words"]),
        length_ratio_low=float(reward["length_ratio_low"]),
        length_ratio_high=float(reward["length_ratio_high"]),
        weights=dict(reward["weights"]),
    )


def mean_group_reward(scored: list[ScoredCaption], weights: dict[str, float]) -> float:
    if not scored:
        return 0.0
    values = [
        weighted_reward(item.english, item.cycle, item.precision, weights) for item in scored
    ]
    return float(sum(values) / len(values))


def _messages(image: Any, prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


class PolicyTrainer:
    def __init__(
        self,
        *,
        model_name: str,
        reward_cfg: RewardConfig,
        grpo_cfg: dict[str, Any],
        device: str,
        cycle_fn: Any = None,
        judge: JudgeScorer | None = None,
        skip_cycle: bool = False,
        skip_judge: bool = False,
    ) -> None:
        require_train_stack()
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.reward_cfg = reward_cfg
        self.grpo_cfg = grpo_cfg
        self.device = device
        self.cycle_fn = cycle_fn
        self.judge = judge
        self.skip_cycle = skip_cycle
        self.skip_judge = skip_judge
        self._image_path: str | None = None
        self._image = None
        self._sampled_captions: list[str] = []
        self._sampled_ids: list[list[int]] = []
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
        )
        self._latin_processor = latin_logits_processor(self.processor.tokenizer)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        base = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=dtype)
        lora = LoraConfig(
            task_type="CAUSAL_LM",
            r=int(grpo_cfg["lora_rank"]),
            lora_alpha=int(grpo_cfg["lora_rank"]) * 2,
            lora_dropout=float(grpo_cfg["lora_dropout"]),
            target_modules=["q_proj", "v_proj"],
        )
        self.model = get_peft_model(base, lora).to(device)
        # Reentrant checkpointing drops grads when frozen Qwen inputs do not
        # require grad. Non-reentrant checkpointing keeps LoRA updates alive.
        ckpt = {"use_reentrant": False}
        for module in (self.model, getattr(self.model, "get_base_model", lambda: None)()):
            if module is None:
                continue
            if hasattr(module, "gradient_checkpointing_enable"):
                try:
                    module.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt)
                except TypeError:
                    module.gradient_checkpointing_enable()
            if hasattr(module, "enable_input_require_grads"):
                module.enable_input_require_grads()
            if hasattr(module, "config"):
                module.config.use_cache = False
        self.optimizer = torch.optim.AdamW(
            (param for param in self.model.parameters() if param.requires_grad),
            lr=float(grpo_cfg["learning_rate"]),
        )

    def _caption_ready(self, text: str) -> bool:
        if not caption_is_usable(text):
            return False
        if not self.skip_judge:
            return True
        return (
            heuristic_english_score(
                text,
                min_words=self.reward_cfg.min_words,
                max_words=self.reward_cfg.max_words,
            )
            >= self.reward_cfg.english_gate
        )

    def _eval_mode(self) -> None:
        self.model.eval()

    def _update_mode(self) -> None:
        import torch

        # Qwen checkpointing only runs in train mode. Keep dropout off so GRPO ratios stay stable.
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()

    def _prompt_text(self, image: Any, prompt: str) -> str:
        return self.processor.apply_chat_template(
            _messages(image, prompt),
            tokenize=False,
            add_generation_prompt=True,
        )

    def _load_image(self, record: dict[str, Any]) -> Any:
        path = str(record["image_path"])
        if self._image_path != path or self._image is None:
            self._image = load_rgb(Path(path))
            self._image_path = path
        return self._image

    def sample_group(self, record: dict[str, Any]) -> list[str]:
        import torch

        image = self._load_image(record)
        prompt_text = self._prompt_text(image, record["prompt"])
        inputs = self.processor(text=[prompt_text], images=[image], return_tensors="pt").to(
            self.device
        )
        n = int(self.grpo_cfg["num_generations"])
        self._eval_mode()
        prompt_len = inputs["input_ids"].shape[1]
        captions = []
        self._sampled_captions = []
        self._sampled_ids = []
        tokenizer = self.processor.tokenizer
        # One caption at a time so a 24 GB GPU can hold the vision activations.
        with torch.no_grad():
            for _ in range(n):
                text = ""
                completion_ids: list[int] = []
                # Byte-level tokens can still assemble Chinese, so resample bad captions.
                for _attempt in range(4):
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=int(self.grpo_cfg.get("max_new_tokens", 220)),
                        do_sample=True,
                        temperature=float(self.grpo_cfg.get("temperature", 0.9)),
                        logits_processor=self._latin_processor,
                    )
                    completion_ids = trim_completion_ids(
                        [int(token_id) for token_id in output_ids[0, prompt_len:].tolist()],
                        eos_id=tokenizer.eos_token_id,
                        pad_id=tokenizer.pad_token_id,
                    )
                    text = self.processor.decode(
                        completion_ids, skip_special_tokens=True
                    ).strip()
                    if self._caption_ready(text):
                        break
                captions.append(text)
                self._sampled_captions.append(text)
                self._sampled_ids.append(completion_ids)
        torch.cuda.empty_cache()
        return captions

    def greedy_caption(self, record: dict[str, Any]) -> str:
        import torch

        image = self._load_image(record)
        prompt_text = self._prompt_text(image, record["prompt"])
        inputs = self.processor(text=[prompt_text], images=[image], return_tensors="pt").to(
            self.device
        )
        self._eval_mode()
        prompt_len = inputs["input_ids"].shape[1]
        tokenizer = self.processor.tokenizer
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                **greedy_generation_kwargs(
                    max_new_tokens=int(self.grpo_cfg.get("max_new_tokens", 220)),
                    logits_processor=self._latin_processor,
                ),
            )
        completion_ids = trim_completion_ids(
            [int(token_id) for token_id in output_ids[0, prompt_len:].tolist()],
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
        )
        return self.processor.decode(completion_ids, skip_special_tokens=True).strip()

    def _caption_token_ids(self, caption: str, index: int | None = None) -> list[int]:
        if (
            index is not None
            and 0 <= index < len(self._sampled_ids)
            and index < len(self._sampled_captions)
            and self._sampled_captions[index] == caption
            and self._sampled_ids[index]
        ):
            return list(self._sampled_ids[index])
        tokenizer = self.processor.tokenizer
        encoded = tokenizer(caption, add_special_tokens=False)["input_ids"]
        return with_eos(list(encoded), tokenizer.eos_token_id)

    def _inputs_with_caption(
        self,
        record: dict[str, Any],
        caption: str,
        index: int | None = None,
    ) -> tuple[Any, int]:
        import torch

        image = self._load_image(record)
        prompt_text = self._prompt_text(image, record["prompt"])
        prompt_inputs = self.processor(
            text=[prompt_text], images=[image], return_tensors="pt"
        )
        prompt_len = int(prompt_inputs["input_ids"].shape[1])
        extra = torch.tensor(
            [self._caption_token_ids(caption, index=index)],
            dtype=prompt_inputs["input_ids"].dtype,
        )
        inputs = dict(prompt_inputs)
        inputs["input_ids"] = torch.cat([prompt_inputs["input_ids"], extra], dim=1)
        extra_len = int(extra.shape[1])
        for key in SEQUENCE_KEYS:
            if key not in prompt_inputs:
                continue
            pad_value = 1 if key == "attention_mask" else 0
            pad = torch.full(
                (prompt_inputs[key].shape[0], extra_len),
                pad_value,
                dtype=prompt_inputs[key].dtype,
            )
            inputs[key] = torch.cat([prompt_inputs[key], pad], dim=1)
        return inputs, prompt_len

    def completion_logprobs(self, record: dict[str, Any], captions: list[str]) -> Any:
        import torch

        values = []
        # Score one caption at a time. A batch of eight museum images fills a 24 GB GPU.
        use_sampled = captions == self._sampled_captions
        for index, caption in enumerate(captions):
            inputs, prompt_len = self._inputs_with_caption(
                record,
                caption,
                index=index if use_sampled else None,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            start = max(prompt_len - 1, 0)
            outputs = self.model(**inputs)
            logits = outputs.logits[:, :-1, :]
            labels = inputs["input_ids"][:, 1:]
            logprobs = torch.log_softmax(logits, dim=-1)
            token_logprobs = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            mask = torch.zeros_like(token_logprobs)
            mask[:, start:] = 1
            if "attention_mask" in inputs:
                mask = mask * inputs["attention_mask"][:, 1:]
            denom = mask.sum(dim=-1).clamp_min(1.0)
            values.append(((token_logprobs * mask).sum(dim=-1) / denom)[0])
        return torch.stack(values)

    def completion_logprob(
        self,
        record: dict[str, Any],
        caption: str,
        index: int | None = None,
    ) -> Any:
        import torch

        inputs, prompt_len = self._inputs_with_caption(record, caption, index=index)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        start = max(prompt_len - 1, 0)
        outputs = self.model(**inputs)
        logits = outputs.logits[:, :-1, :]
        labels = inputs["input_ids"][:, 1:]
        logprobs = torch.log_softmax(logits, dim=-1)
        token_logprobs = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        mask = torch.zeros_like(token_logprobs)
        mask[:, start:] = 1
        if "attention_mask" in inputs:
            mask = mask * inputs["attention_mask"][:, 1:]
        denom = mask.sum(dim=-1).clamp_min(1.0)
        return ((token_logprobs * mask).sum(dim=-1) / denom)[0]

    def score(self, record: dict[str, Any], captions: list[str]) -> tuple[list[ScoredCaption], list[float], float]:
        image = self._load_image(record)

        def english_fn(text: str) -> float:
            if self.judge is not None and not self.skip_judge:
                return self.judge.english(image, text)
            return heuristic_english_score(
                text,
                min_words=self.reward_cfg.min_words,
                max_words=self.reward_cfg.max_words,
            )

        def cycle_fn(img: Any, text: str) -> float:
            if self.skip_cycle or self.cycle_fn is None:
                return 0.0
            return float(self.cycle_fn(img, text))

        def precision_fn(img: Any, text: str) -> float:
            if self.skip_judge or self.judge is None:
                return 0.0
            return float(self.judge.precision(img, text))

        scored, advantages = score_group(
            image,
            captions,
            config=self.reward_cfg,
            english_fn=english_fn,
            cycle_fn=cycle_fn,
            precision_fn=precision_fn,
        )
        self._attach_score_details(image, scored)
        if any(item.judge_parse_ok is False for item in scored):
            advantages = advantages_from_scored(scored, self.reward_cfg)
        return scored, advantages, mean_group_reward(scored, self.reward_cfg.weights)

    def _attach_score_details(self, image: Any, scored: list[ScoredCaption]) -> None:
        cycle_prompts = getattr(self.cycle_fn, "cycle_prompts", None) or {}
        visible_prompt = getattr(self.cycle_fn, "visible_prompt", None)
        for item in scored:
            if item.text in cycle_prompts:
                item.cycle_prompt = str(cycle_prompts[item.text])
            elif item.gated:
                # Cycle was skipped. Do not reuse the previous image's prompt.
                item.cycle_prompt = ""
            elif callable(visible_prompt):
                item.cycle_prompt = str(visible_prompt(item.text))
            else:
                item.cycle_prompt = ""
            if self.judge is None or self.skip_judge:
                continue
            parsed = self.judge.judge(image, item.text)
            item.judge_json = {
                key: parsed.get(key)
                for key in (
                    "atomic_assertions",
                    "clarity_score",
                    "fluency_score",
                    "coherency_score",
                    "parse_ok",
                    "parse_error",
                    "parse_attempts",
                    "raw_payload",
                )
                if key in parsed
            }
            item.judge_raw = parsed.get("raw_payload")
            item.atomic_assertions = list(parsed.get("atomic_assertions") or [])
            item.judge_parse_ok = bool(parsed.get("parse_ok", True))
            item.judge_parse_error = parsed.get("parse_error")
            if item.judge_parse_ok is False:
                item.english = 0.0
                item.cycle = 0.0
                item.precision = 0.0
                item.gated = True

    def _caption_metrics_row(
        self,
        record: dict[str, Any],
        caption: str,
        scored: ScoredCaption,
        reward: float,
    ) -> dict[str, Any]:
        return {
            "object_id": record.get("object_id"),
            "caption": caption,
            "english": scored.english,
            "cycle": scored.cycle,
            "precision": scored.precision,
            "gated": scored.gated,
            "reward": reward,
            "cycle_prompt": scored.cycle_prompt,
            "judge_json": scored.judge_json,
            "judge_raw": scored.judge_raw,
            "atomic_assertions": scored.atomic_assertions,
            "judge_parse_ok": scored.judge_parse_ok,
            "judge_parse_error": scored.judge_parse_error,
        }

    def update(self, record: dict[str, Any], captions: list[str], advantages: list[float]) -> dict[str, float]:
        import torch

        kl_beta = float(self.grpo_cfg.get("kl_beta", 0.0))
        if kl_beta:
            raise RuntimeError(
                "kl_beta is set, but this trainer has no frozen reference model yet. Use kl_beta: 0.0."
            )

        # Dropout must stay off for both old and new logprobs, or the GRPO ratio is noise.
        self._update_mode()
        with torch.no_grad():
            old = self.completion_logprobs(record, captions).detach()
        torch.cuda.empty_cache()
        clip_eps = float(self.grpo_cfg["clip_eps"])
        self.optimizer.zero_grad(set_to_none=True)
        new_values = []
        loss_value = 0.0
        for index, (caption, old_logprob, advantage) in enumerate(
            zip(captions, old, advantages, strict=True)
        ):
            new_logprob = self.completion_logprob(record, caption, index=index)
            ratio = torch.exp(new_logprob - old_logprob)
            unclipped = ratio * advantage
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
            caption_loss = -torch.minimum(unclipped, clipped) / len(captions)
            caption_loss.backward()
            new_values.append(float(new_logprob.detach().cpu()))
            loss_value += float(caption_loss.detach().cpu())
        self.optimizer.step()
        self._eval_mode()
        new = torch.tensor(new_values, device=old.device, dtype=old.dtype)
        loss = torch.tensor(loss_value, device=old.device, dtype=old.dtype)

        stats = grpo_clip_loss(
            [float(value) for value in new.detach().cpu()],
            [float(value) for value in old.cpu()],
            advantages,
            clip_eps=clip_eps,
            kl_beta=0.0,
        )
        stats["loss"] = float(loss.detach().cpu())
        return stats

    def evaluate(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            return {"val_reward": 0.0, "val_english_pass": 0.0, "val_captions": []}
        rewards = []
        passes = []
        captions = []
        for record in records:
            caption = self.greedy_caption(record)
            scored, _, group_reward = self.score(record, [caption])
            rewards.append(group_reward)
            passes.append(0.0 if scored[0].gated else 1.0)
            captions.append(self._caption_metrics_row(record, caption, scored[0], group_reward))
        return {
            "val_reward": float(sum(rewards) / len(rewards)),
            "val_english_pass": float(sum(passes) / len(passes)),
            "val_captions": captions,
        }

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.processor.save_pretrained(out_dir)


def upload_run_to_hub(out_path: Path, repo_id: str, summary: dict[str, Any]) -> None:
    """Upload the best checkpoint plus start/last/final backups and run metrics."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, exist_ok=True, private=True)
    best_dir = out_path / "best"
    if best_dir.is_dir():
        api.upload_folder(folder_path=str(best_dir), repo_id=repo_id)
    summary["hub_repo"] = repo_id
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name in ("metrics.jsonl", "summary.json"):
        path = out_path / name
        if path.exists():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=f"run/{name}",
                repo_id=repo_id,
            )
    for name in ("start", "last", "final"):
        folder = out_path / name
        if folder.is_dir():
            api.upload_folder(
                folder_path=str(folder),
                path_in_repo=f"run/{name}",
                repo_id=repo_id,
            )


def train_paper1(
    *,
    config_path: str = "configs/paper1.yaml",
    train_manifest: str = "data/paper1/manifests/train.jsonl",
    val_manifest: str = "data/paper1/manifests/val.jsonl",
    out_dir: str = "outputs/paper1/train",
    debug: bool = False,
    max_steps: int | None = None,
    skip_cycle: bool = False,
    skip_judge: bool = False,
    push_to_hub: str | None = None,
) -> dict[str, Any]:
    """Paper 1 GRPO loop. Runs on a CUDA GPU and writes checkpoints plus metrics."""
    require_train_stack()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Paper 1 GRPO needs a CUDA GPU for rollouts, CycleCap reconstruction, and judge scoring."
        )

    cfg = load_config(config_path)
    reward_cfg = reward_config_from_yaml(cfg)
    grpo_cfg = dict(cfg["grpo"])
    model_name = cfg["debug_policy_model"] if debug else cfg["policy_model"]
    require_training_models(
        cfg, debug=debug, skip_cycle=skip_cycle, skip_judge=skip_judge
    )
    device = "cuda"

    train_path = Path(train_manifest)
    val_path = Path(val_manifest)
    if not train_path.exists():
        raise RuntimeError(f"missing training manifest: {train_path}")
    if not val_path.exists():
        raise RuntimeError(f"missing validation manifest: {val_path}")

    train_records = read_jsonl(train_path)
    val_records = read_jsonl(val_path)
    if not train_records:
        raise RuntimeError(f"no training records in {train_manifest}")
    val_records = select_val_records(
        val_records,
        debug=debug,
        val_limit=grpo_cfg.get("val_limit"),
    )
    if not val_records:
        raise RuntimeError(f"no validation records in {val_manifest}")

    steps = max_steps or int(grpo_cfg.get("max_steps") or (int(grpo_cfg["epochs"]) * len(train_records)))
    eval_every = int(grpo_cfg.get("eval_every", 4))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_path = out_path / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    cycle = None if skip_cycle else CycleScorer(str(cfg["text_to_image_model"]), device=device, seed=int(cfg["seed"]))
    judge = None if skip_judge else JudgeScorer(str(cfg["judge_model"]), device=device)
    trainer = PolicyTrainer(
        model_name=str(model_name),
        reward_cfg=reward_cfg,
        grpo_cfg=grpo_cfg,
        device=device,
        cycle_fn=cycle,
        judge=judge,
        skip_cycle=skip_cycle,
        skip_judge=skip_judge,
    )
    stopper = EarlyStopping(
        patience=int(grpo_cfg.get("patience", 3)),
        min_delta=float(grpo_cfg.get("min_delta", 0.005)),
        english_floor=float(grpo_cfg.get("stop_english_floor", 0.5)),
        max_steps=steps,
    )

    def log_fn(row: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        printable = {
            key: row[key]
            for key in row
            if key not in {"captions", "advantages", "val_captions", "scores"}
        }
        print(json.dumps(printable), flush=True)
        captions = row.get("captions") or []
        advantages = row.get("advantages") or []
        if captions:
            best_index = 0
            if advantages and len(advantages) == len(captions):
                best_index = max(range(len(captions)), key=lambda i: float(advantages[i]))
            preview = str(captions[best_index]).replace("\n", " ")[:160]
            print(f"  caption: {preview}", flush=True)
        val_captions = row.get("val_captions") or []
        if val_captions:
            preview = str(val_captions[0].get("caption", "")).replace("\n", " ")[:160]
            print(f"  val caption: {preview}", flush=True)
        if "val_reward" in row:
            trainer.save(out_path / "last")
            # Save best only on a real new best step. A later eval can match the
            # start score without beating min_delta, and that must not replace best/.
            if int(row.get("step", -1)) == int(stopper.best_step):
                trainer.save(out_path / "best")

    start_metrics = trainer.evaluate(val_records)
    trainer.save(out_path / "start")
    stopper.seed(step=0, val_reward=float(start_metrics["val_reward"]))
    log_fn(
        {
            "step": 0,
            "stop_reason": "start",
            "best_val_reward": stopper.best_metric,
            **start_metrics,
        }
    )

    result = run_training_loop(
        train_records,
        val_records,
        sample_fn=trainer.sample_group,
        score_fn=trainer.score,
        update_fn=trainer.update,
        eval_fn=trainer.evaluate,
        stopper=stopper,
        max_steps=steps,
        eval_every=eval_every,
        log_fn=log_fn,
    )
    trainer.save(out_path / "final")
    summary = {
        "model": model_name,
        "steps": result["steps"],
        "stop_reason": result["stop_reason"],
        "best_val_reward": result["best_val_reward"],
        "best_step": result["best_step"],
        "skip_cycle": skip_cycle,
        "skip_judge": skip_judge,
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if push_to_hub:
        upload_run_to_hub(out_path, push_to_hub, summary)

    print(json.dumps(summary, indent=2))
    return summary


def summarize_eval_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average the stored per-image validation scores."""
    if not rows:
        raise RuntimeError("no validation scores to summarize")
    n = len(rows)
    return {
        "n_scored": n,
        "val_reward": float(sum(float(row["reward"]) for row in rows) / n),
        "val_english_pass": float(sum(0.0 if row.get("gated") else 1.0 for row in rows) / n),
        "val_english": float(sum(float(row["english"]) for row in rows) / n),
        "val_cycle": float(sum(float(row["cycle"]) for row in rows) / n),
        "val_precision": float(sum(float(row["precision"]) for row in rows) / n),
    }


def eval_untrained_val(
    *,
    config_path: str = "configs/paper1.yaml",
    val_manifest: str = "data/paper1/manifests/val.jsonl",
    out_dir: str = "outputs/paper1/train",
    debug: bool = False,
    skip_cycle: bool = False,
    skip_judge: bool = False,
) -> dict[str, Any]:
    """Score the untrained policy on validation. Does not train or update LoRA."""
    require_train_stack()
    import time

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Paper 1 validation needs a CUDA GPU for greedy captions, CycleCap, and judge scoring."
        )

    cfg = load_config(config_path)
    reward_cfg = reward_config_from_yaml(cfg)
    grpo_cfg = dict(cfg["grpo"])
    model_name = cfg["debug_policy_model"] if debug else cfg["policy_model"]
    require_training_models(cfg, debug=debug, skip_cycle=skip_cycle, skip_judge=skip_judge)

    val_path = Path(val_manifest)
    if not val_path.exists():
        raise RuntimeError(f"missing validation manifest: {val_path}")
    val_records = select_val_records(
        read_jsonl(val_path),
        debug=debug,
        val_limit=grpo_cfg.get("val_limit"),
    )
    if not val_records:
        raise RuntimeError(f"no validation records in {val_manifest}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_path = out_path / "metrics.jsonl"
    done: dict[int, dict[str, Any]] = {}
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "object_id" in row and "reward" in row:
                done[int(row["object_id"])] = row

    cycle = None if skip_cycle else CycleScorer(str(cfg["text_to_image_model"]), device="cuda", seed=int(cfg["seed"]))
    judge = None if skip_judge else JudgeScorer(str(cfg["judge_model"]), device="cuda")
    trainer = PolicyTrainer(
        model_name=str(model_name),
        reward_cfg=reward_cfg,
        grpo_cfg=grpo_cfg,
        device="cuda",
        cycle_fn=cycle,
        judge=judge,
        skip_cycle=skip_cycle,
        skip_judge=skip_judge,
    )
    trainer._eval_mode()

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with metrics_path.open("a", encoding="utf-8") as handle:
        for index, record in enumerate(val_records, start=1):
            object_id = int(record["object_id"])
            if object_id in done:
                rows.append(done[object_id])
                continue
            image_started = time.perf_counter()
            caption = trainer.greedy_caption(record)
            scored, _, group_reward = trainer.score(record, [caption])
            row = trainer._caption_metrics_row(record, caption, scored[0], group_reward)
            row["seconds"] = round(time.perf_counter() - image_started, 3)
            row["index"] = index
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            handle.flush()
            rows.append(row)
            print(
                json.dumps(
                    {
                        "index": index,
                        "n": len(val_records),
                        "object_id": object_id,
                        "reward": group_reward,
                        "english": scored[0].english,
                        "cycle": scored[0].cycle,
                        "precision": scored[0].precision,
                        "gated": scored[0].gated,
                        "seconds": row["seconds"],
                    }
                ),
                flush=True,
            )

    summary = {
        "model": model_name,
        "prompt": cfg["prompt"],
        "trained": False,
        "skip_cycle": skip_cycle,
        "skip_judge": skip_judge,
        "weights": dict(reward_cfg.weights),
        "n_val": len(val_records),
        "complete": len(rows) == len(val_records),
        "seconds": round(time.perf_counter() - started, 3),
        **summarize_eval_rows(rows),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["complete"]:
        raise RuntimeError(
            f"scored {summary['n_scored']} of {summary['n_val']} validation images"
        )
    return summary

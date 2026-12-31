from __future__ import annotations

import argparse
import json
from pathlib import Path

from mendel.baseline import run_baseline
from mendel.config import load_config
from mendel.data import iter_met_rows, read_jsonl, write_jsonl
from mendel.metrics import score_caption_row, summarize_scores
from mendel.prepare import prepare_split_file
from mendel.rewards import RewardConfig, score_group
from mendel.splits import build_split_records
from mendel.train import eval_untrained_val, train_paper1
from mendel.vast_job import run_vast_cleanup, run_vast_train


def build_splits(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build label-free Met image splits.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--out", default="data/splits")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    rows = list(iter_met_rows(limit=args.limit))
    splits = build_split_records(
        rows,
        seed=int(cfg["seed"]),
        train=float(cfg["split"]["train"]),
        val=float(cfg["split"]["val"]),
        prompt=str(cfg["prompt"]),
    )
    out_dir = Path(args.out)
    for name, records in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", records)
        print(f"{name}: {len(records)}")


def _prepare_manifests(
    *,
    splits: str,
    images: str,
    out: str,
    limits: dict[str, int | None],
) -> None:
    image_dir = Path(images)
    for name, limit in limits.items():
        records = prepare_split_file(
            Path(splits) / f"{name}.jsonl",
            image_dir,
            Path(out) / f"{name}.jsonl",
            limit=limit,
        )
        print(f"{name}: {len(records)} images")


def prepare_pilot(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download a Paper 1 pilot image set.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--splits", default="data/paper1/splits")
    parser.add_argument("--images", default="data/paper1/images")
    parser.add_argument("--out", default="data/paper1/manifests")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    _prepare_manifests(
        splits=args.splits,
        images=args.images,
        out=args.out,
        limits={
            "train": int(cfg["pilot"]["download_train"]),
            "val": int(cfg["pilot"]["download_val"]),
            "test": int(cfg["pilot"]["download_test"]),
        },
    )


def prepare(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the full Paper 1 train, validation, and test images.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--splits", default="data/paper1/splits")
    parser.add_argument("--images", default="data/paper1/images")
    parser.add_argument("--out", default="data/paper1/manifests")
    parser.add_argument(
        "--only",
        choices=["train", "val", "test"],
        default=None,
        help="Download one full split. The default downloads train, validation, and test.",
    )
    args = parser.parse_args(argv)
    load_config(args.config)
    limits = {"train": None, "val": None, "test": None}
    if args.only:
        limits = {args.only: None}
    _prepare_manifests(
        splits=args.splits,
        images=args.images,
        out=args.out,
        limits=limits,
    )


def evaluate(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score Paper 1 caption files locally.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--captions", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    scored = [
        score_caption_row(
            row,
            english_gate=float(cfg["reward"]["english_gate"]),
            min_words=int(cfg["reward"]["min_words"]),
            max_words=int(cfg["reward"]["max_words"]),
        )
        for row in read_jsonl(Path(args.captions))
    ]
    summary = summarize_scores(scored)
    payload = {"summary": summary, "items": scored}
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


def baseline(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the zero-shot Paper 1 baseline.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--manifest", default="data/paper1/manifests/test.jsonl")
    parser.add_argument("--out", default="outputs/paper1/baseline-test.jsonl")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model_name = cfg["debug_policy_model"] if args.debug else cfg["policy_model"]
    rows = run_baseline(Path(args.manifest), Path(args.out), model_name=str(model_name))
    print(f"wrote {len(rows)} captions to {args.out}")


def eval_val(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the untrained Paper 1 policy on validation.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--val-manifest", default="data/paper1/manifests/val.jsonl")
    parser.add_argument("--out", default="outputs/paper1/train")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--skip-cycle", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args(argv)
    eval_untrained_val(
        config_path=args.config,
        val_manifest=args.val_manifest,
        out_dir=args.out,
        debug=args.debug,
        skip_cycle=args.skip_cycle,
        skip_judge=args.skip_judge,
    )


def train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start Paper 1 GRPO training.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--train-manifest", default="data/paper1/manifests/train.jsonl")
    parser.add_argument("--val-manifest", default="data/paper1/manifests/val.jsonl")
    parser.add_argument("--out", default="outputs/paper1/train")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--skip-cycle", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--push-to-hub", default=None)
    args = parser.parse_args(argv)
    train_paper1(
        config_path=args.config,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        out_dir=args.out,
        debug=args.debug,
        max_steps=args.max_steps,
        skip_cycle=args.skip_cycle,
        skip_judge=args.skip_judge,
        push_to_hub=args.push_to_hub,
    )


def vast_train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rent a Vast GPU, train Paper 1, store results, destroy the instance.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--repo", default="https://github.com/monker490/mendel.git")
    parser.add_argument("--ref", default=None, help="Git branch or tag to clone. Defaults to the current branch.")
    parser.add_argument("--hub-repo", default="aryslansid/mendel-paper1")
    parser.add_argument("--debug", action="store_true", default=True)
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Use Qwen3-VL-8B-Instruct, the full unique-image splits, and a 64 GB GPU.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Step cap. Debug defaults to 8. --paper defaults to one epoch of the full train split.",
    )
    parser.add_argument("--skip-cycle", action="store_true", default=True)
    parser.add_argument("--skip-judge", action="store_true", default=True)
    parser.add_argument(
        "--cycle",
        action="store_true",
        help="Turn CycleCap on. The judge stays skipped unless --full-reward is set.",
    )
    parser.add_argument("--full-reward", action="store_true", help="Turn CycleCap and the judge on.")
    parser.add_argument("--yes", action="store_true", help="Actually rent the GPU. Without this flag the command is a dry run.")
    parser.add_argument("--keep-instance", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Score the untrained paper model on the full validation split. Does not train.",
    )
    args = parser.parse_args(argv)
    if args.eval_only:
        args.paper = True
        args.full_reward = True
    if args.paper:
        args.debug = False
    elif args.max_steps is None:
        args.max_steps = 8
    if args.full_reward:
        args.skip_cycle = False
        args.skip_judge = False
    elif args.cycle:
        args.skip_cycle = False
    run_vast_train(args)


def vast_cleanup(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Copy leftover Vast results and destroy a saved instance.")
    parser.add_argument("--yes", action="store_true", help="Copy results if needed, then destroy the saved instance.")
    args = parser.parse_args(argv)
    run_vast_cleanup(args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mendel Paper 1 commands")
    parser.add_argument(
        "command",
        choices=[
            "build-splits",
            "prepare-pilot",
            "prepare",
            "score-captions",
            "evaluate",
            "baseline",
            "eval-val",
            "train",
            "vast-train",
            "vast-cleanup",
        ],
    )
    args, rest = parser.parse_known_args(argv)
    commands = {
        "build-splits": build_splits,
        "prepare-pilot": prepare_pilot,
        "prepare": prepare,
        "score-captions": score_captions,
        "evaluate": evaluate,
        "baseline": baseline,
        "eval-val": eval_val,
        "train": train,
        "vast-train": vast_train,
        "vast-cleanup": vast_cleanup,
    }
    try:
        commands[args.command](rest)
    except (RuntimeError, TimeoutError) as exc:
        raise SystemExit(str(exc)) from exc


def score_captions(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a local caption group.")
    parser.add_argument("--config", default="configs/paper1.yaml")
    parser.add_argument("--captions", required=True, help="JSON list of caption strings")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    reward_cfg = RewardConfig(
        english_gate=float(cfg["reward"]["english_gate"]),
        min_words=int(cfg["reward"]["min_words"]),
        max_words=int(cfg["reward"]["max_words"]),
        length_ratio_low=float(cfg["reward"]["length_ratio_low"]),
        length_ratio_high=float(cfg["reward"]["length_ratio_high"]),
        weights=dict(cfg["reward"]["weights"]),
    )
    captions = json.loads(Path(args.captions).read_text(encoding="utf-8"))
    scored, advantages = score_group(image=None, captions=captions, config=reward_cfg)
    payload = {
        "advantages": advantages,
        "items": [item.__dict__ for item in scored],
    }
    print(json.dumps(payload, indent=2))

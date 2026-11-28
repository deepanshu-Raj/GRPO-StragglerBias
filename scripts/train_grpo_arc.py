#!/usr/bin/env python3
"""ARC-Challenge GRPO with matched constant-baseline selection."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import torch
import train_grpo_fixed_baseline as fb
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from train_grpo_full_finetune import (
    MAX_COMPLETION_TOKENS,
    MODEL,
    REVISION,
    G,
    StepMetrics,
    TimedGRPOTrainer,
    git_sha,
)
from train_grpo_online_correction import (
    METHODS,
    RUN_PREFIX,
    install_c4,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

from grpo_straggler_bias.arc import (
    arc_reward,
    prepare_arc_example,
)
from grpo_straggler_bias.online_correction import C4OnlineCorrection


def prepare_training_example(example, idx):
    ex = prepare_arc_example(example)

    return {
        "prompt": ex["prompt"],
        "dataset_idx": idx,
        "answer": json.dumps(
            {
                "answer": ex["answer"],
                "options": ex["options"],
            }
        ),
    }


def correctness_reward(completion, reference):
    ref = json.loads(reference)

    return arc_reward(
        completion,
        ref["answer"],
        ref["options"],
    )


def extract_reference_answer(reference):
    return json.loads(reference)["answer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-save", action="store_true")

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("Require steps >= 1")

    if not (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(including_emulation=False)
        and torch.cuda.device_count() == 1
    ):
        raise RuntimeError("Requires one native BF16 CUDA GPU")

    keep = 6
    baseline = 0.5
    wait_probability = 0.5
    c4_cap = 10.0
    c4_window = 20
    max_grad_norm = 1e9

    stem = RUN_PREFIX[args.method].format(eps=wait_probability)

    name = args.run_name or (f"arc_{stem}_constant_baseline_qwen2.5-1.5b_t1.0_seed{args.seed}")

    if "/" in name or name in (".", ".."):
        parser.error("Invalid run name")

    metrics = Path("results/metrics") / name
    out_dir = Path("checkpoints") / name

    metrics.mkdir(parents=True, exist_ok=True)

    if (metrics / "rollouts.jsonl").exists():
        raise FileExistsError(f"Existing rollout file: {metrics / 'rollouts.jsonl'}")

    dataset_path = Path("data/arc_challenge")

    dataset_revision = (dataset_path / "revision.txt").read_text().strip()

    raw = load_from_disk(str(dataset_path))["train"]

    train = raw.map(
        prepare_training_example,
        with_indices=True,
        remove_columns=raw.column_names,
    )

    # Reuse the existing recorder with ARC-specific rewards.
    # These replacements affect only this Python process.
    fb.correctness_reward = correctness_reward
    fb.extract_answer = extract_reference_answer

    model_path = snapshot_download(
        repo_id=MODEL,
        revision=REVISION,
        local_files_only=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        local_files_only=True,
    )

    config = GRPOConfig(
        output_dir=str(out_dir),
        seed=args.seed,
        data_seed=42,
        max_steps=args.steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-6,
        lr_scheduler_type="constant",
        bf16=True,
        gradient_checkpointing=True,
        num_generations=G,
        num_iterations=1,
        max_completion_length=MAX_COMPLETION_TOKENS,
        temperature=1.0,
        top_p=0.95,
        top_k=0,
        min_p=None,
        repetition_penalty=1.0,
        loss_type="dr_grpo",
        scale_rewards="none",
        beta=0.0,
        mask_truncated_completions=False,
        use_vllm=False,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="no",
        max_grad_norm=max_grad_norm,
        report_to="none",
    )

    if args.method == "c4":
        c4 = C4OnlineCorrection(
            G,
            keep,
            baseline=baseline,
            cap=c4_cap,
            window=c4_window,
        )

        install_c4(
            c4,
            metrics / "c4_raw_q.jsonl",
        )

    recorder = fb.FixedBaselineRecorder(
        metrics / "rollouts.jsonl",
        tokenizer,
        args.method,
        keep,
        baseline,
        wait_probability,
        args.seed,
    )

    def reward_fn(
        completions,
        answer,
        dataset_idx=None,
        completion_ids=None,
        trainer_state=None,
        **kwargs,
    ):
        return recorder.record(
            completions,
            answer,
            dataset_idx,
            completion_ids,
            trainer_state,
        )

    trainer = TimedGRPOTrainer(
        model=model,
        args=config,
        reward_funcs=reward_fn,
        train_dataset=train,
        processing_class=tokenizer,
        callbacks=[StepMetrics(metrics / "step_timing_memory.jsonl")],
    )

    trainer.rollout_timing_path = metrics / "generation_scoring_timing.jsonl"

    trainer.reward_recorder = recorder
    trainer.selection_policy = "fixed_baseline"

    total = sum(p.numel() for p in trainer.model.parameters())

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)

    if total != trainable:
        raise RuntimeError("Expected full-parameter training")

    run_config = {
        "started_utc": datetime.now(UTC).isoformat(),
        "entry_point": "scripts/train_grpo_arc.py",
        "dataset": "ARC-Challenge",
        "dataset_revision": dataset_revision,
        "split": "train",
        "train_examples": len(train),
        "arc_interface_sha256": hashlib.sha256(
            Path("src/grpo_straggler_bias/arc.py").read_bytes()
        ).hexdigest(),
        "model": MODEL,
        "revision": REVISION,
        "git_commit": git_sha(),
        "method": args.method,
        "num_generations": G,
        "keep": keep,
        "baseline_kind": "constant",
        "baseline": baseline,
        "wait_probability": (wait_probability if args.method == "occasional-full" else None),
        "c4": (
            {
                "cap": c4_cap,
                "window": c4_window,
                "include_current": False,
            }
            if args.method == "c4"
            else None
        ),
        "normalization": "constant G=8, dr_grpo",
        "max_completion_length": MAX_COMPLETION_TOKENS,
        "steps": args.steps,
        "seed": args.seed,
        "data_seed": 42,
        "recorder_seed": args.seed,
        "max_grad_norm": max_grad_norm,
        "learning_rate": 1e-6,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": 1.0,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "trainable_params": trainable,
        "saved_model": (None if args.no_save else str(out_dir / "final")),
        "all_eight_generated": True,
    }

    (metrics / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    print(
        f"{name}: method={args.method} seed={args.seed} trainable={trainable:,}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()

    result = trainer.train()

    if not args.no_save:
        trainer.save_model(str(out_dir / "final"))

    summary = dict(result.metrics)

    summary["cuda_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

    summary["cuda_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)

    summary["global_step"] = trainer.state.global_step

    (metrics / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        "TRAIN SUMMARY:",
        json.dumps(summary, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()

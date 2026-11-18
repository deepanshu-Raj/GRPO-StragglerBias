#!/usr/bin/env python3
"""Online full-parameter GRPO with matched constant-baseline selection.

Methods: full, shortest, random, occasional-full.
Every condition generates all G=8 completions and uses the same
constant baseline. No actual early-stopping speedup is measured.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

from grpo_straggler_bias.online_wait import fixed_baseline_advantages
from grpo_straggler_bias.rewards import correctness_reward, extract_answer
from train_grpo_full_finetune import (
    G,
    MAX_COMPLETION_TOKENS,
    MODEL,
    REVISION,
    StepMetrics,
    TimedGRPOTrainer,
    append_jsonl,
    git_sha,
    make_prompt,
)


class FixedBaselineRecorder:
    """Record exact rollout selection, weights, and applied advantages."""

    def __init__(
        self, output, tokenizer, method, keep,
        baseline, wait_probability, seed,
    ):
        self.path = output
        self.tokenizer = tokenizer
        self.method = method
        self.keep = G if method == "full" else keep
        self.baseline = baseline
        self.wait_probability = wait_probability
        self.rng = torch.Generator().manual_seed(seed + 1729)
        self.last_applied_advantages = None
        self.call_index = 0

        eos = tokenizer.eos_token_id
        self.eos_ids = set(
            eos if isinstance(eos, (list, tuple)) else [eos]
        )

    def record(
        self, completions, answer, dataset_idx,
        completion_ids, trainer_state,
    ):
        texts = [
            x[0]["content"] if isinstance(x, list) else x
            for x in completions
        ]
        n = len(texts)

        if dataset_idx is None or completion_ids is None:
            raise RuntimeError(
                "Exact dataset_idx and completion_ids required"
            )
        if (
            n == 0 or n % G
            or len(answer) != n
            or len(dataset_idx) != n
            or len(completion_ids) != n
        ):
            raise RuntimeError("Misaligned GRPO reward batch")

        for start in range(0, n, G):
            ids = dataset_idx[start:start + G]
            if len({int(x) for x in ids}) != 1:
                raise RuntimeError("Noncontiguous prompt group")

        rewards = [
            float(correctness_reward(x, y))
            for x, y in zip(texts, answer, strict=True)
        ]

        lengths = []
        for sample in completion_ids:
            ids = [int(token) for token in sample]
            lengths.append(
                len(ids)
                - int(bool(ids) and ids[-1] in self.eos_ids)
            )

        mask, adv, pi, weights, waits = fixed_baseline_advantages(
            torch.tensor(rewards, dtype=torch.float64).view(-1, G),
            torch.tensor(lengths, dtype=torch.long).view(-1, G),
            self.method,
            k=self.keep,
            baseline=self.baseline,
            wait_probability=self.wait_probability,
            generator=self.rng,
        )

        self.last_applied_advantages = (
            adv.flatten().to(torch.float32).detach()
        )

        mask = mask.flatten().tolist()
        adv = adv.flatten().tolist()
        pi = pi.flatten().tolist()
        weights = weights.flatten().tolist()

        for start in range(0, n, G):
            group_idx = start // G
            group_mean = sum(rewards[start:start + G]) / G

            for i in range(start, start + G):
                append_jsonl(
                    self.path,
                    {
                        "reward_batch_index": self.call_index,
                        "global_step_before_update": getattr(
                            trainer_state, "global_step", None
                        ),
                        "selection_policy": self.method,
                        "dataset_idx": int(dataset_idx[i]),
                        "completion_idx": i - start,
                        "length": int(lengths[i]),
                        "length_source": "completion_ids",
                        "reward": rewards[i],
                        "group_mean_reward": group_mean,
                        "advantage_baseline": "constant",
                        "baseline": self.baseline,
                        "advantage": rewards[i] - self.baseline,
                        "applied_advantage": adv[i],
                        "kept": bool(mask[i]),
                        "inclusion_probability": float(pi[i]),
                        "weight": float(weights[i]),
                        "waited_full_group": bool(waits[group_idx]),
                        "wait_probability": (
                            self.wait_probability
                            if self.method == "occasional-full"
                            else None
                        ),
                        "reference_answer": str(
                            extract_answer(answer[i])
                        ),
                        "completion": texts[i],
                    },
                )

        self.call_index += 1
        return rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("full", "shortest", "random", "occasional-full"),
        required=True,
    )
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--keep", type=int, default=6)
    parser.add_argument("--constant-baseline", type=float, default=0.5)
    parser.add_argument("--wait-prob", type=float, default=0.5)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    if args.steps < 1 or args.keep != 6:
        parser.error("Require steps >= 1 and keep = 6")
    if not 0 < args.wait_prob <= 1:
        parser.error("wait-prob must be in (0,1]")
    if not 0 <= args.constant_baseline <= 1:
        parser.error("constant-baseline must be in [0,1]")
    if "/" in args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be one directory name")
    if (
        not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("Requires one BF16-capable CUDA GPU")

    metrics = Path("results/metrics") / args.run_name
    checkpoint_dir = Path("checkpoints") / args.run_name
    metrics.mkdir(parents=True, exist_ok=True)

    if (metrics / "rollouts.jsonl").exists():
        raise FileExistsError(
            f"Existing rollout file: {metrics / 'rollouts.jsonl'}"
        )

    model_path = snapshot_download(
        repo_id=MODEL,
        revision=REVISION,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True
    )
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        local_files_only=True,
    )

    train = load_from_disk("data/gsm8k_main")["train"]
    train = train.map(
        lambda ex, idx: {
            "prompt": make_prompt(ex["question"]),
            "dataset_idx": idx,
        },
        with_indices=True,
        remove_columns=["question"],
    )

    config = GRPOConfig(
        output_dir=str(checkpoint_dir),
        seed=42,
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
        loss_type="dr_grpo",
        scale_rewards="none",
        beta=0.0,
        mask_truncated_completions=False,
        use_vllm=False,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="no" if args.no_save else "steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
    )

    recorder = FixedBaselineRecorder(
        metrics / "rollouts.jsonl",
        tokenizer,
        args.method,
        args.keep,
        args.constant_baseline,
        args.wait_prob,
        42,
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
        callbacks=[
            StepMetrics(metrics / "step_timing_memory.jsonl")
        ],
    )
    trainer.rollout_timing_path = (
        metrics / "generation_scoring_timing.jsonl"
    )
    trainer.reward_recorder = recorder

    # Forces TRL to use our calculated advantages even for full group.
    trainer.selection_policy = "fixed_baseline"

    total = sum(p.numel() for p in trainer.model.parameters())
    trainable = sum(
        p.numel()
        for p in trainer.model.parameters()
        if p.requires_grad
    )
    if total != trainable:
        raise RuntimeError("Expected full-parameter training")

    run_config = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "revision": REVISION,
        "git_commit": git_sha(),
        "method": args.method,
        "num_generations": G,
        "keep": args.keep,
        "baseline_kind": "constant",
        "baseline": args.constant_baseline,
        "wait_probability": (
            args.wait_prob
            if args.method == "occasional-full"
            else None
        ),
        "normalization": "constant G=8, dr_grpo",
        "max_completion_length": MAX_COMPLETION_TOKENS,
        "steps": args.steps,
        "seed": 42,
        "learning_rate": 1e-6,
        "gpu": torch.cuda.get_device_name(),
        "trainable_params": trainable,
        "checkpoints_enabled": not args.no_save,
        "all_eight_generated": True,
        "not_comparable_with_group_mean_baseline": True,
    }
    (metrics / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n"
    )

    print(
        f"Fixed-baseline {args.method}: "
        f"b={args.constant_baseline}, eps={args.wait_prob}, "
        f"trainable={trainable:,}/{total:,}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()

    summary = dict(result.metrics)
    summary["cuda_peak_allocated_gb"] = round(
        torch.cuda.max_memory_allocated() / 2**30, 3
    )
    summary["cuda_peak_reserved_gb"] = round(
        torch.cuda.max_memory_reserved() / 2**30, 3
    )
    summary["global_step"] = trainer.state.global_step

    (metrics / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(
        "TRAIN SUMMARY:",
        json.dumps(summary, indent=2),
        flush=True,
    )
    print("Checkpoint directory:", checkpoint_dir, flush=True)
    print("Metric directory:", metrics, flush=True)


if __name__ == "__main__":
    main()

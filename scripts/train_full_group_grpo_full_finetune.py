#!/usr/bin/env python3
"""Full-parameter GRPO on GSM8K: checkpoints and reproducible rollout logs.

This single-GPU training entry point matches the pilot's P2 prompt and the
10-step H100 benchmark. See evaluate_gsm8k.py for held-out evaluation.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from grpo_straggler_bias.rewards import correctness_reward, extract_answer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
G = 8
MAX_COMPLETION_TOKENS = 2048
RUN_NAME = "full_group_grpo_full_finetune_qwen2.5-1.5b_t1.0"

# Must remain identical to scripts/pilot_generation.py.
SYSTEM_PROMPT = (
    "You are a mathematics tutor solving grade-school word problems. "
    "First, show the arithmetic calculations needed to solve the problem. "
    "Explain each calculation in a short sentence. "
    "Do not skip directly to the final answer. "
    "After completing the calculations, end with a final line "
    "formatted exactly as: #### <number>. "
    "Do not write anything after that line."
)
EXAMPLE_QUESTION = (
    "Mia buys 3 packets of stickers. Each packet contains "
    "6 stickers. She gives away 4 stickers. "
    "How many stickers does Mia have left?"
)
EXAMPLE_SOLUTION = (
    "Mia buys 3 packets with 6 stickers each.\n"
    "The total is 3 * 6 = 18 stickers.\n"
    "She gives away 4, leaving 18 - 4 = 14 stickers.\n"
    "#### 14"
)


def make_prompt(question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_QUESTION},
        {"role": "assistant", "content": EXAMPLE_SOLUTION},
        {"role": "user", "content": question},
    ]


def git_sha():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def append_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class RolloutRecorder:
    """Record each scored completion; no changes to the reward definition."""

    def __init__(self, out: Path, tokenizer):
        self.path = out
        self.tokenizer = tokenizer
        self.call_index = 0
        eos = tokenizer.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        self.warned_fallback = False

    def record(self, completions, answer, dataset_idx, completion_ids, trainer_state):
        texts = [
            completion[0]["content"] if isinstance(completion, list) else completion
            for completion in completions
        ]
        n = len(texts)
        if dataset_idx is None:
            raise RuntimeError(
                "dataset_idx missing from reward arguments; cannot log provenance"
            )
        if len(answer) != n or len(dataset_idx) != n or n % G:
            raise RuntimeError("Reward batch is not aligned with complete G=8 groups")
        if any(
            len({int(x) for x in dataset_idx[start : start + G]}) != 1
            for start in range(0, n, G)
        ):
            raise RuntimeError(
                "GRPO group ordering not contiguous; refusing mislabeled logs"
            )
        if completion_ids is not None and len(completion_ids) != n:
            raise RuntimeError("completion_ids length does not match completions")

        rewards = [
            correctness_reward(text, reference)
            for text, reference in zip(texts, answer, strict=True)
        ]
        before_step = getattr(trainer_state, "global_step", None)
        for start in range(0, n, G):
            group_mean = sum(rewards[start : start + G]) / G
            for i in range(start, start + G):
                if completion_ids is None:
                    # Explicitly mark this as a fallback, not exact generated-token length.
                    ids = self.tokenizer.encode(texts[i], add_special_tokens=False)
                    source = "retokenized_fallback"
                    if not self.warned_fallback:
                        print(
                            "WARNING: TRL did not pass completion_ids; lengths retokenized",
                            flush=True,
                        )
                        self.warned_fallback = True
                else:
                    ids = [int(tok) for tok in completion_ids[i]]
                    source = "completion_ids"
                # Match the pilot's token-length convention (exclude trailing EOS).
                length = len(ids) - int(bool(ids) and ids[-1] in self.eos_ids)
                append_jsonl(
                    self.path,
                    {
                        "reward_batch_index": self.call_index,
                        "global_step_before_update": before_step,
                        "dataset_idx": int(dataset_idx[i]),
                        "completion_idx": i - start,
                        "length": length,
                        "length_source": source,
                        "reward": float(rewards[i]),
                        "group_mean_reward": group_mean,
                        "advantage": float(rewards[i] - group_mean),
                        "kept": True,
                        "weight": 1.0,
                        "reference_answer": str(extract_answer(answer[i])),
                        "completion": texts[i],
                    },
                )
        self.call_index += 1
        return rewards


class TimedGRPOTrainer(GRPOTrainer):
    """Time TRL's generation+scoring stage without changing training math.

    This method is private in TRL 1.17.1. Keep the dependency pinned.
    """

    def _generate_and_score_completions(self, inputs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = super()._generate_and_score_completions(inputs)
        torch.cuda.synchronize()
        append_jsonl(
            self.rollout_timing_path,
            {
                "reward_batch_index": self.reward_recorder.call_index - 1,
                "generation_and_scoring_s": round(time.perf_counter() - start, 4),
                "note": "Entire TRL generate-and-score method, not pure model.generate",
            },
        )
        return result


class StepMetrics(TrainerCallback):
    def __init__(self, path: Path):
        self.path = path
        self.start = None

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        append_jsonl(
            self.path,
            {
                "step": state.global_step,
                "step_wall_s": round(time.perf_counter() - self.start, 4)
                if self.start
                else None,
                "cuda_allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
                "cuda_peak_allocated_gb": round(
                    torch.cuda.max_memory_allocated() / 2**30, 3
                ),
                "cuda_peak_reserved_gb": round(
                    torch.cuda.max_memory_reserved() / 2**30, 3
                ),
            },
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Separate TRL metrics from timing lines for straightforward parsing.
        if logs:
            record = {"step": state.global_step}
            for key, value in logs.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    value = float(value)
                    if not (-float("inf") < value < float("inf")):
                        continue
                if isinstance(value, (str, int, float, bool)) or value is None:
                    record[key] = value
            append_jsonl(self.path.with_name("trainer_metrics.jsonl"), record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if "/" in args.run_name or args.run_name in (".", ".."):
        parser.error("--run-name must be a directory name, not a path")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("An H100 or another BF16-capable CUDA GPU is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This instrumented entry point assumes one GPU")

    output_dir = Path("checkpoints") / args.run_name
    metrics_dir = Path("results/metrics") / args.run_name
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume_from_checkpoint and (metrics_dir / "rollouts.jsonl").exists():
        raise FileExistsError(
            "Metrics already exist. Use a new --run-name or explicitly resume."
        )

    model_path = snapshot_download(
        repo_id=MODEL, revision=REVISION, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True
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
        output_dir=str(output_dir),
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
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
    )
    recorder = RolloutRecorder(metrics_dir / "rollouts.jsonl", tokenizer)

    def reward_fn(
        completions,
        answer,
        dataset_idx=None,
        completion_ids=None,
        trainer_state=None,
        **kwargs,
    ):
        return recorder.record(
            completions, answer, dataset_idx, completion_ids, trainer_state
        )

    callback = StepMetrics(metrics_dir / "step_timing_memory.jsonl")
    trainer = TimedGRPOTrainer(
        model=model,
        args=config,
        reward_funcs=reward_fn,
        train_dataset=train,
        processing_class=tokenizer,
        callbacks=[callback],
    )
    trainer.rollout_timing_path = metrics_dir / "generation_scoring_timing.jsonl"
    trainer.reward_recorder = recorder

    total = sum(p.numel() for p in trainer.model.parameters())
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    if total != trainable:
        raise RuntimeError(
            f"Expected full fine-tuning, but only {trainable}/{total} params trainable"
        )
    (metrics_dir / "run_config.json").write_text(
        json.dumps(
            {
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "model": MODEL,
                "revision": REVISION,
                "git_commit": git_sha(),
                "num_generations": G,
                "max_completion_length": MAX_COMPLETION_TOKENS,
                "trainable_params": trainable,
                "total_params": total,
                "gpu": torch.cuda.get_device_name(),
                "steps": args.steps,
                "resume_from": str(args.resume_from_checkpoint)
                if args.resume_from_checkpoint
                else None,
                "learning_rate": 1e-6,
                "seed": 42,
                "torch": torch.__version__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Full-parameter training: {trainable:,} of {total:,} parameters", flush=True)
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint)
        if args.resume_from_checkpoint
        else None
    )
    summary = dict(result.metrics)
    summary["cuda_peak_allocated_gb"] = round(
        torch.cuda.max_memory_allocated() / 2**30, 3
    )
    summary["cuda_peak_reserved_gb"] = round(
        torch.cuda.max_memory_reserved() / 2**30, 3
    )
    summary["global_step"] = trainer.state.global_step
    (metrics_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("TRAIN SUMMARY:", json.dumps(summary, indent=2), flush=True)
    print(f"Checkpoint directory: {output_dir}", flush=True)
    print(f"Metric directory: {metrics_dir}", flush=True)


if __name__ == "__main__":
    main()

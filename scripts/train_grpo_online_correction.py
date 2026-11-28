#!/usr/bin/env python3
"""Fixed-baseline online GRPO with two additions: the C4 method and a training seed.

[Aniket] Wraps Deepanshu's ``scripts/train_grpo_fixed_baseline.py`` WITHOUT editing it: its
recorder, reward function, trainer, prompt and GRPOConfig are reused, and only two things
differ.

* ``--method c4``: estimated, capped weighting (proposal C4) from
  ``grpo_straggler_bias.online_correction.C4OnlineCorrection``. It keeps the same responses
  as ``shortest``, uses KM q_hat over the previous 20 steps, cap 10, and the same constant
  baseline. It is dispatched by replacing the module-level ``fixed_baseline_advantages``
  name the recorder calls, so the recorder logs C4's mask, pi, weights and applied advantages
  in its usual rollouts.jsonl. C4's raw q_hat (before the cap) goes to c4_raw_q.jsonl.
* ``--seed``: the training seed (sampling) and the recorder's RNG (random-6 masks, ε-wait
  coins), both hard-coded to 42 in the original. ``data_seed`` is kept at 42 as in the
  original, but TRL 1.17.1's RepeatSampler shuffles prompts with ``args.seed``
  (grpo_trainer.py:1378), so the prompt order changes with ``--seed``. Runs with the same
  seed see the same prompt at each step (all five methods are paired within a seed);
  seed 42 reproduces the original runs' order.

Also:
* ``max_grad_norm`` (default 1e9 = no clipping; the original used the default 1.0, which
  never fired in its runs, max pre-clip norm 0.36);
* instead of Trainer checkpoints (weights plus optimizer), the final model alone is saved to
  checkpoints/<run>/final for evaluation with scripts/evaluate_gsm8k.py.

    python scripts/train_grpo_online_correction.py --method c4 --seed 43
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_grpo_fixed_baseline as fb  # noqa: E402  (Deepanshu's, unchanged)
from train_grpo_full_finetune import (  # noqa: E402
    MAX_COMPLETION_TOKENS,
    MODEL,
    REVISION,
    G,
    StepMetrics,
    TimedGRPOTrainer,
    append_jsonl,
    git_sha,
    make_prompt,
)

from grpo_straggler_bias.online_correction import C4OnlineCorrection  # noqa: E402

METHODS = ("full", "shortest", "random", "occasional-full", "c4")
RUN_PREFIX = {
    "full": "full_group",
    "shortest": "shortest6",
    "random": "random6",
    "occasional-full": "occasional_full_group_eps{eps:g}",
    "c4": "c4_km_cap10",
}


def run_name(method: str, seed: int, eps: float) -> str:
    stem = RUN_PREFIX[method].format(eps=eps)
    return f"{stem}_constant_baseline_qwen2.5-1.5b_t1.0_seed{seed}_rcc"


def install_c4(c4: C4OnlineCorrection, log_path: Path) -> None:
    """Route method "c4" through C4OnlineCorrection; other methods are untouched."""
    original = fb.fixed_baseline_advantages

    def dispatch(rewards, lengths, method, **kwargs):
        if method != "c4":
            return original(rewards, lengths, method, **kwargs)
        out = c4(rewards, lengths)
        append_jsonl(
            log_path,
            {
                "call": dispatch.calls,
                "raw_q": [
                    [None if q != q else float(q) for q in row] for row in c4.last_raw_q.tolist()
                ],
                "buffer_steps": len(c4.estimator),
                "used_current": c4.estimator.last_used_current,
            },
        )
        dispatch.calls += 1
        return out

    dispatch.calls = 0
    fb.fixed_baseline_advantages = dispatch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--keep", type=int, default=6)
    p.add_argument("--constant-baseline", type=float, default=0.5)
    p.add_argument("--wait-prob", type=float, default=0.5)
    p.add_argument("--c4-cap", type=float, default=10.0)
    p.add_argument("--c4-window", type=int, default=20)
    p.add_argument("--max-grad-norm", type=float, default=1e9)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()
    if args.steps < 1 or args.keep != 6:
        p.error("Require steps >= 1 and keep = 6")
    if not 0 < args.wait_prob <= 1 or not 0 <= args.constant_baseline <= 1:
        p.error("wait-prob in (0,1], constant-baseline in [0,1]")
    if not (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(including_emulation=False)
        and torch.cuda.device_count() == 1
    ):
        raise RuntimeError("Requires one GPU with native BF16")

    name = args.run_name or run_name(args.method, args.seed, args.wait_prob)
    metrics = Path("results/metrics") / name
    out_dir = Path("checkpoints") / name
    metrics.mkdir(parents=True, exist_ok=True)
    if (metrics / "rollouts.jsonl").exists():
        raise FileExistsError(f"Existing rollout file: {metrics / 'rollouts.jsonl'}")

    model_path = snapshot_download(repo_id=MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True
    )

    train = load_from_disk("data/gsm8k_main")["train"]
    train = train.map(
        lambda ex, idx: {"prompt": make_prompt(ex["question"]), "dataset_idx": idx},
        with_indices=True,
        remove_columns=["question"],
    )

    config = GRPOConfig(  # identical to train_grpo_fixed_baseline.py except seed/clip/saving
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
        loss_type="dr_grpo",
        scale_rewards="none",
        beta=0.0,
        mask_truncated_completions=False,
        use_vllm=False,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="no",
        max_grad_norm=args.max_grad_norm,
        report_to="none",
    )

    if args.method == "c4":
        c4 = C4OnlineCorrection(
            G,
            args.keep,
            baseline=args.constant_baseline,
            cap=args.c4_cap,
            window=args.c4_window,
        )
        install_c4(c4, metrics / "c4_raw_q.jsonl")
    recorder = fb.FixedBaselineRecorder(
        metrics / "rollouts.jsonl",
        tokenizer,
        args.method,
        args.keep,
        args.constant_baseline,
        args.wait_prob,
        args.seed,
    )

    def reward_fn(
        completions, answer, dataset_idx=None, completion_ids=None, trainer_state=None, **kwargs
    ):
        return recorder.record(completions, answer, dataset_idx, completion_ids, trainer_state)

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
    trainer.selection_policy = "fixed_baseline"  # TRL uses the recorder's advantages

    total = sum(x.numel() for x in trainer.model.parameters())
    trainable = sum(x.numel() for x in trainer.model.parameters() if x.requires_grad)
    if total != trainable:
        raise RuntimeError("Expected full-parameter training")

    run_config = {
        "started_utc": datetime.now(UTC).isoformat(),
        "entry_point": "scripts/train_grpo_online_correction.py (wraps "
        "train_grpo_fixed_baseline.py unchanged)",
        "model": MODEL,
        "revision": REVISION,
        "git_commit": git_sha(),
        "method": args.method,
        "num_generations": G,
        "keep": args.keep,
        "baseline_kind": "constant",
        "baseline": args.constant_baseline,
        "wait_probability": args.wait_prob if args.method == "occasional-full" else None,
        "c4": (
            {"cap": args.c4_cap, "window": args.c4_window, "include_current": False}
            if args.method == "c4"
            else None
        ),
        "normalization": "constant G=8, dr_grpo",
        "max_completion_length": MAX_COMPLETION_TOKENS,
        "steps": args.steps,
        "seed": args.seed,
        "data_seed": 42,
        "recorder_seed": args.seed,
        "max_grad_norm": args.max_grad_norm,
        "learning_rate": 1e-6,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "trainable_params": trainable,
        "saved_model": str(out_dir / "final"),
        "all_eight_generated": True,
    }
    (metrics / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"{name}: method={args.method} seed={args.seed} trainable={trainable:,}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    trainer.save_model(str(out_dir / "final"))

    summary = dict(result.metrics)
    summary["cuda_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    summary["cuda_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    summary["global_step"] = trainer.state.global_step
    (metrics / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("TRAIN SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

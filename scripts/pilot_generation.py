#!/usr/bin/env python3
"""Reproducible GSM8K generation pilot for Qwen2.5 model comparisons."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.rewards import (
    correctness_reward,
    extract_completion_answer,
)

REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}

SYSTEM_PROMPT = (
    "You are a mathematics tutor solving grade-school word problems. "
    "First, show the arithmetic calculations needed to solve the problem. "
    "Explain each calculation in a short sentence. "
    "Do not skip directly to the final answer. "
    "After completing the calculations, end with a final line "
    "formatted exactly as: #### <number>. "
    "Do not write anything after that line."
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--prompts", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.temperature <= 0 or args.prompts < 1 or args.max_new_tokens < 1:
        parser.error("--temperature, --prompts, and --max-new-tokens must be positive")
    return args


def content_tokens(generated_ids, eos_ids):
    """Return output tokens without trailing EOS/padding, plus EOS indicator."""
    ids = generated_ids.tolist()
    for i, tok in enumerate(ids):
        if tok in eos_ids:
            return ids[:i], True
    return ids, False


def main():
    args = parse_args()
    revision = args.revision or REVISIONS.get(args.model)
    if not revision:
        raise ValueError("Supply a pinned --revision for this model")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this pilot")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    dataset = load_from_disk("data/gsm8k_main")["train"]
    if args.prompts > len(dataset):
        raise ValueError("--prompts exceeds available GSM8K training examples")
    indices = rng.permutation(len(dataset))[: args.prompts]

    model_path = snapshot_download(
        repo_id=args.model,
        revision=revision,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        .to("cuda")
        .eval()
    )

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.output_dir / "completions.jsonl"
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot: {output_file}")

    rewards_by_group = []
    records = []
    total_generation_s = 0.0
    torch.cuda.reset_peak_memory_stats()

    with output_file.open("x", encoding="utf-8") as handle:
        for prompt_idx, dataset_idx in enumerate(indices):
            example = dataset[int(dataset_idx)]
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Mia buys 3 packets of stickers. Each packet contains "
                        "6 stickers. She gives away 4 stickers. "
                        "How many stickers does Mia have left?"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Mia buys 3 packets with 6 stickers each.\n"
                        "The total is 3 * 6 = 18 stickers.\n"
                        "She gives away 4, leaving 18 - 4 = 14 stickers.\n"
                        "#### 14"
                    ),
                },
                {"role": "user", "content": example["question"]},
            ]
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )

            input_ids = (
                encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]
            ).to("cuda")

            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                sequences = model.generate(
                    input_ids,
                    do_sample=True,
                    num_return_sequences=8,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=0,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - start
            total_generation_s += elapsed_s

            group_rewards = []
            group_lengths = []
            group_truncated = 0
            new_sequences = sequences[:, input_ids.shape[-1] :]
            for completion_idx, generated in enumerate(new_sequences):
                token_ids, finished_eos = content_tokens(generated, eos_ids)
                completion = tokenizer.decode(token_ids, skip_special_tokens=True)
                length = len(token_ids)
                truncated = not finished_eos and length >= args.max_new_tokens
                reward = float(correctness_reward(completion, example["answer"]))

                record = {
                    "dataset_idx": int(dataset_idx),
                    "prompt_idx": prompt_idx,
                    "completion_idx": completion_idx,
                    "length": length,
                    "finished_eos": finished_eos,
                    "truncated": truncated,
                    "has_answer": extract_completion_answer(completion) is not None,
                    "reward": reward,
                    "elapsed_group_s": round(elapsed_s, 3),
                    "completion": completion,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)
                group_rewards.append(reward)
                group_lengths.append(length)
                group_truncated += int(truncated)

            handle.flush()
            rewards_by_group.append(group_rewards)
            print(
                f"[{prompt_idx + 1}/{args.prompts}] "
                f"median={np.median(group_lengths):g} "
                f"truncated={group_truncated}/8 "
                f"correct={sum(group_rewards):g}/8 "
                f"time={elapsed_s:.1f}s",
                flush=True,
            )

    lengths = np.array([record["length"] for record in records])
    summary = {
        "model": args.model,
        "revision": revision,
        "seed": args.seed,
        "prompts": args.prompts,
        "completions": len(records),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "length_percentiles": {
            str(percentile): float(np.percentile(lengths, percentile))
            for percentile in [50, 90, 95, 99]
        },
        "reward_rate": float(np.mean([r["reward"] for r in records])),
        "parseable_answer_rate": float(np.mean([r["has_answer"] for r in records])),
        "informative_group_rate": float(
            np.mean([0 < sum(group) < 8 for group in rewards_by_group])
        ),
        "cap_truncation_rates": {
            str(cap): float(np.mean(lengths >= cap)) for cap in [512, 1024, 1536, 2048]
        },
        "generation_time_s": round(total_generation_s, 3),
        "generated_tokens_per_s": round(float(lengths.sum() / total_generation_s), 2),
        "peak_cuda_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_cuda_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "gpu": torch.cuda.get_device_name(),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\nSUMMARY\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

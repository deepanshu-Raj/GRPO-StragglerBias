#!/usr/bin/env python3
"""ARC-Challenge generation pilot for cross-dataset validation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.arc import (
    arc_reward,
    extract_arc_answer,
    prepare_arc_example,
)

REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}

G = 8
K = 6


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--prompts", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.temperature <= 0 or args.prompts < 1 or args.max_new_tokens < 1:
        parser.error("Temperature, prompts, and token cap must be positive")

    return args


def content_tokens(generated_ids, eos_ids):
    ids = generated_ids.tolist()

    for i, tok in enumerate(ids):
        if tok in eos_ids:
            return ids[:i], True

    return ids, False


def selection_diagnostics(groups, seed):
    """Compare full-group and shortest-K selection on matched rollouts."""

    full_rewards = []
    short_rewards = []
    long_rewards = []
    short_lengths = []
    long_lengths = []
    informative_full = []
    informative_short = []
    deltas = []

    for group in groups:
        ranked = sorted(
            group,
            key=lambda r: (r["length"], r["completion_idx"]),
        )

        short = ranked[:K]
        long = ranked[K:]

        full_r = [r["reward"] for r in ranked]
        short_r = [r["reward"] for r in short]
        long_r = [r["reward"] for r in long]

        full_rewards.extend(full_r)
        short_rewards.extend(short_r)
        long_rewards.extend(long_r)

        short_lengths.extend(r["length"] for r in short)
        long_lengths.extend(r["length"] for r in long)

        informative_full.append(0 < sum(full_r) < G)
        informative_short.append(0 < sum(short_r) < K)

        deltas.append(np.mean(short_r) - np.mean(long_r))

    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas)

    samples = rng.choice(
        deltas,
        size=(5000, len(deltas)),
        replace=True,
    ).mean(axis=1)

    return {
        "full_reward_rate": float(np.mean(full_rewards)),
        "shortest_k_reward_rate": float(np.mean(short_rewards)),
        "longest_g_minus_k_reward_rate": float(np.mean(long_rewards)),
        "shortest_k_reward_shift_pp": float(100 * (np.mean(short_rewards) - np.mean(full_rewards))),
        "shortest_vs_longest_reward_gap_pp": float(100 * np.mean(deltas)),
        "reward_gap_95_ci_pp": [float(x) for x in 100 * np.percentile(samples, [2.5, 97.5])],
        "full_informative_group_rate": float(np.mean(informative_full)),
        "shortest_k_informative_group_rate": float(np.mean(informative_short)),
        "shortest_k_mean_length": float(np.mean(short_lengths)),
        "longest_g_minus_k_mean_length": float(np.mean(long_lengths)),
    }


def main():
    args = parse_args()

    revision = args.revision or REVISIONS.get(args.model)

    if not revision:
        raise ValueError("Supply a pinned model revision")

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rng = np.random.default_rng(args.seed)

    dataset_path = Path("data/arc_challenge")
    dataset = load_from_disk(str(dataset_path))["train"]
    dataset_revision = (dataset_path / "revision.txt").read_text().strip()

    if args.prompts > len(dataset):
        raise ValueError("Requested prompts exceed training-set size")

    indices = rng.permutation(len(dataset))[: args.prompts]

    model_path = snapshot_download(
        repo_id=args.model,
        revision=revision,
        local_files_only=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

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

    pad_id = tokenizer.pad_token_id

    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_file = args.output_dir / "completions.jsonl"

    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot: {output_file}")

    records = []
    groups = []
    total_generation_s = 0.0

    torch.cuda.reset_peak_memory_stats()

    with output_file.open("x", encoding="utf-8") as handle:
        for prompt_idx, dataset_idx in enumerate(indices):
            example = dataset[int(dataset_idx)]
            arc = prepare_arc_example(example)

            encoded = tokenizer.apply_chat_template(
                arc["prompt"],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )

            input_ids = (encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]).to(
                "cuda"
            )

            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.inference_mode():
                sequences = model.generate(
                    input_ids,
                    do_sample=True,
                    num_return_sequences=G,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=0,
                    min_p=None,
                    repetition_penalty=1.0,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                )

            torch.cuda.synchronize()

            elapsed_s = time.perf_counter() - start
            total_generation_s += elapsed_s

            group = []

            new_sequences = sequences[:, input_ids.shape[-1] :]

            for completion_idx, generated in enumerate(new_sequences):
                token_ids, finished_eos = content_tokens(
                    generated,
                    eos_ids,
                )

                completion = tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                )

                length = len(token_ids)

                truncated = not finished_eos and length >= args.max_new_tokens

                predicted_answer = extract_arc_answer(
                    completion,
                    arc["options"],
                )

                reward = arc_reward(
                    completion,
                    arc["answer"],
                    arc["options"],
                )

                record = {
                    "dataset_idx": int(dataset_idx),
                    "prompt_idx": prompt_idx,
                    "completion_idx": completion_idx,
                    "length": length,
                    "finished_eos": finished_eos,
                    "truncated": truncated,
                    "answer": arc["answer"],
                    "predicted_answer": predicted_answer,
                    "has_answer": predicted_answer is not None,
                    "reward": reward,
                    "elapsed_group_s": round(elapsed_s, 3),
                    "completion": completion,
                    "completion_ids": token_ids,
                    "eos_id": (int(generated[length].item()) if finished_eos else None),
                }

                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                records.append(record)
                group.append(record)

            handle.flush()
            groups.append(group)

            group_lengths = [r["length"] for r in group]
            group_rewards = [r["reward"] for r in group]

            print(
                f"[{prompt_idx + 1}/{args.prompts}] "
                f"median={np.median(group_lengths):g} "
                f"parsed={sum(r['has_answer'] for r in group)}/{G} "
                f"truncated={sum(r['truncated'] for r in group)}/{G} "
                f"correct={sum(group_rewards):g}/{G} "
                f"time={elapsed_s:.1f}s",
                flush=True,
            )

    lengths = np.asarray([r["length"] for r in records])

    summary = {
        "dataset": "allenai/ai2_arc",
        "dataset_config": "ARC-Challenge",
        "dataset_revision": dataset_revision,
        "split": "train",
        "model": args.model,
        "revision": revision,
        "seed": args.seed,
        "prompts": args.prompts,
        "group_size": G,
        "keep": K,
        "completions": len(records),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": 1.0,
        "mean_length": float(np.mean(lengths)),
        "std_length": float(np.std(lengths)),
        "mean_within_group_length_std": float(
            np.mean([np.std([r["length"] for r in group]) for group in groups])
        ),
        "length_percentiles": {str(p): float(np.percentile(lengths, p)) for p in [50, 90, 95, 99]},
        "reward_rate": float(np.mean([r["reward"] for r in records])),
        "parseable_answer_rate": float(np.mean([r["has_answer"] for r in records])),
        "truncation_rate": float(np.mean([r["truncated"] for r in records])),
        "selection_diagnostics": selection_diagnostics(
            groups,
            args.seed,
        ),
        "generation_time_s": round(total_generation_s, 3),
        "generated_tokens_per_s": round(
            float(lengths.sum() / total_generation_s),
            2,
        ),
        "peak_cuda_allocated_gb": round(
            torch.cuda.max_memory_allocated() / 2**30,
            3,
        ),
        "peak_cuda_reserved_gb": round(
            torch.cuda.max_memory_reserved() / 2**30,
            3,
        ),
        "gpu": torch.cuda.get_device_name(),
    }

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        "\nSUMMARY\n" + json.dumps(summary, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fixed-subset, deterministic GSM8K evaluation before or after GRPO training."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from train_grpo_full_finetune import MODEL, REVISION, make_prompt
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.rewards import correctness_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Trainer checkpoint directory; omitted = pinned base model",
    )
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=128)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()
    if min(args.examples, args.batch_size, args.max_new_tokens) < 1:
        parser.error("--examples, --batch-size, --max-new-tokens must all be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    records_path = Path(str(args.output_prefix) + "_completions.jsonl")
    summary_path = Path(str(args.output_prefix) + "_summary.json")
    records_path.parent.mkdir(parents=True, exist_ok=True)
    if records_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Evaluation output already exists; choose another --output-prefix"
        )

    base_path = snapshot_download(
        repo_id=MODEL, revision=REVISION, local_files_only=True
    )
    model_path = str(args.model_path) if args.model_path else base_path
    if args.model_path and not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)

    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    tokenizer.padding_side = "left"
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_id = tokenizer.eos_token_id
    eos_ids = set(eos_id if isinstance(eos_id, (list, tuple)) else [eos_id])
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
        .to("cuda")
        .eval()
    )

    test = load_from_disk("data/gsm8k_main")["test"]
    if args.skip < 0 or args.skip + args.examples > len(test):
        parser.error("skip + examples exceeds GSM8K test bounds")
    permutation = np.random.default_rng(args.seed).permutation(len(test))
    indices = permutation[args.skip:args.skip + args.examples]
    correct_count = 0
    all_lengths = []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    with records_path.open("x", encoding="utf-8") as handle:
        for offset in range(0, len(indices), args.batch_size):
            batch_indices = indices[offset : offset + args.batch_size]
            examples = [test[int(index)] for index in batch_indices]
            conversations = [make_prompt(ex["question"]) for ex in examples]
            encoded = tokenizer.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_tensors="pt",
                return_dict=True,
            ).to("cuda")
            prompt_width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                )
            completions = generated[:, prompt_width:]
            for index, ex, ids_tensor in zip(
                batch_indices, examples, completions, strict=True
            ):
                ids = [int(x) for x in ids_tensor.tolist()]
                # Remove all tokens after the first EOS and don't count EOS itself.
                eos_pos = next((j for j, tok in enumerate(ids) if tok in eos_ids), None)
                if eos_pos is not None:
                    ids = ids[:eos_pos]
                elif pad_id is not None and pad_id not in eos_ids:
                    while ids and ids[-1] == pad_id:
                        ids.pop()
                completion = tokenizer.decode(ids, skip_special_tokens=True)
                reward = correctness_reward(completion, ex["answer"])
                correct_count += int(reward)
                all_lengths.append(len(ids))
                handle.write(
                    json.dumps(
                        {
                            "dataset_idx": int(index),
                            "length": len(ids),
                            "reward": reward,
                            "completion": completion,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            handle.flush()
            print(
                f"evaluated={min(offset + args.batch_size, len(indices))}/{len(indices)} "
                f"correct={correct_count}",
                flush=True,
            )
    torch.cuda.synchronize()
    summary = {
        "source": str(args.model_path) if args.model_path else MODEL,
        "model_revision_if_base": REVISION if not args.model_path else None,
        "dataset": "GSM8K test",
        "seed": args.seed,
        "examples": int(args.examples),
        "permutation_skip": args.skip,
        "decoding": "greedy",
        "max_new_tokens": args.max_new_tokens,
        "correct": correct_count,
        "accuracy": correct_count / args.examples,
        "mean_completion_tokens": float(np.mean(all_lengths)),
        "runtime_s": round(time.perf_counter() - start, 2),
        "peak_cuda_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("EVALUATION SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

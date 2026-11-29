#!/usr/bin/env python3
"""Deterministic held-out ARC-Challenge evaluation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from train_grpo_full_finetune import MODEL, REVISION, git_sha
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.arc import (
    extract_arc_answer,
    prepare_arc_example,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=1172)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=2048)

    args = parser.parse_args()

    if min(args.examples, args.batch_size, args.max_new_tokens) < 1:
        parser.error("Examples, batch size and token cap must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    records_path = Path(str(args.output_prefix) + "_completions.jsonl")

    summary_path = Path(str(args.output_prefix) + "_summary.json")

    records_path.parent.mkdir(parents=True, exist_ok=True)

    if records_path.exists() or summary_path.exists():
        raise FileExistsError("Evaluation output already exists")

    dataset_path = Path("data/arc_challenge")

    dataset_revision = (dataset_path / "revision.txt").read_text().strip()

    test = load_from_disk(str(dataset_path))["test"]

    if args.examples > len(test):
        parser.error("Requested examples exceed test-set size")

    indices = np.random.default_rng(args.seed).permutation(len(test))[: args.examples]

    base_path = snapshot_download(
        repo_id=MODEL,
        revision=REVISION,
        local_files_only=True,
    )

    if args.model_path and not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)

    model_path = str(args.model_path) if args.model_path else base_path

    tokenizer = AutoTokenizer.from_pretrained(
        base_path,
        local_files_only=True,
    )

    tokenizer.padding_side = "left"

    pad_id = tokenizer.pad_token_id

    if pad_id is None:
        pad_id = tokenizer.eos_token_id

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

    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    correct_count = 0
    parsed_count = 0
    truncated_count = 0
    lengths = []

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with records_path.open("x", encoding="utf-8") as handle:
        for offset in range(0, len(indices), args.batch_size):
            batch_indices = indices[offset : offset + args.batch_size]

            examples = [prepare_arc_example(test[int(i)]) for i in batch_indices]

            conversations = [ex["prompt"] for ex in examples]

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
                    repetition_penalty=1.1,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                )

            completions = generated[:, prompt_width:]

            for index, ex, ids_tensor in zip(
                batch_indices,
                examples,
                completions,
                strict=True,
            ):
                ids = ids_tensor.tolist()

                eos_pos = next(
                    (j for j, tok in enumerate(ids) if tok in eos_ids),
                    None,
                )

                finished_eos = eos_pos is not None

                if finished_eos:
                    ids = ids[:eos_pos]

                elif pad_id is not None and pad_id not in eos_ids:
                    while ids and ids[-1] == pad_id:
                        ids.pop()

                truncated = not finished_eos and len(ids) >= args.max_new_tokens

                completion = tokenizer.decode(
                    ids,
                    skip_special_tokens=True,
                )

                prediction = extract_arc_answer(
                    completion,
                    ex["options"],
                )

                reward = float(prediction == ex["answer"])

                correct_count += int(reward)
                parsed_count += int(prediction is not None)
                truncated_count += int(truncated)
                lengths.append(len(ids))

                record = {
                    "dataset_idx": int(index),
                    "answer": ex["answer"],
                    "predicted_answer": prediction,
                    "has_answer": prediction is not None,
                    "length": len(ids),
                    "finished_eos": finished_eos,
                    "truncated": truncated,
                    "reward": reward,
                    "completion": completion,
                }

                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            handle.flush()

            print(
                f"evaluated={min(offset + args.batch_size, len(indices))}"
                f"/{len(indices)} "
                f"correct={correct_count} "
                f"parsed={parsed_count}",
                flush=True,
            )

    torch.cuda.synchronize()

    summary = {
        "source": str(args.model_path) if args.model_path else MODEL,
        "model_revision_if_base": REVISION if not args.model_path else None,
        "git_commit": git_sha(),
        "dataset": "ARC-Challenge test",
        "dataset_revision": dataset_revision,
        "arc_interface_sha256": hashlib.sha256(
            Path("src/grpo_straggler_bias/arc.py").read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "examples": len(indices),
        "batch_size": args.batch_size,
        "decoding": "greedy",
        "repetition_penalty": 1.1,
        "max_new_tokens": args.max_new_tokens,
        "correct": correct_count,
        "accuracy": correct_count / len(indices),
        "parseable_answer_rate": parsed_count / len(indices),
        "truncation_rate": truncated_count / len(indices),
        "mean_completion_tokens": float(np.mean(lengths)),
        "runtime_s": round(time.perf_counter() - start, 2),
        "gpu": torch.cuda.get_device_name(),
        "peak_cuda_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    }

    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        "EVALUATION SUMMARY:",
        json.dumps(summary, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()

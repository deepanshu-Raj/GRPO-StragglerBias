import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from grpo_straggler_bias.rewards import (
    correctness_reward,
    extract_completion_answer,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
CAPS = [512, 1024, 1536, 2048]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="results/metrics/s2_generation_pilot",
    )
    args = parser.parse_args()

    assert args.prompts > 0 and args.max_new_tokens > 0
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_from_disk("data/gsm8k_main")["train"]
    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(len(dataset))[: args.prompts]

    model_path = snapshot_download(
        MODEL_ID,
        revision=REVISION,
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

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    eos_ids = set(eos_ids)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    records = []

    with (output_dir / "completions.jsonl").open("w") as f:
        for prompt_idx, dataset_idx in enumerate(indices):
            example = dataset[int(dataset_idx)]

            messages = [
                {
                    "role": "system",
                    "content": (
                        "Solve grade-school mathematics problems with "
                        "step-by-step reasoning. Your final line must "
                        "contain exactly four hash symbols, a space, "
                        "and your numerical answer (for example: #### 5). "
                        "Do not include punctuation, Markdown formatting, "
                        "or additional text after the final answer."
                    ),
                },
                {
                    "role": "user",
                    "content": example["question"],
                },
            ]

            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")

            start = time.perf_counter()

            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    do_sample=True,
                    num_return_sequences=8,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=list(eos_ids),
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            generated = outputs[:, inputs["input_ids"].shape[1] :].cpu().tolist()

            for completion_idx, tokens in enumerate(generated):
                eos_position = next(
                    (j for j, token in enumerate(tokens) if token in eos_ids),
                    None,
                )

                finished = eos_position is not None
                length = eos_position + 1 if finished else len(tokens)
                text = tokenizer.decode(tokens[:length], skip_special_tokens=True)

                record = {
                    "dataset_idx": int(dataset_idx),
                    "prompt_idx": prompt_idx,
                    "completion_idx": completion_idx,
                    "length": length,
                    "finished_eos": finished,
                    "truncated": not finished,
                    "has_answer": extract_completion_answer(text) is not None,
                    "reward": correctness_reward(text, example["answer"]),
                    "elapsed_group_s": round(elapsed, 3),
                    "completion": text,
                }

                records.append(record)
                f.write(json.dumps(record) + "\n")

            f.flush()

            group = records[-8:]
            print(
                f"[{prompt_idx + 1}/{args.prompts}] "
                f"median={np.median([r['length'] for r in group]):.0f} "
                f"truncated={sum(r['truncated'] for r in group)}/8 "
                f"correct={sum(r['reward'] for r in group):.0f}/8 "
                f"time={elapsed:.1f}s",
                flush=True,
            )

    lengths = np.array([r["length"] for r in records])
    rewards = np.array([r["reward"] for r in records])

    summary = {
        "model": MODEL_ID,
        "revision": REVISION,
        "seed": args.seed,
        "prompts": args.prompts,
        "completions": len(records),
        "max_new_tokens": args.max_new_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "length_percentiles": {
            str(p): float(np.percentile(lengths, p)) for p in [50, 90, 95, 99]
        },
        "reward_rate": float(rewards.mean()),
        "parseable_answer_rate": float(np.mean([r["has_answer"] for r in records])),
        "informative_group_rate": float(
            np.mean(
                [0 < rewards[j : j + 8].sum() < 8 for j in range(0, len(rewards), 8)]
            )
        ),
        "cap_truncation_rates": {
            str(cap): float(
                np.mean(
                    [not (r["finished_eos"] and r["length"] <= cap) for r in records]
                )
            )
            for cap in CAPS
            if cap <= args.max_new_tokens
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

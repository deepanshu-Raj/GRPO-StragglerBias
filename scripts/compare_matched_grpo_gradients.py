#!/usr/bin/env python3
"""Compare GRPO update directions on *identical* saved Qwen2.5 pilot rollouts.

Computes the Dr. GRPO surrogate gradient at the frozen pretrained policy,
restricted to lm_head.weight. No optimizer updates, new rollouts, or checkpoints.

Caveats: completions are retokenized from saved text (original token IDs weren't
logged), and the finite 40-group full estimator is a reference, not the true
population policy gradient. Temperature/top-p sampling matches the original pilot.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from train_grpo_full_finetune import (
    MAX_COMPLETION_TOKENS,
    MODEL,
    REVISION,
    G,
    make_prompt,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.selection import selection_advantages

PILOT = Path("results/metrics/pilot_qwen2.5-1.5b_t1.0/completions.jsonl")


def coefficient_sets(rewards, lengths, rng):
    """Gradient coefficients for fixed-G Dr. GRPO (loss, not ascent direction)."""
    r = torch.tensor(rewards, dtype=torch.float32).view(1, G)
    l = torch.tensor(lengths, dtype=torch.long).view(1, G)
    result = {}
    for policy, keep in (("full", G), ("shortest", 6), ("random", 6)):
        _, a, _ = selection_advantages(r, l, policy=policy, keep=keep, generator=rng)
        result[policy] = (-a[0] / G).tolist()
    return result


def metrics(ref, candidate):
    nr = torch.linalg.vector_norm(ref).item()
    nc = torch.linalg.vector_norm(candidate).item()
    if nr == 0 or nc == 0:
        return {
            "reference_norm": nr,
            "candidate_norm": nc,
            "cosine": None,
            "relative_error": None,
            "scale_matched_error": None,
            "norm_ratio": None,
        }
    dot = torch.sum(ref * candidate).item()
    cosine = max(-1.0, min(1.0, dot / (nr * nc)))
    err = math.sqrt(max(0.0, nr * nr + nc * nc - 2 * dot)) / nr
    # Best NONNEGATIVE rescaling of candidate to match reference.
    scale_err = math.sqrt(max(0.0, 1.0 - max(0.0, cosine) ** 2))
    return {
        "reference_norm": nr,
        "candidate_norm": nc,
        "cosine": cosine,
        "relative_error": err,
        "scale_matched_error": scale_err,
        "norm_ratio": nc / nr,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--groups", type=int, default=40, help="First N pilot groups, in order"
    )
    p.add_argument("--pilot", type=Path, default=PILOT)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/metrics/matched_grpo_gradients_qwen2.5-1.5b_t1.0_seed42_lm_head"
        ),
    )
    p.add_argument("--random-seed", type=int, default=42)
    a = p.parse_args()
    if not 1 <= a.groups <= 40:
        p.error("--groups must be between 1 and 40")
    return a


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing results: {args.output_dir}"
        )

    by_group = defaultdict(list)
    for line in args.pilot.open(encoding="utf-8"):
        row = json.loads(line)
        by_group[int(row["prompt_idx"])].append(row)
    groups = []
    for key in sorted(by_group)[: args.groups]:
        rows = sorted(by_group[key], key=lambda x: x["completion_idx"])
        if len(rows) != G or [r["completion_idx"] for r in rows] != list(range(G)):
            raise ValueError(f"Group {key} is not a complete G={G} group")
        if len({r["dataset_idx"] for r in rows}) != 1:
            raise ValueError(f"Group {key} mixes questions")
        groups.append((key, rows))

    model_path = snapshot_download(
        repo_id=MODEL, revision=REVISION, local_files_only=True
    )
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    # This is an EXACT gradient in the chosen parameter subspace, not full-model.
    model.requires_grad_(False)
    weight = model.lm_head.weight
    weight.requires_grad_(True)
    data = load_from_disk("data/gsm8k_main")["train"]
    rng = torch.Generator(device="cpu").manual_seed(args.random_seed + 1729)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    group_path = args.output_dir / "group_gradients.jsonl"
    accum = {
        p: torch.zeros_like(weight, dtype=torch.float32)
        for p in ("full", "shortest", "random")
    }
    working = {p: torch.zeros_like(weight, dtype=torch.float32) for p in accum}
    group_records = []
    mismatched_lengths = 0
    retokenized = 0
    start = time.perf_counter()

    with group_path.open("x", encoding="utf-8") as handle:
        for idx, (key, rows) in enumerate(groups, start=1):
            for buf in working.values():
                buf.zero_()
            rewards = [r["reward"] for r in rows]
            lengths = [r["length"] for r in rows]
            coefs = coefficient_sets(rewards, lengths, rng)
            question = data[int(rows[0]["dataset_idx"])]["question"]
            prompt_ids = tok.apply_chat_template(
                make_prompt(question),
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if not isinstance(prompt_ids, torch.Tensor):
                prompt_ids = prompt_ids["input_ids"]
            prompt_ids = prompt_ids.to("cuda")
            prompt_len = prompt_ids.shape[1]

            for j, row in enumerate(rows):
                if all(coefs[p][j] == 0 for p in coefs):
                    continue  # Cannot contribute to any of the three gradients.
                completion_ids = tok.encode(row["completion"], add_special_tokens=False)
                if not completion_ids:
                    raise ValueError(
                        f"Empty retokenization for group={key}, completion={j}"
                    )
                mismatched_lengths += int(len(completion_ids) != row["length"])
                retokenized += 1
                target = torch.tensor(completion_ids, device="cuda", dtype=torch.long)
                ids = torch.cat((prompt_ids, target.unsqueeze(0)), dim=1)
                out = model(input_ids=ids, use_cache=False)
                logits = out.logits[0, prompt_len - 1 : -1, :]
                # At current=rollout parameters, PPO ratio=1, clipping is inactive.
                # d DrGRPO loss = -sum_i A_i/G * d sum_t log pi(token_t)/M.
                logprob_sum_over_M = (
                    -F.cross_entropy(logits.float(), target, reduction="sum")
                    / MAX_COMPLETION_TOKENS
                )
                (score_gradient,) = torch.autograd.grad(logprob_sum_over_M, weight)
                score_gradient = score_gradient.detach()
                for policy, coefficient in coefs.items():
                    if coefficient[j] != 0:
                        working[policy].add_(score_gradient, alpha=coefficient[j])
                del ids, out, logits, logprob_sum_over_M, score_gradient, target

            for policy in accum:
                accum[policy].add_(working[policy])
            result = {
                "prompt_idx": key,
                "dataset_idx": int(rows[0]["dataset_idx"]),
                "rewards": rewards,
                "lengths": lengths,
                "full_informative": 0 < sum(rewards) < G,
                "shortest_vs_full": metrics(working["full"], working["shortest"]),
                "random_vs_full": metrics(working["full"], working["random"]),
            }
            handle.write(json.dumps(result, allow_nan=False) + "\n")
            handle.flush()
            group_records.append(result)
            torch.cuda.synchronize()
            print(
                f"[{idx}/{len(groups)}] prompt={key} "
                f"short_cos={result['shortest_vs_full']['cosine']} "
                f"random_cos={result['random_vs_full']['cosine']}",
                flush=True,
            )

    def group_mean(policy, field):
        v = [r[f"{policy}_vs_full"][field] for r in group_records]
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None

    for policy in accum:
        accum[policy].div_(len(groups))
    summary = {
        "model": MODEL,
        "revision": REVISION,
        "source": str(args.pilot),
        "gradient_parameter_subset": "lm_head.weight",
        "num_groups": len(groups),
        "num_completions": len(groups) * G,
        "group_size": G,
        "retained": 6,
        "random_seed": args.random_seed,
        "loss": "Dr. GRPO surrogate derivative at frozen pretrained model (ratio=1)",
        "denominator": f"G={G} times max_completion_length={MAX_COMPLETION_TOKENS}",
        "retokenized_scored_completions": retokenized,
        "retokenized_length_mismatches": mismatched_lengths,
        "mean_group_shortest_cosine": group_mean("shortest", "cosine"),
        "mean_group_random_cosine": group_mean("random", "cosine"),
        "shortest_vs_full": metrics(accum["full"], accum["shortest"]),
        "random_vs_full": metrics(accum["full"], accum["random"]),
        "expected_random_mean_gradient_scale_vs_full": (6 - 1) / (G - 1),
        "elapsed_s": round(time.perf_counter() - start, 2),
        "caveat": "Finite-sample gradient discrepancy in the lm_head subspace; "
        "response text retokenized, not exact sampled token IDs. "
        "Does not estimate population gradient bias or full-parameter gradient.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("GRADIENT SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

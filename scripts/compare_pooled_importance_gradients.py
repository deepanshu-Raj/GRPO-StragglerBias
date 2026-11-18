#!/usr/bin/env python3
"""Offline C3 diagnostic: pooled-F Horvitz--Thompson shortest-6 gradients.

Uses the 40 pretrained Qwen2.5 pilot groups (8 responses each), splitting the
first 20 for an *uncensored* length-CDF calibration and remaining 20 for gradient
comparison. All conditions use a fixed baseline (default b=0.5) to compare
estimators targeting the same population policy gradient. No training updates.

This uses full-group lengths for calibration: it is NOT a censored/online method.
The length-CDF is an approximation, NOT an oracle prompt-conditional CDF.
Original generated token IDs were not saved and responses are retokenized.
Only gradients of lm_head.weight are measured.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from compare_matched_grpo_gradients import PILOT, metrics
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from train_grpo_full_finetune import MAX_COMPLETION_TOKENS, MODEL, REVISION, G, make_prompt
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.censored import PooledLengthEstimator
from grpo_straggler_bias.keep_prob import random_k_mask, shortest_k_mask
from grpo_straggler_bias.weights import weighted_advantages

K = 6
POLICIES = ("full_constant", "shortest_constant", "random_constant", "c3_ht", "c3_ht_cap10")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--groups", type=int, default=40)
    parser.add_argument("--calibration-groups", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--baseline", type=float, default=0.5)
    parser.add_argument(
        "--q-floor",
        type=float,
        default=1e-3,
        help="Explicit numerical probability floor for estimated q",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/metrics/matched_c3_pooled_uncensored_qwen2.5-1.5b_t1.0_seed42_lm_head"
        ),
    )
    args = parser.parse_args()
    if not 1 <= args.calibration_groups < args.groups <= 40:
        parser.error("Require 1 <= calibration-groups < groups <= 40")
    if not 0 < args.q_floor <= 1:
        parser.error("Require 0 < q-floor <= 1")
    return args


def load_groups(path, num_groups):
    by_group = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        by_group[int(row["prompt_idx"])].append(row)
    groups = []
    for key in sorted(by_group)[:num_groups]:
        rows = sorted(by_group[key], key=lambda x: x["completion_idx"])
        if len(rows) != G or [r["completion_idx"] for r in rows] != list(range(G)):
            raise ValueError(f"Incomplete group {key}")
        if len({r["dataset_idx"] for r in rows}) != 1:
            raise ValueError(f"Group {key} mixes questions")
        groups.append((key, rows))
    if len(groups) != num_groups:
        raise ValueError(f"Expected {num_groups} groups, got {len(groups)}")
    return groups


def coefficients(rewards, lengths, cdf_estimator, cdf, selection_rng, baseline, q_floor):
    r = torch.tensor(rewards, dtype=torch.float64).reshape(1, G)
    l = torch.tensor(lengths, dtype=torch.float64).reshape(1, G)
    full_mask = torch.ones((1, G), dtype=torch.bool)
    # The C3 q formula assumes random tie-breaking; use the same randomized tie rule.
    short_mask = shortest_k_mask(l, K, generator=selection_rng)
    random_mask = random_k_mask(1, G, K, generator=selection_rng)
    q_raw = cdf_estimator.keep_prob(l, short_mask, cdf)
    q = q_raw.clamp(min=q_floor)

    wa = {
        "full_constant": weighted_advantages(
            r, full_mask, None, baseline="constant", constant=baseline
        ),
        "shortest_constant": weighted_advantages(
            r, short_mask, None, baseline="constant", constant=baseline
        ),
        "random_constant": weighted_advantages(
            r, random_mask, None, baseline="constant", constant=baseline
        ),
        "c3_ht": weighted_advantages(r, short_mask, q, baseline="constant", constant=baseline),
        "c3_ht_cap10": weighted_advantages(
            r, short_mask, q, baseline="constant", constant=baseline, cap=10
        ),
    }
    coefs = {name: (-obj.weighted_advantage[0] / G).tolist() for name, obj in wa.items()}
    w = wa["c3_ht"].weight[short_mask]
    w_cap = wa["c3_ht_cap10"].weight[short_mask]
    ess = (w.sum() ** 2 / w.square().sum()).item() if w.square().sum() > 0 else 0.0
    diagnostics = {
        "short_mask": short_mask[0].tolist(),
        "random_mask": random_mask[0].tolist(),
        "q_kept_raw": q_raw[short_mask].tolist(),
        "q_floor_hits": int((q_raw[short_mask] < q_floor).sum()),
        "max_weight_uncapped": w.max().item(),
        "max_weight_capped": w_cap.max().item(),
        "fraction_weights_capped": float((w > 10).double().mean()),
        "ess_uncapped": ess,
    }
    return coefs, diagnostics


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Requires CUDA GPU")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing overwrite: {args.output_dir}")
    groups = load_groups(args.pilot, args.groups)
    calibration = groups[: args.calibration_groups]
    evaluation = groups[args.calibration_groups :]

    rng = torch.Generator(device="cpu").manual_seed(args.random_seed + 1729)
    estimator = PooledLengthEstimator(
        G, K, censored=False, window=args.calibration_groups, include_current=False
    )
    for _, rows in calibration:
        lengths = torch.tensor([r["length"] for r in rows], dtype=torch.float64).view(1, G)
        kept = shortest_k_mask(lengths, K, generator=rng)
        estimator.update(lengths, kept)
    cdf = estimator.fit()  # Frozen; evaluation groups never update calibration CDF.

    model_path = snapshot_download(repo_id=MODEL, revision=REVISION, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    model.requires_grad_(False)
    weight = model.lm_head.weight
    weight.requires_grad_(True)
    data = load_from_disk("data/gsm8k_main")["train"]

    totals = {p: torch.zeros_like(weight, dtype=torch.float32) for p in POLICIES}
    working = {p: torch.zeros_like(weight, dtype=torch.float32) for p in POLICIES}
    results = []
    retokenized = mismatched = 0
    start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with (args.output_dir / "group_gradients.jsonl").open("x", encoding="utf-8") as stream:
        for idx, (key, rows) in enumerate(evaluation, start=1):
            for buf in working.values():
                buf.zero_()
            rewards = [r["reward"] for r in rows]
            lengths = [r["length"] for r in rows]
            coefs, diag = coefficients(
                rewards, lengths, estimator, cdf, rng, args.baseline, args.q_floor
            )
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
                if not any(coefs[p][j] for p in POLICIES):
                    continue
                ids = tok.encode(row["completion"], add_special_tokens=False)
                if not ids:
                    raise ValueError(f"Empty completion group={key} idx={j}")
                retokenized += 1
                mismatched += int(len(ids) != row["length"])
                target = torch.tensor(ids, device="cuda", dtype=torch.long)
                sequence = torch.cat((prompt_ids, target.unsqueeze(0)), dim=1)
                out = model(input_ids=sequence, use_cache=False)
                logits = out.logits[0, prompt_len - 1 : -1, :]
                logprob = (
                    -F.cross_entropy(logits.float(), target, reduction="sum")
                    / MAX_COMPLETION_TOKENS
                )
                (score,) = torch.autograd.grad(logprob, weight)
                score = score.detach()
                for name in POLICIES:
                    if coefs[name][j]:
                        working[name].add_(score, alpha=coefs[name][j])
                del out, logits, score, logprob, target, sequence

            for name in POLICIES:
                totals[name].add_(working[name])
            record = {
                "prompt_idx": key,
                "dataset_idx": int(rows[0]["dataset_idx"]),
                "rewards": rewards,
                "lengths": lengths,
                "diagnostics": diag,
                "comparisons": {
                    name: metrics(working["full_constant"], working[name])
                    for name in POLICIES
                    if name != "full_constant"
                },
            }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            results.append(record)
            print(
                f"[{idx}/{len(evaluation)}] prompt={key} "
                f"short_cos={record['comparisons']['shortest_constant']['cosine']} "
                f"c3_cos={record['comparisons']['c3_ht']['cosine']}",
                flush=True,
            )

    for name in POLICIES:
        totals[name].div_(len(evaluation))

    group_means = {}
    for name in POLICIES[1:]:
        cosines = [rec["comparisons"][name]["cosine"] for rec in results]
        good = [x for x in cosines if x is not None]
        group_means[name] = sum(good) / len(good) if good else None
    diag = [rec["diagnostics"] for rec in results]
    summary = {
        "model": MODEL,
        "revision": REVISION,
        "source": str(args.pilot),
        "gradient_parameter_subset": "lm_head.weight",
        "calibration_groups": len(calibration),
        "evaluation_groups": len(evaluation),
        "group_size": G,
        "retained": K,
        "random_seed": args.random_seed,
        "common_constant_baseline": args.baseline,
        "cdf_estimator": "pooled_uncensored_length_ecdf_normalized_by_third_shortest",
        "cdf_calibration": "fixed from first groups, all eight lengths observed",
        "q_floor": args.q_floor,
        "q_floor_hits_at_kept_positions": sum(r["q_floor_hits"] for r in diag),
        "fraction_weights_capped": sum(r["fraction_weights_capped"] for r in diag) / len(diag),
        "max_weight_uncapped": max(r["max_weight_uncapped"] for r in diag),
        "mean_group_ess_uncapped": sum(r["ess_uncapped"] for r in diag) / len(diag),
        "retokenized_scored_completions": retokenized,
        "retokenized_length_mismatches": mismatched,
        "comparisons_vs_full_constant": {
            name: metrics(totals["full_constant"], totals[name]) for name in POLICIES[1:]
        },
        "mean_per_group_cosine": group_means,
        "elapsed_s": round(time.perf_counter() - start, 2),
        "caveat": "Exploratory finite-sample output-head gradients, not population bias. "
        "Pooled normalized q is estimated, not prompt-conditional oracle q. "
        "Fixed b makes estimands comparable; this is NOT standard GRPO group-mean "
        "training. Retokenized text, not original sampled IDs.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("C3 GRADIENT SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

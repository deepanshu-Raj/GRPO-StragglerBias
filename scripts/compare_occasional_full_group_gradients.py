#!/usr/bin/env python3
"""Offline C5 epsilon-wait GRPO gradient diagnostic on matched Qwen pilot rollouts.

C5 fixes a shortest-6 mask per group and, with probability eps, waits for all 8.
Conditional on this fixed mask, its inclusion probabilities are 1 for the six
shortest and eps for the other two. An HT estimator with a constant baseline
weights long responses by 1/eps only in wait groups, and is EXACTLY unbiased
for the fixed-group full gradient in expectation over the wait decision.

Uses the same held-out pilot groups and constant baseline as the C3 diagnostic:
first 20 pilot groups excluded, last 20 evaluated. No training or generation.
Reports 10 (configurable) random wait-seed realizations plus exact conditional
RMS gradient error over independently drawn per-group wait coins.

Limits: lm_head.weight subspace only, decoded completions retokenized; offline
selection after full generation, hence no measured latency savings. This tests
fixed-group randomization, not a prompt-conditional marginal-q estimator.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from compare_pooled_importance_gradients import load_groups
from compare_matched_grpo_gradients import PILOT, metrics
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from train_grpo_full_finetune import MAX_COMPLETION_TOKENS, MODEL, REVISION, G, make_prompt
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.keep_prob import random_k_mask, shortest_k_mask

K = 6


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=PILOT)
    p.add_argument("--groups", type=int, default=40)
    p.add_argument(
        "--reference-start",
        type=int,
        default=20,
        help="Discard first N groups, for same evaluation set as C3",
    )
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--wait-seeds", type=int, default=10)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--baseline", type=float, default=0.5)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/metrics/occasional_full_group_eps0.2_qwen2.5-1.5b_t1.0_seed42_lm_head"),
    )
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if not (1 <= a.reference_start < a.groups <= 40):
        p.error("need 1 <= reference-start < groups <= 40")
    if not (0 < a.eps <= 1):
        p.error("--eps must be in (0, 1]")
    if a.wait_seeds < 1:
        p.error("--wait-seeds must be >= 1")
    return a


def check_ht_identity(eps):
    # Test the exact conditional mean and variance using scalar contributions.
    s, l = 0.3, -0.7
    no_wait, yes_wait = s, s + l / eps
    ref = s + l
    expected = (1 - eps) * no_wait + eps * yes_wait
    variance = (1 - eps) * (no_wait - ref) ** 2 + eps * (yes_wait - ref) ** 2
    assert math.isclose(expected, ref, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(variance, (1 / eps - 1) * l * l, rel_tol=1e-12, abs_tol=1e-12)
    print("C5 HT expectation/variance self-test: PASS")


def main():
    args = parse_args()
    check_ht_identity(args.eps)
    if args.self_test:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output exists; refusing overwrite: {args.output_dir}")

    all_groups = load_groups(args.pilot, args.groups)
    eval_groups = all_groups[args.reference_start :]
    n_groups = len(eval_groups)

    # Match C3's shortest/random mask RNG and its consumed calibration draws.
    selection_rng = torch.Generator(device="cpu").manual_seed(args.random_seed + 1729)
    for _ in all_groups[: args.reference_start]:
        # C3 draws one shortest selection mask per calibration group.
        # Consume the same number of RNG values with dummy distinct lengths.
        shortest_k_mask(torch.arange(G, dtype=torch.float64).view(1, G), K, generator=selection_rng)
    wait_seed_values = [args.random_seed + 10000 + j for j in range(args.wait_seeds)]
    wait_rngs = [random.Random(seed) for seed in wait_seed_values]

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

    names = ["full_constant", "shortest_constant", "random_constant"]
    totals = {name: torch.zeros_like(weight, dtype=torch.float32) for name in names}
    wait_totals = [torch.zeros_like(weight, dtype=torch.float32) for _ in range(args.wait_seeds)]
    long_group = torch.zeros_like(weight, dtype=torch.float32)
    squared_long_sum = 0.0
    retokenized = mismatches = 0
    wait_counts = [0] * args.wait_seeds
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    with (args.output_dir / "group_diagnostics.jsonl").open("x", encoding="utf-8") as stream:
        for i, (prompt_idx, rows) in enumerate(eval_groups, 1):
            r = [float(row["reward"]) for row in rows]
            L = [int(row["length"]) for row in rows]
            lengths = torch.tensor(L, dtype=torch.float64).reshape(1, G)
            short = shortest_k_mask(lengths, K, generator=selection_rng)[0].tolist()
            rand = random_k_mask(1, G, K, generator=selection_rng)[0].tolist()
            waits = [rng.random() < args.eps for rng in wait_rngs]
            wait_counts = [count + int(wait) for count, wait in zip(wait_counts, waits)]
            long_group.zero_()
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
                coefficient = -(r[j] - args.baseline) / G
                if coefficient == 0:
                    continue
                ids = tok.encode(row["completion"], add_special_tokens=False)
                if not ids:
                    raise ValueError(f"Empty completion: group {prompt_idx}, position {j}")
                retokenized += 1
                mismatches += int(len(ids) != L[j])
                target = torch.tensor(ids, device="cuda", dtype=torch.long)
                sequence = torch.cat((prompt_ids, target.unsqueeze(0)), dim=1)
                out = model(input_ids=sequence, use_cache=False)
                logits = out.logits[0, prompt_len - 1 : -1, :]
                summed_logprobs = (
                    -F.cross_entropy(logits.float(), target, reduction="sum")
                    / MAX_COMPLETION_TOKENS
                )
                (grad,) = torch.autograd.grad(summed_logprobs, weight)
                grad = grad.detach()
                totals["full_constant"].add_(grad, alpha=coefficient)
                if short[j]:
                    totals["shortest_constant"].add_(grad, alpha=coefficient)
                    for buf in wait_totals:
                        buf.add_(grad, alpha=coefficient)
                else:
                    long_group.add_(grad, alpha=coefficient)
                    for wait, buf in zip(waits, wait_totals):
                        if wait:
                            buf.add_(grad, alpha=coefficient / args.eps)
                if rand[j]:
                    totals["random_constant"].add_(grad, alpha=coefficient)
                del out, logits, summed_logprobs, grad, sequence, target

            long_norm_sq = float((long_group * long_group).sum().item())
            squared_long_sum += long_norm_sq
            stream.write(
                json.dumps(
                    {
                        "prompt_idx": prompt_idx,
                        "dataset_idx": int(rows[0]["dataset_idx"]),
                        "rewards": r,
                        "lengths": L,
                        "short_mask": short,
                        "random_mask": rand,
                        "wait_seeds": wait_seed_values,
                        "wait_decisions": waits,
                        "long_gradient_norm_sq": long_norm_sq,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            stream.flush()
            print(
                f"[{i}/{n_groups}] prompt={prompt_idx} waits={sum(waits)}/{args.wait_seeds}",
                flush=True,
            )

    for buf in list(totals.values()) + wait_totals:
        buf.div_(n_groups)
    ref = totals["full_constant"]
    ref_norm = torch.linalg.vector_norm(ref).item()
    c5_metrics = [metrics(ref, buf) for buf in wait_totals]
    cosines = [v["cosine"] for v in c5_metrics if v["cosine"] is not None]
    errors = [v["relative_error"] for v in c5_metrics if v["relative_error"] is not None]
    # Exact conditional squared-error expectation over independent wait draws.
    rms_error = math.sqrt((1.0 / args.eps - 1.0) * squared_long_sum) / n_groups
    summary = {
        "source": str(args.pilot),
        "model": MODEL,
        "revision": REVISION,
        "gradient_parameter_subset": "lm_head.weight",
        "calibration_groups_excluded": args.reference_start,
        "evaluation_groups": n_groups,
        "group_size": G,
        "retained_when_not_waiting": K,
        "epsilon_wait_probability": args.eps,
        "max_importance_weight": 1 / args.eps,
        "common_constant_baseline": args.baseline,
        "wait_seed_values": wait_seed_values,
        "wait_group_counts": wait_counts,
        "comparisons_vs_full_constant": {
            "shortest_constant": metrics(ref, totals["shortest_constant"]),
            "random_constant": metrics(ref, totals["random_constant"]),
        },
        "c5_seed_metrics": c5_metrics,
        "c5_random_wait_cosine": {
            "mean": sum(cosines) / len(cosines) if cosines else None,
            "min": min(cosines) if cosines else None,
            "max": max(cosines) if cosines else None,
        },
        "c5_random_wait_relative_error": {
            "mean": sum(errors) / len(errors) if errors else None,
            "min": min(errors) if errors else None,
            "max": max(errors) if errors else None,
        },
        "exact_conditional_mean_equals_fixed_group_full": True,
        "exact_conditional_rms_error_over_wait_decisions": rms_error,
        "exact_conditional_rms_relative_error": rms_error / ref_norm if ref_norm else None,
        "retokenized_scored_completions": retokenized,
        "retokenized_length_mismatches": mismatches,
        "elapsed_s": round(time.perf_counter() - start, 2),
        "caveat": "Independent per-group wait coins: results are not the variance of "
        "one shared wait coin per multi-prompt training step. Offline "
        "full rollouts already generated, no measured speedup. "
        "Fixed baseline 0.5, retokenized responses, lm_head only. "
        "Conditional unbiasedness under wait randomization is exact; "
        "this is not evidence of reduced realized gradient error or "
        "population policy-gradient unbiasedness for GRPO group means.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("C5 GRADIENT SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

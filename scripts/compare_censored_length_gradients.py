#!/usr/bin/env python3
"""Frozen-model GRPO gradient comparison: censored KM vs uncensored pooled length CDF.

First 20 of 40 saved Qwen pilot groups calibrate two length-distribution
estimators. Remaining 20 groups compare each weighting method against the
same full-group reference. All estimators use constant baseline b=0.5,
G=8 normalization, and exactly the same completion selection masks.

Censored KM sees *only* six retained lengths and the sixth-order cutoff;
uncensored pooled ECDF can use all eight lengths. Neither is an oracle
prompt-conditional CDF. This is an offline diagnostic, not online training.
Only lm_head.weight gradients are measured, on retokenized saved text.
"""

import argparse
import json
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
METHODS = (
    "full_constant",
    "shortest_constant",
    "random_constant",
    "pooled_uncensored_ht",
    "pooled_uncensored_ht_capped",
    "censored_km_ht",
    "censored_km_ht_capped",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=PILOT)
    p.add_argument("--groups", type=int, default=40)
    p.add_argument("--calibration-groups", type=int, default=20)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--baseline", type=float, default=0.5)
    p.add_argument("--q-floor", type=float, default=0.001)
    p.add_argument("--cap", type=float, default=10.0)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/metrics/matched_censored_length_km_qwen2.5-1.5b_t1.0_seed42_lm_head"),
    )
    p.add_argument("--self-test", action="store_true", help="CPU-only invariants test; exit")
    args = p.parse_args()
    if not 1 <= args.calibration_groups < args.groups:
        p.error("Need 1 <= calibration-groups < groups")
    if not 0 < args.q_floor <= 1 or args.cap < 1:
        p.error("Need 0 < q-floor <= 1 and cap >= 1")
    return args


def read_groups(path: Path, n: int):
    groups = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        groups[int(row["prompt_idx"])].append(row)
    out = []
    for key in sorted(groups)[:n]:
        rows = sorted(groups[key], key=lambda r: int(r["completion_idx"]))
        if len(rows) != G or [r["completion_idx"] for r in rows] != list(range(G)):
            raise ValueError(f"Incomplete group {key}")
        if len({r["dataset_idx"] for r in rows}) != 1:
            raise ValueError(f"Mixed questions in group {key}")
        out.append((key, rows))
    if len(out) != n:
        raise ValueError(f"Requested {n} groups; found {len(out)}")
    return out


def train_length_estimators(calibration, rng):
    # A fixed calibration split makes this directly comparable with the prior C3
    # diagnostic. The same seed/draw sequence reproduces its shortest-K masks.
    pooled = PooledLengthEstimator(
        G, K, censored=False, window=len(calibration), include_current=False
    )
    censored = PooledLengthEstimator(
        G, K, censored=True, window=len(calibration), include_current=False
    )
    for _, rows in calibration:
        lengths = torch.tensor([r["length"] for r in rows], dtype=torch.float64).view(1, G)
        mask = shortest_k_mask(lengths, K, generator=rng)
        pooled.update(lengths, mask)
        censored.update(lengths, mask)
    return pooled, pooled.fit(), censored, censored.fit()


def get_coefficients(rows, pooled, pooled_cdf, censored, censored_cdf, rng, baseline, q_floor, cap):
    rewards = torch.tensor([r["reward"] for r in rows], dtype=torch.float64).view(1, G)
    lengths = torch.tensor([r["length"] for r in rows], dtype=torch.float64).view(1, G)
    full_mask = torch.ones((1, G), dtype=torch.bool)
    short_mask = shortest_k_mask(lengths, K, generator=rng)
    random_mask = random_k_mask(1, G, K, generator=rng)
    q_pooled_raw = pooled.keep_prob(lengths, short_mask, pooled_cdf)
    q_km_raw = censored.keep_prob(lengths, short_mask, censored_cdf)
    # The estimation library deliberately returns NaN at dropped positions for
    # censored q. ht_weights ignores dropped probabilities; no need to impute.
    q_pooled = q_pooled_raw.clamp(min=q_floor)
    q_km = q_km_raw.clamp(min=q_floor)
    kwargs = {"baseline": "constant", "constant": baseline}
    methods = {
        "full_constant": weighted_advantages(rewards, full_mask, None, **kwargs),
        "shortest_constant": weighted_advantages(rewards, short_mask, None, **kwargs),
        "random_constant": weighted_advantages(rewards, random_mask, None, **kwargs),
        "pooled_uncensored_ht": weighted_advantages(rewards, short_mask, q_pooled, **kwargs),
        "pooled_uncensored_ht_capped": weighted_advantages(
            rewards, short_mask, q_pooled, cap=cap, **kwargs
        ),
        "censored_km_ht": weighted_advantages(rewards, short_mask, q_km, **kwargs),
        "censored_km_ht_capped": weighted_advantages(rewards, short_mask, q_km, cap=cap, **kwargs),
    }
    # Minus sign from minimizing negative log-likelihood; common to all comparisons.
    coefficients = {k: (-v.weighted_advantage[0] / G).tolist() for k, v in methods.items()}
    diagnostics = {}
    for label, q_raw, q, method in (
        ("pooled_uncensored", q_pooled_raw, q_pooled, methods["pooled_uncensored_ht"]),
        ("censored_km", q_km_raw, q_km, methods["censored_km_ht"]),
    ):
        kept_q = q_raw[short_mask]
        w = method.weight[short_mask]
        if not torch.all(torch.isfinite(kept_q)):
            raise ValueError(f"Nonfinite kept {label} q")
        denom = w.square().sum().item()
        diagnostics[label] = {
            "kept_q": kept_q.tolist(),
            "floor_hits": int((kept_q < q_floor).sum().item()),
            "max_weight": float(w.max().item()),
            "fraction_capped": float((w > cap).double().mean().item()),
            "ess": float(w.sum().square().item() / denom) if denom else 0.0,
        }
    diagnostics["short_mask"] = short_mask[0].tolist()
    diagnostics["random_mask"] = random_mask[0].tolist()
    return coefficients, diagnostics


def run_self_test():
    lengths = torch.tensor([[2.0, 4.0, 4.0, 7.0, 9.0, 11.0, 15.0, 20.0]], dtype=torch.float64)
    mask = shortest_k_mask(lengths, K, generator=torch.Generator().manual_seed(21))
    a = PooledLengthEstimator(G, K, censored=True, window=3)
    a.update(lengths, mask)
    cdf = a.fit()
    qa = a.keep_prob(lengths, mask, cdf)
    mutated = lengths.clone()
    mutated[~mask] = 100_000.0
    b = PooledLengthEstimator(G, K, censored=True, window=3)
    b.update(mutated, mask)
    qb = b.keep_prob(mutated, mask, b.fit())
    assert torch.allclose(qa[mask], qb[mask])
    assert torch.all(torch.isnan(qa[~mask]))
    assert torch.all((qa[mask] >= 0) & (qa[mask] <= 1))
    print("CENSORED LENGTH NO-LEAK SELF-TEST: PASS", flush=True)


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    groups = read_groups(args.pilot, args.groups)
    calibration = groups[: args.calibration_groups]
    evaluation = groups[args.calibration_groups :]
    rng = torch.Generator(device="cpu").manual_seed(args.random_seed + 1729)
    pooled, pooled_cdf, censored, censored_cdf = train_length_estimators(calibration, rng)

    model_path = snapshot_download(repo_id=MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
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
    totals = {k: torch.zeros_like(weight, dtype=torch.float32) for k in METHODS}
    working = {k: torch.zeros_like(weight, dtype=torch.float32) for k in METHODS}
    records = []
    retokenized = mismatched = 0
    start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "group_gradients.jsonl").open("x", encoding="utf-8") as output:
        for j_group, (key, rows) in enumerate(evaluation, start=1):
            for value in working.values():
                value.zero_()
            coefficients, diag = get_coefficients(
                rows,
                pooled,
                pooled_cdf,
                censored,
                censored_cdf,
                rng,
                args.baseline,
                args.q_floor,
                args.cap,
            )
            question = data[int(rows[0]["dataset_idx"])]["question"]
            prompt_ids = tokenizer.apply_chat_template(
                make_prompt(question),
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if not isinstance(prompt_ids, torch.Tensor):
                prompt_ids = prompt_ids["input_ids"]
            prompt_ids = prompt_ids.to("cuda")
            prompt_len = prompt_ids.shape[1]
            for index, row in enumerate(rows):
                if not any(coefficients[name][index] for name in METHODS):
                    continue
                tokens = tokenizer.encode(row["completion"], add_special_tokens=False)
                if not tokens:
                    raise ValueError(f"Empty completion group={key}, response={index}")
                retokenized += 1
                mismatched += int(len(tokens) != row["length"])
                target = torch.tensor(tokens, device="cuda", dtype=torch.long)
                sequence = torch.cat((prompt_ids, target.unsqueeze(0)), dim=1)
                out = model(input_ids=sequence, use_cache=False)
                logits = out.logits[0, prompt_len - 1 : -1, :]
                logprob = (
                    -F.cross_entropy(logits.float(), target, reduction="sum")
                    / MAX_COMPLETION_TOKENS
                )
                (score,) = torch.autograd.grad(logprob, weight)
                score = score.detach()
                for name in METHODS:
                    if coefficients[name][index]:
                        working[name].add_(score, alpha=coefficients[name][index])
                del out, logits, score, logprob, target, sequence

            for name in METHODS:
                totals[name].add_(working[name])
            record = {
                "prompt_idx": key,
                "dataset_idx": int(rows[0]["dataset_idx"]),
                "rewards": [r["reward"] for r in rows],
                "lengths": [r["length"] for r in rows],
                "diagnostics": diag,
                "comparisons": {
                    name: metrics(working["full_constant"], working[name])
                    for name in METHODS
                    if name != "full_constant"
                },
            }
            output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
            records.append(record)
            print(
                f"[{j_group}/{len(evaluation)}] prompt={key} "
                f"short={record['comparisons']['shortest_constant']['cosine']} "
                f"KM={record['comparisons']['censored_km_ht']['cosine']}",
                flush=True,
            )

    for grad in totals.values():
        grad.div_(len(evaluation))
    q_diagnostics = {}
    for label in ("pooled_uncensored", "censored_km"):
        ds = [rec["diagnostics"][label] for rec in records]
        q_diagnostics[label] = {
            "q_floor_hits": sum(d["floor_hits"] for d in ds),
            "max_uncapped_weight": max(d["max_weight"] for d in ds),
            "mean_fraction_capped": sum(d["fraction_capped"] for d in ds) / len(ds),
            "mean_group_ess": sum(d["ess"] for d in ds) / len(ds),
        }
    mean_per_group_cosine = {}
    for name in METHODS[1:]:
        vals = [rec["comparisons"][name]["cosine"] for rec in records]
        vals = [v for v in vals if v is not None]
        mean_per_group_cosine[name] = sum(vals) / len(vals) if vals else None
    summary = {
        "source": str(args.pilot),
        "model": MODEL,
        "revision": REVISION,
        "gradient_parameter_subset": "lm_head.weight",
        "calibration_groups": len(calibration),
        "evaluation_groups": len(evaluation),
        "group_size": G,
        "retained": K,
        "random_seed": args.random_seed,
        "common_constant_baseline": args.baseline,
        "cdf_methods": {
            "pooled_uncensored": "pooled normalized full-length ECDF; full lengths available",
            "censored_km": "pooled normalized KM; discarded lengths censored at sixth-shortest",
        },
        "calibration": "frozen first 20 groups; identical selection masks across methods",
        "q_floor": args.q_floor,
        "weight_cap": args.cap,
        "q_diagnostics": q_diagnostics,
        "retokenized_scored_completions": retokenized,
        "retokenized_length_mismatches": mismatched,
        "comparisons_vs_full_constant": {
            name: metrics(totals["full_constant"], totals[name]) for name in METHODS[1:]
        },
        "mean_per_group_cosine": mean_per_group_cosine,
        "elapsed_s": round(time.perf_counter() - start, 2),
        "caveat": "Censored-KM q is pooled and estimated, not prompt-conditional oracle q; "
        "calibration is held fixed and is not a streaming online evaluation. "
        "Finite-sample lm_head gradients with retokenized responses, "
        "constant baseline b; not standard group-mean GRPO or full-model bias. "
        "Censoring experiment does not measure actual speedup.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("CENSORED LENGTH GRADIENT SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce paired bootstrap comparisons for the confirmatory GSM8K evaluation.

Reads the committed 1,191 per-question prediction records for five model
conditions; pairs by GSM8K dataset_idx, never by file position.

Default settings reproduce the published JSON: 10,000 paired bootstrap
resamples, 500 samples per RNG batch, and seed 42. Bootstrap uncertainty
is over evaluation questions, not training seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np


LABELS = (
    "pretrained",
    "full_group",
    "shortest6",
    "random6",
    "occasional_full_group_eps0.5",
)
PAIRS = (
    ("pretrained", "full_group"),
    ("shortest6", "full_group"),
    ("random6", "full_group"),
    ("occasional_full_group_eps0.5", "full_group"),
    ("occasional_full_group_eps0.5", "shortest6"),
)
DEFAULT_METRICS_DIR = Path("results/metrics")
DEFAULT_STEM = "constant_baseline_qwen2.5-1.5b_t1.0_seed42"
DEFAULT_OUTPUT = DEFAULT_METRICS_DIR / (
    "gsm8k_confirmatory_paired_comparison_qwen2.5-1.5b_seed42.json"
)


def read_binary_rewards(path: Path, expected_n: int) -> dict[int, int]:
    """Load predictions, ensuring one binary reward per dataset example."""
    if not path.is_file():
        raise FileNotFoundError(path)
    records = {}
    n_lines = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            index = int(row["dataset_idx"])
            reward = float(row["reward"])
            if reward not in (0.0, 1.0):
                raise ValueError(f"Nonbinary reward at index {index}: {reward}")
            if index in records:
                raise ValueError(f"Duplicate dataset_idx {index} in {path}")
            records[index] = int(reward)
            n_lines += 1
    if n_lines != expected_n:
        raise ValueError(f"Expected {expected_n} rows in {path}; got {n_lines}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument("--stem", default=DEFAULT_STEM)
    parser.add_argument("--examples", type=int, default=1191)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check-existing",
        action="store_true",
        help="Verify that the published JSON matches; never create or replace it",
    )
    args = parser.parse_args()
    if min(args.examples, args.resamples, args.batch_size) < 1:
        parser.error("examples, resamples and batch-size must be positive")

    data = {}
    for label in LABELS:
        path = args.metrics_dir / (
            f"gsm8k_confirmatory_{label}_{args.stem}_completions.jsonl"
        )
        data[label] = read_binary_rewards(path, args.examples)

    ids = sorted(data["full_group"])
    if any(set(data[label]) != set(ids) for label in LABELS):
        raise ValueError("Evaluation dataset_idx sets differ across model conditions")

    rng = np.random.default_rng(args.seed)
    results = []
    for candidate, reference in PAIRS:
        differences = np.asarray(
            [data[candidate][i] - data[reference][i] for i in ids],
            dtype=np.int8,
        )
        estimates = []
        remaining = args.resamples
        while remaining:
            batch = min(args.batch_size, remaining)
            sampled_indices = rng.integers(0, len(ids), (batch, len(ids)))
            estimates.extend(
                (differences[sampled_indices].mean(axis=1) * 100).tolist()
            )
            remaining -= batch

        lo, hi = np.percentile(estimates, [2.5, 97.5])
        result = {
            "candidate": candidate,
            "reference": reference,
            "delta_pp": round(float(differences.mean() * 100), 3),
            "bootstrap_95ci_pp": [
                round(float(lo), 3),
                round(float(hi), 3),
            ],
            "candidate_only_correct": int((differences == 1).sum()),
            "reference_only_correct": int((differences == -1).sum()),
            "n": len(ids),
        }
        results.append(result)
        print(json.dumps(result))

    if args.output.exists():
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if saved != results:
            raise RuntimeError(
                f"Recomputed results do not match {args.output}. "
                "Check the input files, random seed, resamples, and batch size."
            )
        print(f"VERIFIED existing paired comparison: {args.output}")
    elif args.check_existing:
        raise FileNotFoundError(args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

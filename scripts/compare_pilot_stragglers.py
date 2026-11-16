"""Compare length-based straggler selection across four GSM8K pilots."""

import json
import random
import statistics as stats
from collections import defaultdict
from pathlib import Path

ROOT = Path("results/metrics")
LOG = Path("logs/srun/pilot_comparison.log")
CONFIGS = [
    ("0.5", "1.0"),
    ("0.5", "0.8"),
    ("1.5", "1.0"),
    ("1.5", "0.8"),
]


def avg(values):
    return stats.mean(values)


def paired_ci(deltas, seed=42, resamples=5000):
    """Bootstrap over prompt groups, not individual completions."""
    rng = random.Random(seed)
    n = len(deltas)
    draws = sorted(
        avg(deltas[rng.randrange(n)] for _ in range(n))
        for _ in range(resamples)
    )
    return draws[int(0.025 * resamples)], draws[int(0.975 * resamples)]


results = []
shared_indices = None

for model, temp in CONFIGS:
    tag = f"pilot_qwen2.5-{model}b_t{temp}"
    folder = ROOT / tag

    summary = json.loads((folder / "summary.json").read_text())
    rows = [
        json.loads(line)
        for line in (folder / "completions.jsonl").read_text().splitlines()
        if line.strip()
    ]

    groups = defaultdict(list)
    for row in rows:
        groups[row["prompt_idx"]].append(row)

    assert len(rows) == 320 and len(groups) == 40, tag
    assert all(len(g) == 8 for g in groups.values()), tag
    assert summary["seed"] == 42, tag
    assert summary["top_p"] == 0.95, (tag, "top_p metadata mismatch")
    assert summary["max_new_tokens"] == 2048, tag

    indices = tuple(
        (p, groups[p][0]["dataset_idx"])
        for p in sorted(groups)
    )

    assert all(
        all(r["dataset_idx"] == d for r in groups[p])
        for p, d in indices
    ), tag

    if shared_indices is None:
        shared_indices = indices
    else:
        assert indices == shared_indices, "Pilot prompt samples differ"

    per_group = []

    for p in sorted(groups):
        ranked = sorted(
            groups[p],
            key=lambda r: (r["length"], r["completion_idx"]),
        )

        short, long = ranked[:6], ranked[6:]

        full = avg([r["reward"] for r in ranked])
        six = avg([r["reward"] for r in short])
        two = avg([r["reward"] for r in long])

        per_group.append({
            "full": full,
            "six": six,
            "two": two,
            "delta": six - two,
            "info6": 0 < sum(r["reward"] for r in short) < 6,
            "len6": avg([r["length"] for r in short]),
            "len2": avg([r["length"] for r in long]),
        })

    ci_lo, ci_hi = paired_ci([x["delta"] for x in per_group])

    results.append({
        "model": model + "B",
        "temp": temp,
        "full": avg([x["full"] for x in per_group]),
        "six": avg([x["six"] for x in per_group]),
        "two": avg([x["two"] for x in per_group]),
        "bias": avg([x["six"] - x["full"] for x in per_group]),
        "info6": avg([x["info6"] for x in per_group]),
        "delta": avg([x["delta"] for x in per_group]),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "len6": avg([x["len6"] for x in per_group]),
        "len2": avg([x["len2"] for x in per_group]),
    })


lines = [
    "GSM8K P2 PILOT — STRAGGLER-SELECTION COMPARISON",
    "40 matched prompts/config | G=8 | seed=42 | top_p=0.95 | cap=2048",
    "",
    (
        f"{'Model':<7} {'T':>4} {'Full%':>7} {'Short6%':>9} "
        f"{'Long2%':>8} {'Bias(pp)':>9} {'Info6%':>8} "
        f"{'S6-L2(pp) [95% CI]':>27} {'Len6':>7} {'Len2':>7}"
    ),
    "-" * 114,
]

for r in results:
    ci = (
        f"{100*r['delta']:+.1f} "
        f"[{100*r['ci_lo']:+.1f}, {100*r['ci_hi']:+.1f}]"
    )

    lines.append(
        f"{r['model']:<7} {r['temp']:>4} "
        f"{100*r['full']:>7.1f} {100*r['six']:>9.1f} "
        f"{100*r['two']:>8.1f} {100*r['bias']:>+9.1f} "
        f"{100*r['info6']:>8.1f} {ci:>27} "
        f"{r['len6']:>7.1f} {r['len2']:>7.1f}"
    )

lines.extend([
    "",
    "HOW TO READ THE COMPARISON",
    "Full%: mean binary reward across all 8 completions per prompt.",
    "Short6%: mean reward of the 6 shortest completions per prompt.",
    "Long2%: mean reward of the 2 longest completions per prompt.",
    "Bias(pp): Short6% - Full%, in percentage points.",
    "  Positive bias means shortest-6 selection overstates mean reward.",
    "S6-L2(pp): paired within-prompt Short6 minus Long2 reward difference.",
    "95% CI: prompt-level percentile bootstrap, 5000 resamples, seed=42.",
    "Info6%: groups retaining both correct and incorrect completions.",
    "Len6/Len2: mean generated-token length of retained/dropped samples.",
    "IMPORTANT: This is reward selection, not GRPO gradient bias.",
    "",
    "RESULTS/METRICS GLOSSARY",
    "",
    "summary.json:",
    "  model/revision: exact Hugging Face checkpoint identity.",
    "  seed: sampling/generation seed.",
    "  prompts: number of GSM8K questions.",
    "  completions: total generated trajectories (prompts x group size).",
    "  max_new_tokens: maximum output tokens per completion.",
    "  temperature: logit scaling before sampling.",
    "  top_p: nucleus sampling threshold.",
    "  top_k: fixed-size candidate truncation; 0 means disabled here.",
    "  length_percentiles: distribution of output-token lengths.",
    "  reward_rate: fraction of completions with correct final answers.",
    "  parseable_answer_rate: fraction with extractable final answers.",
    "  informative_group_rate: fraction of full G=8 groups with both rewards.",
    "  cap_truncation_rates: fraction of completions reaching each token cap.",
    "  generation_time_s: total generation wall time.",
    "  generated_tokens_per_s: observed generation throughput.",
    "  peak_cuda_allocated_gb: peak live CUDA memory during inference.",
    "  peak_cuda_reserved_gb: peak CUDA caching-allocator reservation.",
    "  gpu: hardware used for the pilot.",
    "",
    "completions.jsonl (one row per generated trajectory):",
    "  dataset_idx: source GSM8K train-set index.",
    "  prompt_idx: index within the sampled set of 40 questions.",
    "  completion_idx: completion index within its group (0..7).",
    "  completion: generated text.",
    "  length: number of generated output tokens.",
    "  has_answer: whether an answer could be extracted.",
    "  reward: binary final-answer correctness (0 or 1).",
    "  finished_eos: whether generation ended with EOS.",
    "  truncated: whether generation hit the maximum-token cap.",
    "  elapsed_group_s: wall time for all 8 samples of one prompt.",
    "",
    "DECISION",
    "Selected: Qwen2.5-1.5B-Instruct, T=1.0, top_p=0.95, P2, G=8.",
    "Rationale: 72.5% informative Short6 groups, broad length variation,",
    "and a measurable reward-length association.",
    "This does not establish gradient bias or downstream training harm.",
])

LOG.parent.mkdir(parents=True, exist_ok=True)
LOG.write_text("\n".join(lines) + "\n")

print("\n".join(lines))
print(f"\nSaved: {LOG}")

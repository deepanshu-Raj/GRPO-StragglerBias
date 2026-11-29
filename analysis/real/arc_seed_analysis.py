#!/usr/bin/env python3
"""Multi-seed ARC-Challenge analysis and GSM8K comparison."""

import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from seed_analysis import c4_weights, max_grad_norm

from grpo_straggler_bias.arc import (
    arc_reward,
    prepare_arc_example,
)

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results/metrics"

SEEDS = (42, 43, 44)
N = 1172
N_BOOT = 10000

STEMS = {
    "C0": "full_group",
    "C1": "shortest6",
    "C2": "random6",
    "C4": "c4_km_cap10",
    "C5": "occasional_full_group_eps0.5",
}

LABELS = {
    "C0": "Full group",
    "C1": "Shortest-6",
    "C2": "Random-6",
    "C4": "KM correction",
    "C5": "ε-wait (0.5)",
}

PAIRS = [
    ("C0", "pretrained"),
    ("C1", "C0"),
    ("C2", "C0"),
    ("C4", "C0"),
    ("C5", "C0"),
    ("C4", "C1"),
    ("C5", "C1"),
]


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run_name(cond, seed):
    return f"arc_{STEMS[cond]}_constant_baseline_qwen2.5-1.5b_t1.0_seed{seed}"


def eval_name(cond, seed=None):
    if cond == "pretrained":
        return "arc_eval_pretrained"

    return f"arc_eval_{STEMS[cond]}_seed{seed}"


def evaluation(cond, test, seed=None):
    name = eval_name(cond, seed)

    summary = read_json(M / f"{name}_summary.json")
    rows = read_jsonl(M / f"{name}_completions.jsonl")

    assert len(rows) == N, name

    assert summary["examples"] == N
    assert summary["seed"] == 42
    assert summary["batch_size"] == 4
    assert summary["decoding"] == "greedy"
    assert summary["repetition_penalty"] == 1.1
    assert summary["max_new_tokens"] == 2048
    assert summary["gpu"] == "NVIDIA L40S"

    if cond != "pretrained":
        assert summary["source"] == (f"checkpoints/{run_name(cond, seed)}/final")

    records = {}

    for row in rows:
        idx = row["dataset_idx"]

        assert idx not in records, name
        assert row["reward"] in (0, 1)

        ex = test[idx]

        assert row["answer"] == ex["answer"]
        assert row["reward"] == arc_reward(
            row["completion"],
            ex["answer"],
            ex["options"],
        )

        records[idx] = row

    assert set(records) == set(range(N))

    rewards = np.array([records[i]["reward"] for i in range(N)])

    assert rewards.sum() == summary["correct"]

    assert np.isclose(
        rewards.mean(),
        summary["accuracy"],
    )

    return rewards, summary


def training_checks(cond, seed, train):
    name = run_name(cond, seed)
    root = M / name

    config = read_json(root / "run_config.json")
    summary = read_json(root / "train_summary.json")
    rows = read_jsonl(root / "rollouts.jsonl")

    assert config["seed"] == seed
    assert config["baseline"] == 0.5
    assert config["num_generations"] == 8
    assert config["keep"] == 6
    assert config["repetition_penalty"] == 1.0
    assert config["max_completion_length"] == 2048
    assert summary["global_step"] == 150
    assert len(rows) == 1200

    prompt_ids = []
    ess = []
    waits = 0

    for step in range(150):
        group = rows[step * 8 : (step + 1) * 8]

        assert len({r["dataset_idx"] for r in group}) == 1

        assert all(r["reward_batch_index"] == step for r in group)

        assert [r["completion_idx"] for r in group] == list(range(8))

        idx = group[0]["dataset_idx"]
        prompt_ids.append(idx)

        ex = train[idx]

        kept = [r for r in group if r["kept"]]

        shortest = sorted(
            group,
            key=lambda r: (
                r["length"],
                r["completion_idx"],
            ),
        )[:6]

        shortest_ids = {r["completion_idx"] for r in shortest}

        kept_ids = {r["completion_idx"] for r in kept}

        if cond == "C0":
            assert len(kept) == 8

        elif cond in ("C1", "C4"):
            assert len(kept) == 6
            assert kept_ids == shortest_ids

        elif cond == "C2":
            assert len(kept) == 6

        elif cond == "C5":
            assert len(kept) in (6, 8)

            if len(kept) == 8:
                waits += 1
            else:
                assert kept_ids == shortest_ids

        for r in group:
            assert r["reference_answer"] == ex["answer"]

            assert r["reward"] == arc_reward(
                r["completion"],
                ex["answer"],
                ex["options"],
            )

            w = r["weight"]

            assert np.isfinite(w)
            assert w >= 0

            if not r["kept"]:
                assert w == 0

            elif cond in ("C0", "C1", "C2"):
                assert np.isclose(w, 1)

            elif cond == "C4":
                assert 1 <= w <= 10 + 1e-8

            elif cond == "C5":
                expected_w = 1 if r["completion_idx"] in shortest_ids else 2

                assert np.isclose(w, expected_w)

            assert np.isclose(
                r["applied_advantage"],
                w * (r["reward"] - 0.5),
                atol=1e-6,
            )

        w = np.array([r["weight"] for r in kept])
        ess.append(w.sum() ** 2 / (w**2).sum())

    norms = [
        float(r["grad_norm"])
        for r in read_jsonl(root / "trainer_metrics.jsonl")
        if r.get("grad_norm") is not None
    ]

    assert len(norms) == 150
    assert np.isfinite(norms).all()

    diagnostics = {
        "reward_rate": float(np.mean([r["reward"] for r in rows])),
        "mean_length": float(np.mean([r["length"] for r in rows])),
        "retained_mean_length": float(np.mean([r["length"] for r in rows if r["kept"]])),
        "mean_ess": float(np.mean(ess)),
        "rms_grad_norm": float(np.sqrt(np.mean(np.square(norms)))),
        "max_grad_norm": max_grad_norm(name),
        "runtime_s": summary["train_runtime"],
        "full_wait_fraction": (waits / 150 if cond == "C5" else None),
    }

    if cond == "C4":
        diagnostics["c4_weights"] = c4_weights(name)

    return prompt_ids, diagnostics


def bootstrap_ci(values):
    """Shared question resamples; seeds remain fixed."""

    values = np.asarray(values, dtype=float)

    if values.ndim == 2:
        values = values.mean(axis=0)

    rng = np.random.default_rng(42)
    estimates = []

    for _ in range(N_BOOT // 500):
        idx = rng.integers(0, len(values), size=(500, len(values)))

        estimates.extend(values[idx].mean(axis=1) * 100)

    return np.percentile(estimates, [2.5, 97.5]).tolist()


def compare(a, b):
    differences = a - b
    per_seed = differences.mean(axis=1) * 100

    return {
        "mean_delta_pp": float(per_seed.mean()),
        "question_ci95_pp": bootstrap_ci(differences),
        "seed_sd_pp": float(per_seed.std(ddof=1)),
        "per_seed_pp": per_seed.tolist(),
        "per_seed_ci95_pp": [bootstrap_ci(d) for d in differences],
    }


def panel_comparison():
    panels = {}

    names = {
        "GSM8K": "qwen1.5b_p128_s64_rp1",
        "ARC": "arc_qwen1.5b_p128_s64_rp1",
    }

    for dataset, name in names.items():
        panels[dataset] = read_json(M / f"gradient_panel_{name}/summary.json")

    rules = {
        "C0": "C0 full, b=0.5",
        "C1": "C1 shortest-6, b=0.5",
        "C2": "C2 random-6, b=0.5",
        "C3": "C3* exact q, b=0.5",
        "C4": "C4 KM (window 20 groups), cap 10, b=0.5",
        "C5": "C5 ε=0.5, group-conditional, b=0.5",
    }

    out = {}

    for cond, rule in rules.items():
        out[cond] = {}

        for dataset, panel in panels.items():
            d = panel["rules"][rule]["decomposed"]

            out[cond][dataset] = {
                "bias": d["per_prompt"],
                "scale_matched_bias": (d["per_prompt_scale_matched"]),
                "variance": d["within_var"],
            }

    return out


def main():
    ds = load_from_disk(str(ROOT / "data/arc_challenge"))

    train = [prepare_arc_example(ex) for ex in ds["train"]]

    test = [prepare_arc_example(ex) for ex in ds["test"]]

    pretrained, pre_summary = evaluation("pretrained", test)

    predictions = {"pretrained": np.repeat(pretrained[None, :], 3, axis=0)}

    training = {}
    accuracy = {}
    prompt_orders = {}
    revision = pre_summary["dataset_revision"]
    parser_hash = pre_summary["arc_interface_sha256"]

    for cond in STEMS:
        predictions[cond] = []
        training[cond] = {}
        prompt_orders[cond] = {}

        for seed in SEEDS:
            rewards, summary = evaluation(cond, test, seed)

            assert summary["dataset_revision"] == revision

            assert summary["arc_interface_sha256"] == parser_hash

            predictions[cond].append(rewards)

            order, diagnostics = training_checks(cond, seed, train)

            prompt_orders[cond][seed] = order
            training[cond][seed] = diagnostics

            print(
                f"{cond}, seed={seed}: PASS",
                flush=True,
            )

        predictions[cond] = np.stack(predictions[cond])

        acc = predictions[cond].mean(axis=1) * 100

        accuracy[cond] = {
            "per_seed_percent": acc.tolist(),
            "mean_percent": float(acc.mean()),
            "seed_sd_pp": float(acc.std(ddof=1)),
        }

    for seed in SEEDS:
        for cond in STEMS:
            assert prompt_orders[cond][seed] == prompt_orders["C0"][seed], (cond, seed)

    comparisons = {f"{a}_vs_{b}": compare(predictions[a], predictions[b]) for a, b in PAIRS}

    cross_dataset = panel_comparison()

    gsm = read_json(M / "seed_analysis.json")

    gsm_keys = {
        "C1": "shortest",
        "C2": "random",
        "C4": "c4",
        "C5": "eps",
    }

    downstream_cross_dataset = {
        c: {
            "GSM8K": gsm["pooled"][k],
            "ARC": comparisons[f"{c}_vs_C0"],
        }
        for c, k in gsm_keys.items()
    }

    out = {
        "dataset": "ARC-Challenge",
        "dataset_revision": revision,
        "arc_interface_sha256": parser_hash,
        "test_examples": N,
        "training_seeds": list(SEEDS),
        "bootstrap_resamples": N_BOOT,
        "bootstrap_seed": 42,
        "pretrained_accuracy_percent": (float(pretrained.mean() * 100)),
        "same_prompt_per_step_within_seed": True,
        "accuracy": accuracy,
        "comparisons": comparisons,
        "training_diagnostics": training,
        "cross_dataset_gradient_panel": cross_dataset,
        "cross_dataset_downstream": downstream_cross_dataset,
    }

    (M / "arc_seed_analysis.json").write_text(json.dumps(out, indent=2) + "\n")

    lines = [
        "# ARC-Challenge multi-seed analysis",
        "",
        "All 15 training runs and 16 evaluations validated.",
        "Training: H100 NVL. Evaluation: L40S.",
        "Identical prompt order within each training seed.",
        "",
        f"Pretrained accuracy: {pretrained.mean() * 100:.2f}%.",
        "",
        "## Held-out accuracy",
        "",
        "| Condition | Seed 42 | Seed 43 | Seed 44 | Mean | Seed SD (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for c, r in accuracy.items():
        cells = " | ".join(f"{v:.2f}%" for v in r["per_seed_percent"])

        lines.append(
            f"| {c} {LABELS[c]} | {cells} | {r['mean_percent']:.2f}% | {r['seed_sd_pp']:.2f} |"
        )

    lines += [
        "",
        "## Paired accuracy differences (percentage points)",
        "",
        "| Comparison | Seed 42 | Seed 43 | Seed 44 | Mean | Question 95% CI | Seed SD |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]

    for name, r in comparisons.items():
        lo, hi = r["question_ci95_pp"]

        cells = " | ".join(f"{v:+.2f}" for v in r["per_seed_pp"])

        lines.append(
            f"| {name} | {cells} | "
            f"{r['mean_delta_pp']:+.2f} | "
            f"[{lo:+.2f}, {hi:+.2f}] | "
            f"{r['seed_sd_pp']:.2f} |"
        )

    lines += [
        "",
        "Intervals resample the same test questions across "
        "all three fixed training seeds. They do not capture "
        "training-seed uncertainty. Seed SD is reported "
        "separately; three seeds provide limited statistical power.",
        "",
        "## Cross-dataset gradient panel",
        "",
        "| Condition | GSM8K bias | ARC bias | GSM8K variance | ARC variance |",
        "|---|---:|---:|---:|---:|",
    ]

    for c, r in cross_dataset.items():
        g, a = r["GSM8K"], r["ARC"]

        lines.append(
            f"| {c} | {g['bias']:.3f} | "
            f"{a['bias']:.3f} | "
            f"{g['variance']:.2f} | "
            f"{a['variance']:.2f} |"
        )

    lines += [
        "",
        "## Cross-dataset downstream comparison",
        "",
        "Mean paired difference to full-group training, pp.",
        "",
        "| Condition | GSM8K mean [95% CI] | ARC mean [95% CI] |",
        "|---|---|---|",
    ]

    for c, r in downstream_cross_dataset.items():
        g, a = r["GSM8K"], r["ARC"]

        gl, gh = g["question_boot_ci95_pp"]
        al, ah = a["question_ci95_pp"]

        lines.append(
            f"| {c} | "
            f"{g['mean_diff_pp']:+.2f} [{gl:+.2f}, {gh:+.2f}] | "
            f"{a['mean_delta_pp']:+.2f} [{al:+.2f}, {ah:+.2f}] |"
        )

    lines += [
        "",
        "## Training diagnostics",
        "",
        "| Condition | Mean reward | Mean tokens | Grad RMS | Max grad norm | Mean ESS |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for c, by_seed in training.items():
        rs = list(by_seed.values())

        mean = lambda k: np.mean([r[k] for r in rs])

        lines.append(
            f"| {c} | {mean('reward_rate'):.3f} | "
            f"{mean('mean_length'):.2f} | "
            f"{mean('rms_grad_norm'):.3f} | "
            f"{max(r['max_grad_norm'] for r in rs):.3f} | "
            f"{mean('mean_ess'):.2f} |"
        )

    lines += [
        "",
        "## Limitations",
        "",
        "- Gradient measurements use frozen-model LM-head sketches.",
        "- Bias is relative to an empirical response distribution.",
        "- All eight rollouts are generated before selection.",
        "- No actual straggler-dropping speedup is established.",
        "- Downstream results are conditional on the fixed decoding configuration.",
        "- Three seeds do not establish statistical equivalence.",
        "- GSM8K and ARC have different task distributions and prompts.",
        "",
    ]

    report = "\n".join(lines)

    path = ROOT / "analysis/real/ARC_SEED_ANALYSIS.md"
    path.write_text(report + "\n")

    print()
    print(report)


if __name__ == "__main__":
    main()

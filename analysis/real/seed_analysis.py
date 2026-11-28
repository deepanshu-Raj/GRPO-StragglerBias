"""Multi-seed accuracy comparison and checks for the RCC training runs.  [Aniket]

Inputs: the confirmatory GSM8K evaluations (1,191 held-out questions, greedy) and training logs.
  seed 42: the Cronus runs (Deepanshu) for full / shortest-6 / random-6 / eps-wait, C4 from RCC
  seeds 43, 44: RCC runs (scripts/train_grpo_online_correction.py, job array on Midway3)
  RCC replicas of the four seed-42 runs, if present, are reported separately as a check.

Checks (written first):
  * calibration: the RCC re-evaluation of the pretrained model vs Cronus, per question;
  * pairing: every run's per-step reference answers equal the Cronus full-group seed-42 run's,
    so all runs saw the same prompt at each step;
  * gradient norms: largest pre-clip norm per run (RCC runs train with clipping off).
Results: per seed, accuracy and the paired difference to full group of the same seed
(bootstrap over questions); across seeds, the mean difference with (a) a question bootstrap
that resamples the same questions in every seed and (b) the seed-to-seed spread. Three seeds
give little power for (b); both are reported.

    .venv/bin/python analysis/real/seed_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results" / "metrics"
STEM = {
    "full": "full_group",
    "shortest": "shortest6",
    "random": "random6",
    "eps": "occasional_full_group_eps0.5",
    "c4": "c4_km_cap10",
}
LABEL = {
    "full": "Full group",
    "shortest": "Shortest-6",
    "random": "Random-6",
    "eps": "ε-wait (ε=0.5)",
    "c4": "C4 (KM q, cap 10)",
}
SEEDS = (42, 43, 44)
N_Q, N_BOOT = 1191, 10000


def run_name(cond: str, seed: int, rcc: bool) -> str:
    return f"{STEM[cond]}_constant_baseline_qwen2.5-1.5b_t1.0_seed{seed}" + ("_rcc" if rcc else "")


def source(cond: str, seed: int) -> str | None:
    """Run used for (cond, seed): Cronus for the four seed-42 runs, else RCC."""
    rcc = not (seed == 42 and cond != "c4")
    name = run_name(cond, seed, rcc)
    return name if (M / f"gsm8k_confirmatory_{name}_summary.json").exists() else None


def correct(name: str) -> dict[int, int]:
    rows = (M / f"gsm8k_confirmatory_{name}_completions.jsonl").read_text().splitlines()
    out = {}
    for line in rows:
        r = json.loads(line)
        if r["dataset_idx"] in out:
            raise ValueError(f"duplicate question in {name}")
        out[int(r["dataset_idx"])] = int(r["reward"] == 1.0)
    if len(out) != N_Q:
        raise ValueError(f"{name}: {len(out)} questions, expected {N_Q}")
    return out


def step_answers(name: str) -> list[str]:
    first = {}
    for line in (M / name / "rollouts.jsonl").read_text().splitlines():
        r = json.loads(line)
        first.setdefault(r["reward_batch_index"], r["reference_answer"])
    return [first[i] for i in sorted(first)]


def max_grad_norm(name: str) -> float | None:
    p = M / name / "trainer_metrics.jsonl"
    if not p.exists():
        return None
    g = [json.loads(x).get("grad_norm") for x in p.read_text().splitlines()]
    g = [x for x in g if x is not None]
    return float(max(g)) if g else None


def boot_ci(vals: np.ndarray, idx: np.ndarray) -> list[float]:
    """vals [..., N_Q] per-question differences; idx [N_BOOT, N_Q] shared resample indices."""
    m = vals[..., idx].mean(-1)
    if m.ndim > 1:  # several seeds: average over seeds inside each resample
        m = m.mean(0)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> None:
    rng = np.random.default_rng(42)
    idx = rng.integers(0, N_Q, size=(N_BOOT, N_Q))
    out: dict = {"checks": {}, "per_seed": {}, "pooled": {}}

    # calibration
    rcc_pre = "pretrained_constant_baseline_qwen2.5-1.5b_t1.0_seed42_rcc"
    if (M / f"gsm8k_confirmatory_{rcc_pre}_summary.json").exists():
        a = correct("pretrained_constant_baseline_qwen2.5-1.5b_t1.0_seed42")
        b = correct(rcc_pre)
        q = sorted(a)
        if sorted(b) != q:
            raise ValueError("calibration: different question sets")
        out["checks"]["calibration"] = {
            "cronus_correct": sum(a.values()),
            "rcc_correct": sum(b.values()),
            "questions_disagreeing": int(sum(a[i] != b[i] for i in q)),
        }

    # pairing and grad norms
    ref = step_answers(run_name("full", 42, False))
    pairing, norms = {}, {}
    names = {source(c, s) for c in STEM for s in SEEDS} | {
        run_name(c, 42, True) for c in STEM if c != "c4"
    }
    for name in sorted(n for n in names if n and (M / n / "rollouts.jsonl").exists()):
        pairing[name] = step_answers(name) == ref
        norms[name] = max_grad_norm(name)
    out["checks"]["same_prompt_each_step"] = pairing
    out["checks"]["max_pre_clip_grad_norm"] = norms

    # accuracies and paired differences
    acc = {}
    for s in SEEDS:
        full = source("full", s)
        if full is None:
            continue
        f = correct(full)
        q = sorted(f)
        fv = np.array([f[i] for i in q])
        per = {"full": {"run": full, "accuracy": float(fv.mean())}}
        for c in STEM:
            if c == "full" or (name := source(c, s)) is None:
                continue
            x = correct(name)
            d = np.array([x[i] for i in q]) - fv
            acc.setdefault(c, {})[s] = d
            per[c] = {
                "run": name,
                "accuracy": float(np.mean([x[i] for i in q])),
                "diff_pp": 100 * float(d.mean()),
                "diff_ci95_pp": [100 * v for v in boot_ci(d, idx)],
            }
        out["per_seed"][s] = per
    for c, by_seed in acc.items():
        D = np.stack([by_seed[s] for s in sorted(by_seed)])
        seed_means = 100 * D.mean(1)
        out["pooled"][c] = {
            "seeds": sorted(by_seed),
            "mean_diff_pp": float(seed_means.mean()),
            "question_boot_ci95_pp": [100 * v for v in boot_ci(D, idx)],
            "seed_sd_pp": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else None,
            "per_seed_pp": [float(v) for v in seed_means],
        }

    (M / "seed_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    write_md(out)


def write_md(o: dict) -> None:
    pp = lambda v: f"{v:+.2f}"  # noqa: E731
    L = [
        "# Multi-seed accuracy on held-out GSM8K (1,191 questions, greedy)",
        "",
        "Generated by `analysis/real/seed_analysis.py`. Seed 42: Cronus runs (C4 from RCC); "
        "seeds 43 and 44: RCC Midway3 (A100). Differences are vs full-group training with the "
        "same seed, in percentage points, paired by question; CIs from 10,000 question "
        "bootstrap resamples (shared across seeds when pooling). Training: 150 steps × one "
        "prompt, constant baseline 0.5.",
        "",
        "## Checks",
        "",
    ]
    c = o["checks"].get("calibration")
    if c:
        L.append(
            f"* Calibration: the pretrained model re-evaluated on RCC gets {c['rcc_correct']}/1191 "
            f"(Cronus {c['cronus_correct']}/1191); {c['questions_disagreeing']} questions differ."
        )
    bad = [n for n, ok in o["checks"]["same_prompt_each_step"].items() if not ok]
    L.append(
        f"* Same prompt at each step as the Cronus full-group seed-42 run: "
        f"{len(o['checks']['same_prompt_each_step']) - len(bad)} of "
        f"{len(o['checks']['same_prompt_each_step'])} runs" + (f" (NOT: {bad})" if bad else "")
    )
    gn = {k: v for k, v in o["checks"]["max_pre_clip_grad_norm"].items() if v is not None}
    if gn:
        top = max(gn, key=gn.get)
        L.append(
            f"* Largest pre-clip gradient norm over all runs: {gn[top]:.2f} ({top}); "
            f"{sum(v > 1 for v in gn.values())} runs exceed 1.0."
        )
    L += [
        "",
        "## Per seed",
        "",
        "| condition | " + " | ".join(f"seed {s}" for s in o["per_seed"]) + " |",
        "|---|" + "---|" * len(o["per_seed"]),
    ]
    for cnd in STEM:
        cells = []
        for per in o["per_seed"].values():
            r = per.get(cnd)
            if r is None:
                cells.append("–")
            elif cnd == "full":
                cells.append(f"{100 * r['accuracy']:.2f}%")
            else:
                lo, hi = r["diff_ci95_pp"]
                cells.append(
                    f"{100 * r['accuracy']:.2f}% ({pp(r['diff_pp'])} [{pp(lo)}, {pp(hi)}])"
                )
        L.append(f"| {LABEL[cnd]} | " + " | ".join(cells) + " |")
    L += [
        "",
        "## Pooled over seeds (difference to full group, pp)",
        "",
        "| condition | seeds | mean | question-bootstrap 95% CI | seed SD |",
        "|---|---|---|---|---|",
    ]
    for cnd, r in o["pooled"].items():
        lo, hi = r["question_boot_ci95_pp"]
        sd = "–" if r["seed_sd_pp"] is None else f"{r['seed_sd_pp']:.2f}"
        L.append(
            f"| {LABEL[cnd]} | {', '.join(map(str, r['seeds']))} | {pp(r['mean_diff_pp'])} | "
            f"[{pp(lo)}, {pp(hi)}] | {sd} |"
        )
    L += ["", "The question bootstrap ignores training-seed variation; the seed SD shows it.", ""]
    (ROOT / "analysis/real/SEED_ANALYSIS.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

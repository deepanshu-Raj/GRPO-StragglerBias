"""Multi-seed accuracy comparison and checks for the RCC training runs.  [Aniket]

Inputs: the confirmatory GSM8K evaluations (1,191 held-out questions, greedy) and training logs.
  seed 42: the Cronus runs (Deepanshu) for full / shortest-6 / random-6 / eps-wait, C4 from RCC
  seeds 43, 44: RCC runs (scripts/train_grpo_online_correction.py, job array on Midway3)
  RCC replicas of the four seed-42 runs, if present, are reported separately as a check.

Checks (written first):
  * calibration: the RCC re-evaluation of the pretrained model vs Cronus, per question.
    Greedy decoding is not bit-identical across GPUs, so every difference is taken against a
    full-group run from the SAME cluster; a cross-cluster difference is only reported (flagged)
    when no same-cluster full-group run exists yet, and is left out of the pooled results;
  * pairing: every run's per-step reference answers equal those of the full-group run with the
    same seed (TRL shuffles prompts with the training seed, so the order differs across seeds);
  * gradient norms: largest pre-clip norm per run (RCC runs train with clipping off).
Results: per seed, accuracy and the paired difference to full group of the same seed
(bootstrap over questions), and full group vs the pretrained model of the same cluster; across
seeds, the mean difference with (a) a question bootstrap that resamples the same questions in
every seed and (b) the seed-to-seed spread. Three seeds give little power for (b); both are
reported. RCC replicas of the seed-42 Cronus runs, when present, give a cross-cluster check.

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


def exists(name: str) -> bool:
    return (M / f"gsm8k_confirmatory_{name}_summary.json").exists()


def is_rcc(name: str) -> bool:
    return name.endswith("_rcc")


def pretrained(rcc: bool) -> str:
    return "pretrained_constant_baseline_qwen2.5-1.5b_t1.0_seed42" + ("_rcc" if rcc else "")


def comparator(name: str, seed: int) -> tuple[str, bool] | None:
    """Full-group run of the same seed, same cluster if it exists: (name, cross_cluster)."""
    same = run_name("full", seed, is_rcc(name))
    if exists(same):
        return same, False
    other = source("full", seed)
    return (other, True) if other else None


def source(cond: str, seed: int) -> str | None:
    """Run used for (cond, seed): Cronus for the four seed-42 runs, else RCC."""
    rcc = not (seed == 42 and cond != "c4")
    name = run_name(cond, seed, rcc)
    return name if exists(name) else None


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


def same_completions(a: str, b: str) -> list[int]:
    """[identical, total] training completions of two runs, row by row (same prompt order)."""
    ra = (M / a / "rollouts.jsonl").read_text().splitlines()
    rb = (M / b / "rollouts.jsonl").read_text().splitlines()
    same = sum(
        json.loads(x)["completion"] == json.loads(y)["completion"]
        for x, y in zip(ra, rb, strict=True)
    )
    return [int(same), len(ra)]


def max_grad_norm(name: str) -> float | None:
    p = M / name / "trainer_metrics.jsonl"
    if not p.exists():
        return None
    g = [json.loads(x).get("grad_norm") for x in p.read_text().splitlines()]
    g = [x for x in g if x is not None]
    return float(max(g)) if g else None


def c4_weights(name: str) -> dict:
    """Online C4 weights from the recorder's rollouts.jsonl and the raw (uncapped) KM q."""
    rows = [json.loads(x) for x in (M / name / "rollouts.jsonl").read_text().splitlines()]
    raw = [json.loads(x) for x in (M / name / "c4_raw_q.jsonl").read_text().splitlines()]
    w = np.array([r["weight"] for r in rows if r["kept"]])
    q = np.array([v for c in raw for v in c["raw_q"][0] if v is not None])
    ess = []
    for g in sorted({r["reward_batch_index"] for r in rows}):
        x = np.array([r["weight"] for r in rows if r["reward_batch_index"] == g and r["kept"]])
        ess.append(x.sum() ** 2 / (x**2).sum())
    return {
        "mean_weight": float(w.mean()),
        "max_weight": float(w.max()),
        "p99_weight": float(np.percentile(w, 99)),
        "capped_fraction": float((q < 0.1).mean()),
        "mean_ess_kept": float(np.mean(ess)),
        "steps_using_current_group": int(sum(c["used_current"] for c in raw)),
    }


def boot_ci(vals: np.ndarray, idx: np.ndarray) -> list[float]:
    """vals [..., N_Q] per-question differences; idx [N_BOOT, N_Q] shared resample indices."""
    m = vals[..., idx].mean(-1)
    if m.ndim > 1:  # several seeds: average over seeds inside each resample
        m = m.mean(0)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> None:
    rng = np.random.default_rng(42)
    idx = rng.integers(0, N_Q, size=(N_BOOT, N_Q))
    out: dict = {"checks": {}, "per_seed": {}, "pooled": {}, "pooled_all_runs": {}}

    # calibration
    if exists(pretrained(True)):
        a = correct(pretrained(False))
        b = correct(pretrained(True))
        q = sorted(a)
        if sorted(b) != q:
            raise ValueError("calibration: different question sets")
        out["checks"]["calibration"] = {
            "cronus_correct": sum(a.values()),
            "rcc_correct": sum(b.values()),
            "questions_disagreeing": int(sum(a[i] != b[i] for i in q)),
        }

    # pairing and grad norms
    pairing, norms, order = {}, {}, {}
    names = {source(c, s) for c in STEM for s in SEEDS} | {
        run_name(c, 42, True) for c in STEM if c != "c4"
    }
    ref42 = step_answers(run_name("full", 42, False))
    for name in sorted(n for n in names if n and (M / n / "rollouts.jsonl").exists()):
        seed = int(name.split("_seed")[1][:2])
        ref = source("full", seed)
        pairing[name] = ref is not None and step_answers(name) == step_answers(ref)
        norms[name] = max_grad_norm(name)
    for s in SEEDS[1:]:
        if (ref := source("full", s)) is not None:
            order[s] = int(sum(a == b for a, b in zip(step_answers(ref), ref42, strict=True)))
    out["c4_weights"] = {
        s: c4_weights(n)
        for s in SEEDS
        if (n := source("c4", s)) and (M / n / "c4_raw_q.jsonl").exists()
    }
    out["checks"]["same_prompt_each_step"] = pairing
    out["checks"]["steps_with_seed42_prompt"] = order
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
        pre = correct(pretrained(is_rcc(full)))
        d = fv - np.array([pre[i] for i in q])
        per["full"]["vs_pretrained_pp"] = 100 * float(d.mean())
        per["full"]["vs_pretrained_ci95_pp"] = [100 * v for v in boot_ci(d, idx)]
        for c in STEM:
            if c == "full" or (name := source(c, s)) is None:
                continue
            ref, cross = comparator(name, s)
            r = correct(ref)
            x = correct(name)
            d = np.array([x[i] for i in q]) - np.array([r[i] for i in q])
            if not cross:
                acc.setdefault(c, {})[s] = d
            per[c] = {
                "run": name,
                "vs": ref,
                "cross_cluster": cross,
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

    # cross-cluster check: RCC replicas of the four seed-42 Cronus runs
    rep = {}
    if exists(run_name("full", 42, True)):
        fc, fr = correct(run_name("full", 42, False)), correct(run_name("full", 42, True))
        q = sorted(fc)
        for c in STEM:
            if c == "c4" or not exists(run_name(c, 42, True)):
                continue
            xc, xr = correct(run_name(c, 42, False)), correct(run_name(c, 42, True))
            ac = np.array([xc[i] for i in q])
            ar = np.array([xr[i] for i in q])
            rep[c] = {
                "cronus_accuracy": float(ac.mean()),
                "rcc_accuracy": float(ar.mean()),
                "questions_disagreeing": int((ac != ar).sum()),
            }
            rep[c]["identical_training_completions"] = same_completions(
                run_name(c, 42, False), run_name(c, 42, True)
            )
            if c == "full":
                pre = correct(pretrained(True))
                d = ar - np.array([pre[i] for i in q])
                rep[c]["rcc_vs_pretrained_pp"] = 100 * float(d.mean())
                rep[c]["rcc_vs_pretrained_ci95_pp"] = [100 * v for v in boot_ci(d, idx)]
            else:
                dc = ac - np.array([fc[i] for i in q])
                dr = ar - np.array([fr[i] for i in q])
                rep[c] |= {
                    "cronus_diff_pp": 100 * float(dc.mean()),
                    "rcc_diff_pp": 100 * float(dr.mean()),
                    "rcc_diff_ci95_pp": [100 * v for v in boot_ci(dr, idx)],
                }
                acc_all = dict(acc.get(c, {}))
                acc_all["42-rcc"] = dr
                D = np.stack(list(acc_all.values()))
                means = 100 * D.mean(1)
                out["pooled_all_runs"][c] = {
                    "runs": list(map(str, acc_all)),
                    "mean_diff_pp": float(means.mean()),
                    "question_boot_ci95_pp": [100 * v for v in boot_ci(D, idx)],
                    "run_sd_pp": float(means.std(ddof=1)),
                    "per_run_pp": [float(v) for v in means],
                }
    if "c4" in out["pooled"]:  # C4 has no Cronus run: all its runs are already in "pooled"
        r = out["pooled"]["c4"]
        out["pooled_all_runs"]["c4"] = {
            "runs": list(map(str, r["seeds"])),
            "mean_diff_pp": r["mean_diff_pp"],
            "question_boot_ci95_pp": r["question_boot_ci95_pp"],
            "run_sd_pp": r["seed_sd_pp"],
            "per_run_pp": r["per_seed_pp"],
        }
    out["replicas_seed42"] = rep

    (M / "seed_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    write_md(out)


def write_md(o: dict) -> None:
    pp = lambda v: f"{v:+.2f}"  # noqa: E731
    ci = lambda r, k: f"[{pp(r[k][0])}, {pp(r[k][1])}]"  # noqa: E731
    L = [
        "# Multi-seed accuracy on held-out GSM8K (1,191 questions, greedy)",
        "",
        "Generated by `analysis/real/seed_analysis.py`. Seed 42: Cronus (H100) runs for full / "
        "shortest-6 / random-6 / ε-wait, C4 on RCC; seeds 43 and 44: RCC Midway3 (A100). "
        "Differences are vs full-group training with the same seed on the same cluster, in "
        "percentage points, paired by question; CIs from 10,000 question bootstrap resamples "
        "(shared across seeds when pooling). Training: 150 steps × one prompt, constant "
        "baseline 0.5.",
        "",
        "## Checks",
        "",
    ]
    c = o["checks"].get("calibration")
    if c:
        L.append(
            f"* Calibration: the pretrained model re-evaluated on RCC gets {c['rcc_correct']}/1191 "
            f"(Cronus {c['cronus_correct']}/1191); {c['questions_disagreeing']} questions differ. "
            "Greedy decoding is not bit-identical across GPUs, so accuracy differences are only "
            "taken within a cluster."
        )
    sp = o["checks"]["same_prompt_each_step"]
    bad = [n for n, ok in sp.items() if not ok]
    L.append(
        f"* Same prompt at each step as the full-group run of the same seed: "
        f"{len(sp) - len(bad)} of {len(sp)} runs" + (f" (NOT: {bad})" if bad else "") + "."
    )
    if order := o["checks"].get("steps_with_seed42_prompt"):
        L.append(
            "* Prompt order differs across seeds (TRL shuffles with the training seed): steps "
            "with the seed-42 prompt: "
            + ", ".join(f"seed {s} {n}/150" for s, n in order.items())
            + "."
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
        "Accuracy (difference to full group [95% CI]). † = against the other cluster's "
        "full-group run (no same-cluster run yet); not pooled.",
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
                cells.append(
                    f"{100 * r['accuracy']:.2f}% (vs pretrained {pp(r['vs_pretrained_pp'])} "
                    f"{ci(r, 'vs_pretrained_ci95_pp')})"
                )
            else:
                mark = "†" if r["cross_cluster"] else ""
                cells.append(
                    f"{100 * r['accuracy']:.2f}% ({pp(r['diff_pp'])} {ci(r, 'diff_ci95_pp')}{mark})"
                )
        L.append(f"| {LABEL[cnd]} | " + " | ".join(cells) + " |")
    L += [
        "",
        "## Pooled over seeds (difference to full group, pp; same-cluster comparisons only)",
        "",
        "| condition | seeds | mean | question-bootstrap 95% CI | seed SD |",
        "|---|---|---|---|---|",
    ]
    for cnd, r in o["pooled"].items():
        sd = "–" if r["seed_sd_pp"] is None else f"{r['seed_sd_pp']:.2f}"
        L.append(
            f"| {LABEL[cnd]} | {', '.join(map(str, r['seeds']))} | {pp(r['mean_diff_pp'])} | "
            f"{ci(r, 'question_boot_ci95_pp')} | {sd} |"
        )
    L += ["", "The question bootstrap ignores training-seed variation; the seed SD shows it.", ""]
    if o.get("c4_weights"):
        L += [
            "## C4 weights during training (kept responses; cap 10 = raw q below 0.1)",
            "",
            "| seed | mean w | p99 w | max w | capped | mean ESS of 6 kept | steps on own group |",
            "|---|---|---|---|---|---|---|",
        ]
        for sd, r in o["c4_weights"].items():
            L.append(
                f"| {sd} | {r['mean_weight']:.2f} | {r['p99_weight']:.2f} | {r['max_weight']:.2f} "
                f"| {100 * r['capped_fraction']:.1f}% | {r['mean_ess_kept']:.2f} "
                f"| {r['steps_using_current_group']} |"
            )
        L += [
            "",
            "The first step has an empty buffer, so its q comes from its own group.",
            "",
        ]
    if o.get("replicas_seed42"):
        L += [
            "## Cross-cluster check: RCC replicas of the seed-42 runs",
            "",
            "| condition | Cronus acc | RCC acc | questions differing | Cronus diff "
            "| RCC diff [95% CI] |",
            "|---|---|---|---|---|---|",
        ]
        for cnd, r in o["replicas_seed42"].items():
            tail = (
                f"{pp(r['cronus_diff_pp'])} | {pp(r['rcc_diff_pp'])} {ci(r, 'rcc_diff_ci95_pp')}"
                if "rcc_diff_pp" in r
                else f"– | (vs pretrained, RCC: {pp(r['rcc_vs_pretrained_pp'])} "
                f"{ci(r, 'rcc_vs_pretrained_ci95_pp')})"
            )
            L.append(
                f"| {LABEL[cnd]} | {100 * r['cronus_accuracy']:.2f}% "
                f"| {100 * r['rcc_accuracy']:.2f}% | {r['questions_disagreeing']} | {tail} |"
            )
        n = next(iter(o["replicas_seed42"].values()))["identical_training_completions"]
        L += [
            "",
            f"Same seed and prompts, different GPU: only {n[0]} of {n[1]} training completions "
            "are identical (the runs diverge in the first step), so each rerun is a fresh draw "
            "of the rollouts.",
            "",
            "## Pooled over all runs (seeds 42-44 plus the seed-42 A100 reruns; pp vs full group)",
            "",
            "| condition | runs | mean | question-bootstrap 95% CI | run SD | per run |",
            "|---|---|---|---|---|---|",
        ]
        for cnd, r in o["pooled_all_runs"].items():
            L.append(
                f"| {LABEL[cnd]} | {', '.join(r['runs'])} | {pp(r['mean_diff_pp'])} | "
                f"{ci(r, 'question_boot_ci95_pp')} | {r['run_sd_pp']:.2f} | "
                + ", ".join(pp(v) for v in r["per_run_pp"])
                + " |"
            )
        L.append("")
    (ROOT / "analysis/real/SEED_ANALYSIS.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

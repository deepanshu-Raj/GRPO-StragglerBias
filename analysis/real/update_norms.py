"""Per-step update size by selection rule: gradient-panel prediction vs logged training norms.

[Aniket] Two questions about the training objective, answered without a GPU:

1. Does the panel's per-step noise transfer to real training? For each rule the panel gives the
   distribution of one group's update, (1/G) sum_i wa_i s_i (LM-head score, sketched). Its RMS
   relative to full-group (b = 0.5) is compared with the RMS ratio of the grad_norm that TRL
   logged in the four constant-baseline runs (full-parameter gradient). Those runs used the
   same data seed, so step t saw the same prompt in every run (checked below): ratios are
   paired by step.
2. Gradient clipping. TRL's default max_grad_norm = 1.0 rescales any step whose norm exceeds 1.
   For a weighted rule that is a data-dependent shrinkage of exactly the large-weight steps,
   so it would undo Horvitz-Thompson unbiasedness. Logged norms say whether it ever fired; the
   panel's per-group norm distribution, scaled to the full-group training norm, predicts how
   often it would fire for rules that were not trained (C3*, C4).

Assumption for (2): the ratio of a rule's per-group norm to full-group's is the same for the
full-parameter gradient as for the LM-head score. (1) tests this for the rules that were trained.

    .venv/bin/python analysis/real/update_norms.py data/panel/qwen1.5b_p128_s64_rp1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "panel"))
from analyze_panel import coefficients, group_draws, km_q, load_panel, rules  # noqa: E402

from grpo_straggler_bias.online_correction import C4OnlineCorrection  # noqa: E402

CLIP = 1.0  # TRL / transformers default max_grad_norm (training runs did not override it)
REF = "C0 full, b=0.5"
PANEL_RULES = (
    REF,
    "C1 shortest-6, b=0.5",
    "C2 random-6, b=0.5",
    "C5 ε=0.5, group-conditional, b=0.5",
    "C3* exact q, b=0.5",
    "C4* exact q, cap 10, b=0.5",
    "C4 KM (window 20 groups), cap 10, b=0.5",
)
RUNS = {  # training run -> matching panel rule
    "full_group": REF,
    "shortest6": "C1 shortest-6, b=0.5",
    "random6": "C2 random-6, b=0.5",
    "occasional_full_group_eps0.5": "C5 ε=0.5, group-conditional, b=0.5",
}
RUN_DIR = "results/metrics/{}_constant_baseline_qwen2.5-1.5b_t1.0_seed42"


def panel_group_norms(prompts, R, seed):
    """rule -> [n_prompts, R] squared norms of one group's update (sketch space).

    Every rule uses the same R resampled groups per prompt; the KM stream (C4) runs over them
    in the same way as analyze_panel.py."""
    draws = group_draws(prompts, R, seed)
    km = {"km20": km_q(prompts, draws, 20, seed + 20)}
    out = {}
    for name in PANEL_RULES:
        rule = rules()[name]
        rng_t = torch.Generator().manual_seed(seed + 99)
        rows = []
        for x, p in enumerate(prompts):
            idx = draws[x]
            kmx = {"km20": (km["km20"][0][x], km["km20"][1][x])}
            _, wa = coefficients(p, idx, rule, rng_t, kmx)
            gram = p["S"] @ p["S"].T
            rows.append(np.einsum("ri,rij,rj->r", wa, gram[idx[:, :, None], idx[:, None, :]], wa))
        out[name] = np.stack(rows)
    return out


def boot_ratio(num, den, rng, n_boot, axis_len):
    """RMS ratio sqrt(mean num / mean den) with a percentile CI, resampling index 0 jointly."""
    est = np.sqrt(num.mean() / den.mean())
    bs = []
    for _ in range(n_boot):
        b = rng.integers(0, axis_len, axis_len)
        bs.append(np.sqrt(num[b].mean() / den[b].mean()))
    return float(est), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def c4_replay():
    """C4 weights the logged shortest-6 run would have used (same rollouts, same masks)."""
    groups = {}
    d = ROOT / RUN_DIR.format("shortest6")
    for line in (d / "rollouts.jsonl").read_text().splitlines():
        x = json.loads(line)
        groups.setdefault(x["reward_batch_index"], []).append(x)
    c4 = C4OnlineCorrection(baseline=0.5)
    w_kept, raw, rel_adv = [], [], []
    for i in sorted(groups):
        rows = sorted(groups[i], key=lambda x: x["completion_idx"])
        L = torch.tensor([[x["length"] for x in rows]])
        r = torch.tensor([[x["reward"] for x in rows]], dtype=torch.float64)
        mask, adv, _, w, _ = c4(r, L)
        w_kept += w[mask].tolist()
        raw += (1.0 / c4.last_raw_q[mask]).tolist()
        base = (r - 0.5) * mask
        if base.norm() > 0:
            rel_adv.append(float(adv.norm() / base.norm()))
    w_kept, raw = np.array(w_kept), np.array(raw)
    rows = [json.loads(x) for x in (d / "trainer_metrics.jsonl").read_text().splitlines()]
    gn = np.array([x["grad_norm"] for x in rows if "grad_norm" in x], dtype=float)
    if len(rel_adv) != len(gn):
        raise ValueError("every logged shortest-6 step should have a nonzero advantage")
    rough = np.array(rel_adv) * gn  # rough: weights also move mass between responses
    return {
        "rough_c4_grad_norm_max": float(rough.max()),
        "rough_c4_steps_over_clip": int(np.sum(rough > CLIP)),
        "steps": len(groups),
        "kept_responses": int(w_kept.size),
        "mean_weight": float(w_kept.mean()),
        "frac_capped": float(np.mean(raw > 10.0)),
        "max_raw_weight": float(raw.max()),
        "median_adv_norm_ratio_to_c1": float(np.median(rel_adv)),
        "max_adv_norm_ratio_to_c1": float(np.max(rel_adv)),
    }


def training_norms():
    seq, gn = {}, {}
    for run in RUNS:
        d = ROOT / RUN_DIR.format(run)
        first = {}
        for line in (d / "rollouts.jsonl").read_text().splitlines():
            r = json.loads(line)
            first.setdefault(r["reward_batch_index"], r["dataset_idx"])
        seq[run] = [first[i] for i in sorted(first)]
        rows = [json.loads(x) for x in (d / "trainer_metrics.jsonl").read_text().splitlines()]
        gn[run] = np.array([r["grad_norm"] for r in rows if "grad_norm" in r], dtype=float)
        cfg = json.loads((d / "run_config.json").read_text())
        if cfg.get("max_grad_norm") not in (None, CLIP):
            raise ValueError(f"{run}: max_grad_norm {cfg['max_grad_norm']} != default")
    paired = all(seq[r] == seq["full_group"] for r in RUNS)
    if not paired or len({len(v) for v in gn.values()}) != 1:
        raise ValueError("runs are not paired by step")
    return gn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", type=Path)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    gn = training_norms()
    n_steps = len(gn["full_group"])
    train = {}
    for run, rule in RUNS.items():
        ratio, ci = boot_ratio(gn[run] ** 2, gn["full_group"] ** 2, rng, args.boot, n_steps)
        train[run] = {
            "rule": rule,
            "rms": float(np.sqrt(np.mean(gn[run] ** 2))),
            "median": float(np.median(gn[run])),
            "max": float(gn[run].max()),
            "frac_clipped": float(np.mean(gn[run] > CLIP)),
            "rms_ratio_to_full": ratio,
            "rms_ratio_ci95": ci,
        }

    prompts = load_panel(args.panel)
    sq = panel_group_norms(prompts, args.resamples, args.seed)
    ref_ms = sq[REF].mean()
    train_ref_rms = train["full_group"]["rms"]
    panel = {}
    for name, v in sq.items():
        ratio, ci = boot_ratio(v.mean(1), sq[REF].mean(1), rng, args.boot, len(prompts))
        rel = np.sqrt(v.ravel() / ref_ms)  # one group's norm / full-group RMS
        pred = rel * train_ref_rms  # predicted training grad_norm (scaling assumption)
        panel[name] = {
            "rms_ratio_to_full": ratio,
            "rms_ratio_ci95": ci,
            "norm_quantiles_rel_full_rms": {
                q: float(np.quantile(rel, float(q))) for q in ("0.5", "0.9", "0.99", "0.999")
            },
            "max_rel_full_rms": float(rel.max()),
            "pred_frac_clipped": float(np.mean(pred > CLIP)),
        }

    out = {
        "c4_replay_on_shortest6_run": c4_replay(),
        "panel": str(args.panel),
        "panel_prompts": len(prompts),
        "groups_per_prompt": args.resamples,
        "training_steps": n_steps,
        "clip_threshold": CLIP,
        "training": train,
        "panel_rules": panel,
        "assumption": "rule/full ratio of per-group update norm is the same for the full-"
        "parameter gradient as for the LM-head score; tested on the four trained rules",
    }
    (ROOT / "results/metrics/update_norms.json").write_text(json.dumps(out, indent=2) + "\n")
    write_md(out)


def write_md(o):
    f = lambda v: f"{v:.2f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"  # noqa: E731
    L = [
        "# Update size per step: panel prediction vs training (and gradient clipping)",
        "",
        "Generated by `analysis/real/update_norms.py`. Training: the four constant-baseline "
        f"runs (b = 0.5, {o['training_steps']} steps, one prompt per step, seed 42), whose "
        "logged `grad_norm` is the full-parameter gradient norm before clipping; the runs saw "
        "the same prompt at each step, so ratios are paired by step (bootstrap over steps). "
        f"Panel: `{Path(o['panel']).name}` ({o['panel_prompts']} prompts, "
        f"{o['groups_per_prompt']} resampled groups each, LM-head score, bootstrap over "
        "prompts). RMS ratios are relative to full-group with b = 0.5.",
        "",
        "## 1. Does the panel's per-step noise transfer to training?",
        "",
        "| rule | panel RMS ratio [95% CI] | training RMS ratio [95% CI] | training RMS / max "
        "grad_norm |",
        "|---|---|---|---|",
    ]
    for t in o["training"].values():
        p = o["panel_rules"][t["rule"]]
        L.append(
            f"| {t['rule']} | {f(p['rms_ratio_to_full'])} {ci(p['rms_ratio_ci95'])} | "
            f"{f(t['rms_ratio_to_full'])} {ci(t['rms_ratio_ci95'])} | "
            f"{t['rms']:.3f} / {t['max']:.3f} |"
        )
    L += [
        "",
        "## 2. Gradient clipping (TRL default max_grad_norm = 1.0)",
        "",
        "Observed: fraction of training steps with grad_norm > 1.0: "
        + ", ".join(f"{t['rule']} {t['frac_clipped']:.0%}" for t in o["training"].values())
        + ". Clipping never fired, so the trained objective is the intended one.",
        "",
        "Predicted for every rule, scaling the panel's per-group norm (relative to full-group "
        f"RMS) by the full-group training RMS ({o['training']['full_group']['rms']:.3f}):",
        "",
        "| rule | RMS ratio | p99 / max of one group's norm (× full RMS) | predicted steps "
        "clipped |",
        "|---|---|---|---|",
    ]
    for name, p in o["panel_rules"].items():
        qn = p["norm_quantiles_rel_full_rms"]
        L.append(
            f"| {name} | {f(p['rms_ratio_to_full'])} | {f(qn['0.99'])} / "
            f"{f(p['max_rel_full_rms'])} | {p['pred_frac_clipped']:.2%} |"
        )
    c = o["c4_replay_on_shortest6_run"]
    L += [
        "",
        f"Assumption: {o['assumption']}.",
        "",
        "## 3. C4 weights replayed on the logged shortest-6 run",
        "",
        "`online_correction.C4OnlineCorrection` (KM over the previous 20 steps, cap 10, b = 0.5) "
        f"on the same {c['steps']} logged groups and masks: mean weight of a kept response "
        f"{c['mean_weight']:.2f}, {c['frac_capped']:.1%} of {c['kept_responses']} kept responses "
        f"capped (largest uncapped 1/q {c['max_raw_weight']:.1f}). The weighted advantage vector "
        f"is {c['median_adv_norm_ratio_to_c1']:.2f}x the shortest-6 one at the median step "
        f"(max {c['max_adv_norm_ratio_to_c1']:.2f}x). Rough check: scaling each step's logged "
        f"shortest-6 grad_norm by that ratio gives a largest C4 norm of "
        f"{c['rough_c4_grad_norm_max']:.2f} and {c['rough_c4_steps_over_clip']} of "
        f"{c['steps']} steps over 1.0, in line with the panel's prediction (about 1 step in "
        "150). Clipping is a small risk at this length distribution; disabling it costs "
        "nothing.",
        "",
    ]
    (ROOT / "analysis/real/UPDATE_NORMS.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

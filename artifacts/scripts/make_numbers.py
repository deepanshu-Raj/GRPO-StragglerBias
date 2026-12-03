"""Write artifacts/numbers.tex: every gradient-panel number used by the poster and the report, as
LaTeX macros read from the committed summaries. [Aniket]

    .venv/bin/python artifacts/scripts/make_numbers.py

Use in TeX as \\PN{<panel>}{<key>} (missing keys print a bold ?? and a LaTeX warning).
Panels:
  main   training-matched panel (repetition penalty 1.0) if committed, else the 128 x 64 panel
  pen    128 x 64 panel sampled with repetition penalty 1.1 (checkpoint default)
  small  64 x 32 local panel (repetition penalty 1.1, cap 1024)
\\ifmainmatched is true when `main` is the training-matched panel. Sampler-comparison numbers
(analysis/panel/compare_panels.py) are \\SC{<stat>}{a|b|d}{v|lo|hi} when that file exists.
Update-norm numbers (analysis/real/update_norms.py) are \\UN{<key>}.
Multi-seed accuracy numbers (analysis/real/seed_analysis.py) are \\SD{<key>}; \\ifcfcross is
true while C4 seed 42 is compared against the other cluster's full-group run.
ARC-Challenge: panel `arc` (\\PN{arc}{<key>}); accuracy numbers from
analysis/real/arc_seed_analysis.py are \\AR{<key>}; panel-vs-training gradient norms
(analysis/real/norm_transfer.py) are \\NT{<key>}; simulated wait savings
(analysis/real/simulated_wait.py) are \\SW{<key>}.
Seed-level intervals (keys ending in tlo/thi) are mean +- t_{0.975, n-1} * SD / sqrt(n) over the
n seeds (or runs): they include training-seed variation, unlike the question bootstrap.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results" / "metrics"
PANELS = {
    "matched": M / "gradient_panel_qwen1.5b_p128_s64_rp1" / "summary.json",
    "pen": M / "gradient_panel_qwen1.5b_p128_s64" / "summary.json",
    "small": M / "gradient_panel_qwen1.5b_p64_s32" / "summary.json",
    "arc": M / "gradient_panel_arc_qwen1.5b_p128_s64_rp1" / "summary.json",
}
ARC = M / "arc_seed_analysis.json"  # analysis/real/arc_seed_analysis.py (Deepanshu)
NORMS = M / "norm_transfer.json"  # analysis/real/norm_transfer.py
WAIT = ROOT / "analysis" / "real" / "SIMULATED_WAIT.json"  # analysis/real/simulated_wait.py
T975 = {2: 4.302653, 3: 3.182446}  # t_{0.975, df}
AR_CONDS = {"sh": "C1", "rd": "C2", "cf": "C4", "ep": "C5"}
COMPARISON = M / "panel_sampler_comparison_p128.json"
UPDATE_NORMS = M / "update_norms.json"  # analysis/real/update_norms.py
SEEDS = M / "seed_analysis.json"  # analysis/real/seed_analysis.py
SD_CONDS = {"sh": "shortest", "rd": "random", "ep": "eps", "cf": "c4"}
UN_RUNS = {"C1": "shortest6", "C2": "random6", "C5": "occasional_full_group_eps0.5"}
RULES = {
    "C0gm": "C0 full, group mean",
    "C0rloo": "C0 full, RLOO",
    "C0b": "C0 full, b=0.5",
    "C1km": "C1 shortest-6, kept mean",
    "C1b": "C1 shortest-6, b=0.5",
    "C2km": "C2 random-6, kept mean",
    "C2b": "C2 random-6, b=0.5",
    "C3b": "C3* exact q, b=0.5",
    "C3wloo": "C3* exact q, weighted LOO",
    "C3htloo": "C3* exact q, HT-LOO",
    "C3ecdfwloo": "C3 group ECDF, weighted LOO",
    "C3ecdfb": "C3 group ECDF, b=0.5",
    "C4star": "C4* exact q, cap 10, b=0.5",
    "C4km": "C4 KM (window 20 groups), cap 10, b=0.5",
    "C4kmlong": "C4 KM (window 160 groups), cap 10, b=0.5",
    "C5ma2": "C5 ε=0.2, marginal π (exact q), b=0.5",
    "C5gc2": "C5 ε=0.2, group-conditional, b=0.5",
    "C5ma5": "C5 ε=0.5, marginal π (exact q), b=0.5",
    "C5gc5": "C5 ε=0.5, group-conditional, b=0.5",
}


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def big(x: float) -> str:
    """Per-group variance: 1 decimal below 100, else thousands separators."""
    return f"{x:.1f}" if x < 100 else f"{round(x):,}".replace(",", "{,}")


def approx(x: float) -> str:
    """Crossover group counts, 2 significant figures."""
    if x < 0:
        return "never"
    if x < 100:
        return f"{round(x)}"
    p = 10 ** (len(str(int(x))) - 2)
    return f"{round(x / p) * p:,}".replace(",", "{,}")


def crossover(R: dict, a: str, b: str) -> float:
    """Groups after which unbiased-ish rule a has lower RMSE than biased rule b."""
    A, B = R[RULES[a]], R[RULES[b]]
    return (A["var1"] - B["var1"]) / (B["rel_bias"] ** 2 - A["rel_bias"] ** 2)


def step_crossover(A: dict, B: dict) -> tuple[float, float, float]:
    """Steps N (one fresh prompt each) after which rule A's summed update has lower error than
    rule B's: equal numerators W + pp^2 + (N-1) sb^2 (the denominator, the true summed
    gradient, is the same for both). Range: B's shared bias at -/+ one jackknife SE."""

    def n_star(sb_b: float) -> float:
        gain = sb_b**2 - A["common_bias"] ** 2
        cost = A["within_var"] + A["per_prompt"] ** 2 - B["within_var"] - B["per_prompt"] ** 2
        if cost <= 0:
            return 1.0
        return 1 + cost / gain if gain > 0 else -1.0

    sb, se = B["common_bias"], B["common_bias_jk_se"]
    return n_star(sb), n_star(sb + se), n_star(max(sb - se, 0.0))


def panel_macros(s: dict) -> dict[str, str]:
    R = s["rules"]
    out = {
        "prompts": str(s["prompts"]),
        "samples": str(s["samples_per_prompt"][0]),
        "responses": f"{s['prompts'] * s['samples_per_prompt'][0]:,}".replace(",", "{,}"),
        "cap": f"{s['max_new_tokens']:,}".replace(",", "{,}"),
        "reppen": f"{s.get('repetition_penalty', 1.1):g}",
        "rewardrate": f2(s["reward_rate"]),
        "meanlen": f"{s['mean_length']:.0f}",
        "trunc": f"{100 * s['truncated_frac']:.1f}",
        "quartergap": f"{s['reward_longest_quarter_minus_rest_pp'] + 0.0:.1f}".replace(
            "-0.0", "0.0"
        ).replace("-", "$-$"),
        "informative": str(s["informative_prompts"]),
        "floor": f3(R[RULES["C3b"]]["rel_bias"]),
        "floorseed": f3(s["mc_check_exact_q_ht_rel_bias_seed2"]),
    }
    for k, name in RULES.items():
        v = R[name]
        lo, hi = v["rel_bias_ci95"]
        out |= {
            f"{k}bias": f3(v["rel_bias"]),
            f"{k}lo": f3(lo),
            f"{k}hi": f3(hi),
            f"{k}cos": f3(v["cosine"]),
            f"{k}scale": f3(v["scale_matched_err"]),
            f"{k}var": big(v["var1"]),
            f"{k}rmseA": f3(v["rmse_150"]),
            f"{k}rmseB": f3(v["rmse_4800"]),
        }
        if "decomposed" in v:  # stable-scale bias (analyze_panel.decompose)
            d = v["decomposed"]
            out |= {
                f"{k}pp": f3(d["per_prompt"]),
                f"{k}ppse": f3(d["per_prompt_jk_se"]),
                f"{k}sb": f3(d["common_bias"]),
                f"{k}sbse": f3(d["common_bias_jk_se"]),
            }
            out["sg"], out["sgse"] = f2(d["common_grad"]), f2(d["common_grad_jk_se"])
            if "within_var" in d:
                out[f"{k}ppsm"] = f3(d["per_prompt_scale_matched"])
                out[f"{k}noise"] = f"{math.sqrt(d['within_var']):.1f}"
    e = s["exact_eq2_shortest_k"]["b=0.5"]
    ci = e["reward_length_term_rel_ci95"], e["baseline_term_rel_ci95"], e["eq2_bias_rel_ci95"]
    out |= {
        "rl": f2(e["reward_length_term_rel"]),
        "rllo": f2(ci[0][0]),
        "rlhi": f2(ci[0][1]),
        "bt": f2(e["baseline_term_rel"]),
        "btlo": f2(ci[1][0]),
        "bthi": f2(ci[1][1]),
        "cosbt": f2(e["cos_baseline_term_g"]).replace("-", "$-$"),
        "eqb": f2(e["eq2_bias_rel"]),
        "relG": f3(e["rel_bias_G_normalised"]),
        "cosG": f3(e["cosine_G_normalised"]),
        "relGzero": f3(s["exact_eq2_shortest_k"]["b=0"]["rel_bias_G_normalised"]),
        "cosGzero": f3(s["exact_eq2_shortest_k"]["b=0"]["cosine_G_normalised"]),
        "Xgcfiveb": approx(crossover(R, "C5gc5", "C1b")),
        "Xgcfivekm": approx(crossover(R, "C5gc5", "C1km")),
        "Xgctwob": approx(crossover(R, "C5gc2", "C1b")),
        "Xgctwokm": approx(crossover(R, "C5gc2", "C1km")),
        "Xhtb": approx(crossover(R, "C3b", "C1b")),
        "Xhtkm": approx(crossover(R, "C3b", "C1km")),
        "Xgctwovskm": approx(crossover(R, "C5gc2", "C4km")),
        "maxscaleerr": f3(max(R[RULES[k]]["scale_matched_err"] for k in ("C0gm", "C2km", "C2b"))),
        "varratio": f"{R[RULES['C3b']]['var1'] / R[RULES['C1b']]['var1']:.0f}",
        # a lower bound: round down, so "RMSE >= x" stays true
        "minrmseA": f"{math.floor(100 * min(v['rmse_150'] for v in R.values())) / 100:.2f}",
    }
    if "within_var" in R[RULES["C1b"]].get("decomposed", {}):
        for key, (a_, b_) in {
            "NXgcfiveb": ("C5gc5", "C1b"),
            "NXgctwob": ("C5gc2", "C1b"),
            "NXgcfivekm": ("C5gc5", "C1km"),
            "NXhtb": ("C3b", "C1b"),
        }.items():
            mid, lo, hi = step_crossover(R[RULES[a_]]["decomposed"], R[RULES[b_]]["decomposed"])
            out[key], out[key + "lo"], out[key + "hi"] = approx(mid), approx(lo), approx(hi)
    dec = [v["decomposed"] for v in R.values() if "within_var" in v.get("decomposed", {})]
    if dec:  # smallest summed-update error at N = 150 steps, in units of sqrt(N) rms |g_x|
        e150 = [
            math.sqrt(d["within_var"] + d["per_prompt"] ** 2 + 149 * d["common_bias"] ** 2)
            for d in dec
        ]
        out["minerrA"] = f"{math.floor(10 * min(e150)) / 10:.1f}"  # lower bound: round down
    for bk, tag in (("b=0", "zero"), ("b=0.5", "five")):
        dec = s["exact_eq2_shortest_k"][bk].get("decomposed")
        for term, short in (
            ("bias", "bias"),
            ("reward_length_term", "rl"),
            ("baseline_term", "bt"),
            ("eq2_bias", "eqb"),
        ):
            if dec and term in dec:
                out[f"pp{short}{tag}"] = f2(dec[term]["per_prompt"])
                out[f"pp{short}{tag}se"] = f2(dec[term]["per_prompt_jk_se"])
                out[f"sb{short}{tag}"] = f2(dec[term]["common_bias"])
                out[f"sb{short}{tag}se"] = f2(dec[term]["common_bias_jk_se"])
    return out


def update_norm_macros(u: dict) -> dict[str, str]:
    t, p = u["training"], u["panel_rules"]
    d = {}
    for key, run in UN_RUNS.items():
        d[f"{key}t"] = f2(t[run]["rms_ratio_to_full"])
        d[f"{key}tlo"], d[f"{key}thi"] = (f2(x) for x in t[run]["rms_ratio_ci95"])
        d[f"{key}p"] = f2(p[t[run]["rule"]]["rms_ratio_to_full"])
    d["maxgn"] = f"{max(r['max'] for r in t.values()):.2f}"
    d["fullrms"] = f"{t['full_group']['rms']:.3f}"
    km = p["C4 KM (window 20 groups), cap 10, b=0.5"]
    d["kmratio"] = f2(km["rms_ratio_to_full"])
    d["kmclip"] = f"{100 * km['pred_frac_clipped']:.1f}"
    d["htclip"] = f"{100 * p['C3* exact q, b=0.5']['pred_frac_clipped']:.1f}"
    c = u["c4_replay_on_shortest6_run"]
    d["replaymax"] = f2(c["rough_c4_grad_norm_max"])
    d["replaycapped"] = f"{100 * c['frac_capped']:.1f}"
    d["replaymeanw"] = f2(c["mean_weight"])
    return d


def sgn(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def seed_list(seeds: list) -> str:
    seeds = sorted(int(x) for x in seeds)
    if len(seeds) > 2 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}--{seeds[-1]}"
    return ", ".join(map(str, seeds))


def span(xs: list[float], fmt: str = "{:.2f}") -> str:
    lo, hi = fmt.format(min(xs)), fmt.format(max(xs))
    return lo if lo == hi else f"{lo}--{hi}"


def seed_macros(o: dict) -> dict[str, str]:
    d = {}
    c = o["checks"]["calibration"]
    d["calcronus"], d["calrcc"] = str(c["cronus_correct"]), str(c["rcc_correct"])
    d["caldis"] = str(c["questions_disagreeing"])
    sp = o["checks"]["same_prompt_each_step"]
    d["pairok"], d["pairn"] = str(sum(sp.values())), str(len(sp))
    order = o["checks"]["steps_with_seed42_prompt"]
    d["ordermax"] = str(max(order.values()))
    gn = [v for v in o["checks"]["max_pre_clip_grad_norm"].values() if v is not None]
    d["maxgn"] = f2(max(gn))
    d["cfmaxgn"] = f2(
        max(v for k, v in o["checks"]["max_pre_clip_grad_norm"].items() if k.startswith("c4_"))
    )
    for s, per in o["per_seed"].items():
        f = per["full"]
        d[f"fa{s}"] = f"{100 * f['accuracy']:.1f}"
        d[f"fp{s}"] = sgn(f["vs_pretrained_pp"])
        d[f"fp{s}lo"], d[f"fp{s}hi"] = (sgn(x) for x in f["vs_pretrained_ci95_pp"])
        for k, cond in SD_CONDS.items():
            if (r := per.get(cond)) is None:
                continue
            d[f"{k}{s}"] = sgn(r["diff_pp"])
            d[f"{k}{s}lo"], d[f"{k}{s}hi"] = (sgn(x) for x in r["diff_ci95_pp"])
    for k, cond in SD_CONDS.items():
        if (r := o["pooled"].get(cond)) is None:
            continue
        d[f"{k}m"] = sgn(r["mean_diff_pp"])
        d[f"{k}lo"], d[f"{k}hi"] = (sgn(x) for x in r["question_boot_ci95_pp"])
        d[f"{k}sd"] = "--" if r["seed_sd_pp"] is None else f2(r["seed_sd_pp"])
        d[f"{k}seeds"] = seed_list(r["seeds"])
    fp = [o["per_seed"][s]["full"]["vs_pretrained_pp"] for s in o["per_seed"]]
    d["fpspan"] = span(fp, "{:+.1f}")
    w = list(o.get("c4_weights", {}).values())
    if w:
        d["cfmeanw"] = span([x["mean_weight"] for x in w])
        d["cfcapped"] = span([100 * x["capped_fraction"] for x in w], "{:.1f}")
        d["cfess"] = span([x["mean_ess_kept"] for x in w], "{:.1f}")
        d["cfp99"] = span([x["p99_weight"] for x in w], "{:.1f}")
    rep = o.get("replicas_seed42", {})
    d["repn"] = str(len(rep))
    for k, cond in SD_CONDS.items():
        if "rcc_diff_pp" in rep.get(cond, {}):
            r = rep[cond]
            d[f"rep{k}"] = sgn(r["rcc_diff_pp"])
            d[f"rep{k}lo"], d[f"rep{k}hi"] = (sgn(x) for x in r["rcc_diff_ci95_pp"])
    if "full" in rep:
        f = rep["full"]
        d["repfa"] = f"{100 * f['rcc_accuracy']:.1f}"
        d["repfp"] = sgn(f["rcc_vs_pretrained_pp"])
        d["repfplo"], d["repfphi"] = (sgn(x) for x in f["rcc_vs_pretrained_ci95_pp"])
        d["repsame"], d["reptotal"] = (f"{x:,}" for x in f["identical_training_completions"])
        d["repdis"] = span([r["questions_disagreeing"] for r in rep.values()], "{:.0f}")
        shifts = [
            abs(r["rcc_diff_pp"] - r["cronus_diff_pp"]) for r in rep.values() if "rcc_diff_pp" in r
        ]
        d["repshift"] = f"{max(shifts):.1f}"
    for k, cond in SD_CONDS.items():
        if (r := o.get("pooled_all_runs", {}).get(cond)) is None:
            continue
        d[f"{k}am"] = sgn(r["mean_diff_pp"])
        d[f"{k}alo"], d[f"{k}ahi"] = (sgn(x) for x in r["question_boot_ci95_pp"])
        d[f"{k}asd"] = f2(r["run_sd_pp"])
        d[f"{k}an"] = str(len(r["runs"]))
    return d


def seed_t(xs: list[float]) -> tuple[str, str]:
    """Seed-level 95% interval for the mean of xs (t distribution, n - 1 df)."""
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return sgn(m - h), sgn(m + h)


def gsm_seed_t_macros(o: dict) -> dict[str, str]:
    d = {}
    for k, cond in SD_CONDS.items():
        if (r := o["pooled"].get(cond)) is not None and len(r["per_seed_pp"]) > 1:
            d[f"{k}tlo"], d[f"{k}thi"] = seed_t(r["per_seed_pp"])
        if (r := o.get("pooled_all_runs", {}).get(cond)) is not None:
            d[f"{k}atlo"], d[f"{k}athi"] = seed_t(r["per_run_pp"])
    fp = [o["per_seed"][s]["full"]["vs_pretrained_pp"] for s in sorted(o["per_seed"])]
    d["fpm"] = sgn(sum(fp) / len(fp))
    d["fptlo"], d["fpthi"] = seed_t(fp)
    return d


def arc_macros(a: dict) -> dict[str, str]:
    d = {"pre": f"{a['pretrained_accuracy_percent']:.1f}", "nq": f"{a['test_examples']:,}"}
    seeds = [str(s) for s in a["training_seeds"]]
    for c, v in a["accuracy"].items():
        d[f"acc{c}"] = f"{v['mean_percent']:.1f}"
        for s, x in zip(seeds, v["per_seed_percent"], strict=True):
            d[f"acc{c}{s}"] = f"{x:.1f}"
    comps = {f"{k}": f"{c}_vs_C0" for k, c in AR_CONDS.items()}
    comps |= {"fp": "C0_vs_pretrained", "cfsh": "C4_vs_C1", "epsh": "C5_vs_C1"}
    for k, name in comps.items():
        r = a["comparisons"][name]
        d[f"{k}m"] = sgn(r["mean_delta_pp"])
        d[f"{k}lo"], d[f"{k}hi"] = (sgn(x) for x in r["question_ci95_pp"])
        d[f"{k}sd"] = f2(r["seed_sd_pp"])
        d[f"{k}tlo"], d[f"{k}thi"] = seed_t(r["per_seed_pp"])
        d[f"{k}neg"] = str(sum(x < 0 for x in r["per_seed_pp"]))
        for s, x, ci in zip(seeds, r["per_seed_pp"], r["per_seed_ci95_pp"], strict=True):
            d[f"{k}{s}"] = sgn(x)
            d[f"{k}{s}lo"], d[f"{k}{s}hi"] = (sgn(y) for y in ci)
    diag = a["training_diagnostics"]
    w = [v["c4_weights"] for v in diag["C4"].values()]
    d["cfmeanw"] = span([x["mean_weight"] for x in w])
    d["cfcapped"] = span([100 * x["capped_fraction"] for x in w], "{:.1f}")
    d["cfess"] = span([x["mean_ess_kept"] for x in w], "{:.1f}")
    d["maxgn"] = f2(max(v["max_grad_norm"] for c in diag.values() for v in c.values()))
    runs = [v for c in diag.values() for v in c.values()]
    d["reward"] = span([v["reward_rate"] for v in runs])
    d["meanlen"] = f"{sum(v['mean_length'] for v in runs) / len(runs):.0f}"
    d["nruns"] = str(len(runs))
    return d


def norm_macros(o: dict) -> dict[str, str]:
    d = {}
    for ds, tag in (("GSM8K", "gsm"), ("ARC", "arc")):
        for c, r in o["datasets"][ds]["conditions"].items():
            d[f"{tag}{c}t"] = f2(r["training_rms_ratio"])
            d[f"{tag}{c}tlo"], d[f"{tag}{c}thi"] = (f2(x) for x in r["training_ci95"])
            d[f"{tag}{c}p"] = f2(r["panel_predicted_ratio"])
            d[f"{tag}{c}max"] = f2(r["max_grad_norm"])
    return d


def wait_macros(o: dict) -> dict[str, str]:
    d = {}
    for key, tag in (("training_rollouts", "g"), ("pilot", "p"), ("arc_training_rollouts", "a")):
        for B, (v, lo, hi) in o.get(key, {}).items():
            d[f"{tag}{B}"], d[f"{tag}{B}lo"], d[f"{tag}{B}hi"] = (
                f"{100 * x:.0f}" for x in (v, lo, hi)
            )
    for B, v in o["exponential"].items():
        d[f"e{B}"] = f"{100 * v:.0f}"
    for B, caps in o["pilot_capped"].items():
        for cap, v in caps.items():
            d[f"pc{cap}x{B}"] = f"{100 * v:.0f}"
    return d


def macro(name: str, prefix: str) -> str:
    return (
        f"\\newcommand{{\\{name}}}[1]{{\\ifcsname {prefix}@#1\\endcsname\\csname {prefix}@#1"
        f"\\endcsname\\else\\textbf{{??}}\\PackageWarning{{numbers}}{{missing {name} #1}}\\fi}}"
    )


def tex_defs(prefix: str, d: dict[str, str]) -> list[str]:
    return [f"\\expandafter\\def\\csname {prefix}@{k}\\endcsname{{{v}}}" for k, v in d.items()]


def main() -> None:
    loaded = {k: json.loads(p.read_text()) for k, p in PANELS.items() if p.exists()}
    matched = "matched" in loaded
    main_s = loaded["matched"] if matched else loaded["pen"]
    lines = [
        "% Generated by artifacts/scripts/make_numbers.py from results/metrics/*/summary.json. Do not edit.",
        "\\makeatletter",
        "\\newcommand{\\PN}[2]{\\ifcsname pn@#1@#2\\endcsname\\csname pn@#1@#2\\endcsname"
        "\\else\\textbf{??}\\PackageWarning{numbers}{missing #1/#2}\\fi}",
        "\\newcommand{\\SC}[3]{\\ifcsname sc@#1@#2@#3\\endcsname\\csname sc@#1@#2@#3\\endcsname"
        "\\else\\textbf{??}\\PackageWarning{numbers}{missing #1/#2/#3}\\fi}",
        "\\newif\\ifmainmatched",
        f"\\mainmatched{'true' if matched else 'false'}",
        "\\newif\\ifcomparison",
        f"\\comparison{'true' if COMPARISON.exists() else 'false'}",
    ]
    lines += tex_defs("pn@main", panel_macros(main_s))
    for k in ("pen", "small", "arc"):
        if k in loaded:
            lines += tex_defs(f"pn@{k}", panel_macros(loaded[k]))
    if "pen" in loaded and "small" in loaded:  # exact-q HT variance, 32 -> 64 responses/prompt
        ratio = (
            loaded["pen"]["rules"][RULES["C3b"]]["var1"]
            / loaded["small"]["rules"][RULES["C3b"]]["var1"]
        )
        lines.append(f"\\def\\htvargrowth{{{ratio:.1f}}}")
    if COMPARISON.exists():
        c = json.loads(COMPARISON.read_text())
        for stat, v in c["stats"].items():
            key = stat.replace("_", "")
            for side in ("a", "b", "b_minus_a"):
                sk = "d" if side == "b_minus_a" else side
                for name, x in zip(("v", "lo", "hi"), v[side], strict=True):
                    val = (
                        f"{100 * x:.1f}"
                        if stat == "truncated"
                        else (f"{x:.3f}" if stat == "reward" else f"{x:.1f}")
                    )
                    lines.append(
                        f"\\expandafter\\def\\csname sc@{key}@{sk}@{name}\\endcsname"
                        f"{{{val.replace('-', '$-$')}}}"
                    )
        lines.append(f"\\def\\SCprompts{{{c['prompts_in_common']}}}")
    if UPDATE_NORMS.exists():
        lines += tex_defs("un", update_norm_macros(json.loads(UPDATE_NORMS.read_text())))
        lines.append(
            "\\newcommand{\\UN}[1]{\\ifcsname un@#1\\endcsname\\csname un@#1\\endcsname"
            "\\else\\textbf{??}\\PackageWarning{numbers}{missing UN #1}\\fi}"
        )
    if SEEDS.exists():
        o = json.loads(SEEDS.read_text())
        lines += tex_defs("sd", seed_macros(o) | gsm_seed_t_macros(o))
        cross = o["per_seed"].get("42", {}).get("c4", {}).get("cross_cluster", False)
        lines += [
            "\\newcommand{\\SD}[1]{\\ifcsname sd@#1\\endcsname\\csname sd@#1\\endcsname"
            "\\else\\textbf{??}\\PackageWarning{numbers}{missing SD #1}\\fi}",
            "\\newif\\ifcfcross",
            f"\\cfcross{'true' if cross else 'false'}",
        ]
    for name, prefix, path, fn in (
        ("AR", "ar", ARC, arc_macros),
        ("NT", "nt", NORMS, norm_macros),
        ("SW", "sw", WAIT, wait_macros),
    ):
        if path.exists():
            lines += tex_defs(prefix, fn(json.loads(path.read_text())))
            lines.append(macro(name, prefix))
    lines.append("\\makeatother")
    out = ROOT / "artifacts" / "numbers.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out.relative_to(ROOT)} (main = {'matched' if matched else 'pen'})")


if __name__ == "__main__":
    main()

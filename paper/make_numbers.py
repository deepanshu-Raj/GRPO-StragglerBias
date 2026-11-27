"""Write paper/numbers.tex: every gradient-panel number used by the poster and the report, as
LaTeX macros read from the committed summaries. [Aniket]

    .venv/bin/python paper/make_numbers.py

Use in TeX as \\PN{<panel>}{<key>} (missing keys print a bold ?? and a LaTeX warning).
Panels:
  main   training-matched panel (repetition penalty 1.0) if committed, else the 128 x 64 panel
  pen    128 x 64 panel sampled with repetition penalty 1.1 (checkpoint default)
  small  64 x 32 local panel (repetition penalty 1.1, cap 1024)
\\ifmainmatched is true when `main` is the training-matched panel. Sampler-comparison numbers
(analysis/panel/compare_panels.py) are \\SC{<stat>}{a|b|d}{v|lo|hi} when that file exists.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "results" / "metrics"
PANELS = {
    "matched": M / "gradient_panel_qwen1.5b_p128_s64_rp1" / "summary.json",
    "pen": M / "gradient_panel_qwen1.5b_p128_s64" / "summary.json",
    "small": M / "gradient_panel_qwen1.5b_p64_s32" / "summary.json",
}
COMPARISON = M / "panel_sampler_comparison_p128.json"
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
        "quartergap": f"{s['reward_longest_quarter_minus_rest_pp']:.1f}".replace("-", "$-$"),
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


def tex_defs(prefix: str, d: dict[str, str]) -> list[str]:
    return [f"\\expandafter\\def\\csname {prefix}@{k}\\endcsname{{{v}}}" for k, v in d.items()]


def main() -> None:
    loaded = {k: json.loads(p.read_text()) for k, p in PANELS.items() if p.exists()}
    matched = "matched" in loaded
    main_s = loaded["matched"] if matched else loaded["pen"]
    lines = [
        "% Generated by paper/make_numbers.py from results/metrics/*/summary.json. Do not edit.",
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
    for k in ("pen", "small"):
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
    lines.append("\\makeatother")
    out = ROOT / "paper" / "numbers.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out.relative_to(ROOT)} (main = {'matched' if matched else 'pen'})")


if __name__ == "__main__":
    main()

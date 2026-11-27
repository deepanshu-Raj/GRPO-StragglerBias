"""Poster / report figures from committed results.  [Aniket; plots delegated by Deepanshu]

Reads only committed files (no GPU, no model):
  results/metrics/*                         (Deepanshu's experiments)
  analysis/real/ROLLOUT_DIAGNOSTICS.json    (python analysis/real/rollout_diagnostics.py)
  analysis/toy/FINDINGS_SYNTHETIC.json      (python analysis/toy/run_findings.py)
Writes results/figures/fig*.png and results/figures/FIGURES.md (captions, sources, caveats).

    .venv/bin/python analysis/poster/make_figures.py

Style: reference data-viz palette (validated: categorical slots 1-4 pass CVD/normal-vision
gates on light surface; aqua/yellow are < 3:1 contrast, so every figure is direct-labelled and
its numbers are tabulated in the source markdown files).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # font fallback chatter

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
OUT = ROOT / "results" / "figures"

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
BAND = "#f0efec"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": ["system-ui", "-apple-system", "Helvetica Neue", "Arial", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titlepad": 22,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    }
)
DOT = {"markersize": 8, "markeredgecolor": SURFACE, "markeredgewidth": 2}


def _load(p: Path):
    return json.loads(p.read_text())


def _save(fig, name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    (OUT / "pdf").mkdir(exist_ok=True)  # vector copy for the LaTeX poster and report
    fig.savefig(
        OUT / "pdf" / name.replace(".png", ".pdf"),
        bbox_inches="tight",
        metadata={"CreationDate": None},
    )
    plt.close(fig)
    return name


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.025, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


# ------------------------------------------------------------------------------------------
def fig_reward_by_rank(diag: dict) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axvspan(6.5, 8.5, color=BAND, zorder=0, lw=0)
    ax.text(
        7.5,
        0.98,
        "dropped by\nshortest-6",
        ha="center",
        va="top",
        color=INK2,
        fontsize=8,
        transform=ax.get_xaxis_transform(),
    )
    x = range(1, 9)
    series = [
        ("C0 training rollouts (300 groups)", "C0 runs pooled (300 groups)", BLUE),
        ("Pilot (40 prompts)", "pilot 1.5B T=1.0 (40 prompts)", ORANGE),
    ]
    for label, key, color in series:
        br = diag["reward_by_rank"][key]["by_rank"]
        m = [b[0] for b in br]
        lo = [b[0] - b[1] for b in br]
        hi = [b[2] - b[0] for b in br]
        off = -0.08 if color == BLUE else 0.08
        xs = [v + off for v in x]
        ax.errorbar(
            xs,
            m,
            yerr=[lo, hi],
            color=color,
            lw=2,
            elinewidth=1,
            capsize=0,
            marker="o",
            label=label,
            **DOT,
        )
        d = diag["reward_by_rank"][key]["long2_minus_short6"]
        ax.text(
            8.62,
            m[-1],
            f"{label.split(' (')[0]}\nLong2−Short6 {100 * d[0]:+.1f} pp\n"
            f"[{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]",
            color=INK2,
            fontsize=7.5,
            va="center",
        )
    ax.set_xticks(list(x))
    ax.set_xlabel("within-group length rank (1 = shortest of 8)")
    ax.set_ylabel("reward rate (fraction correct)")
    ax.set_ylim(0, 1)
    ax.set_xlim(0.6, 8.5)
    ax.set_title("Which responses does shortest-6 drop?")
    _subtitle(ax, "GSM8K, Qwen2.5-1.5B-Instruct, T=1.0; 95% bootstrap CI over groups")
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, "fig1_reward_by_length_rank.png")


def fig_matched_cosine() -> str:
    rnd, short = [], None
    for d in sorted(METRICS.glob("matched_grpo_gradients_*_lm_head")):
        s = _load(d / "summary.json")
        rnd.append(s["random_vs_full"]["cosine"])
        short = s["shortest_vs_full"]["cosine"]
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.plot(rnd, [1] * len(rnd), "o", color=BLUE, alpha=0.9, **DOT)
    ax.plot([short], [0], "o", color=ORANGE, **DOT)
    ax.text(short + 0.01, 0, f"shortest-6  {short:.2f}", va="center", color=INK, fontsize=9)
    ax.text(
        min(rnd) - 0.01,
        1,
        f"random-6, {len(rnd)} mask seeds  {min(rnd):.2f}–{max(rnd):.2f}",
        va="center",
        ha="right",
        color=INK,
        fontsize=9,
    )
    ax.set_yticks([])
    ax.set_ylim(-0.8, 1.8)
    ax.set_xlim(0.3, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cosine with full-group gradient (lm_head subspace)")
    ax.set_title("Same rollouts, different selection rule")
    _subtitle(ax, "40 pilot groups, frozen model, kept-mean baseline; finite-sample discrepancy")
    return _save(fig, "fig2_matched_gradient_cosine.png")


def fig_offline_correction() -> str:
    s = _load(METRICS / "censored_length_km_qwen2.5-1.5b_t1.0_seed42_lm_head" / "summary.json")
    c = s["comparisons_vs_full_constant"]
    qd = s["q_diagnostics"]
    rows = [
        ("Shortest-6, unweighted", c["shortest_constant"], ""),
        ("Random-6, unweighted", c["random_constant"], ""),
        (
            "Shortest-6 + pooled HT",
            c["pooled_uncensored_ht"],
            f"max w {qd['pooled_uncensored']['max_uncapped_weight']:.1f}",
        ),
        (
            "Shortest-6 + censored KM HT",
            c["censored_km_ht"],
            f"max w {qd['censored_km']['max_uncapped_weight']:.1f}",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, key, xlabel in [
        (axes[0], "cosine", "cosine with full-group gradient ↑"),
        (axes[1], "scale_matched_error", "scale-matched relative error ↓"),
    ]:
        vals = [r[1][key] for r in rows]
        y = list(range(len(rows)))[::-1]
        ax.barh(y, vals, height=0.42, color=BLUE)
        for yy, v in zip(y, vals, strict=True):
            ax.text(v + 0.01, yy, f"{v:.2f}", va="center", color=INK, fontsize=8.5)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(range(len(rows)))[::-1])
    axes[0].set_yticklabels([r[0] + (f"\n({r[2]})" if r[2] else "") for r in rows], color=INK2)
    axes[0].set_title("Estimated-q reweighting barely moves the estimate")
    _subtitle(axes[0], "20 evaluation groups, constant baseline 0.5, lm_head subspace")
    return _save(fig, "fig3_offline_correction.png")


def fig_eps_tradeoff() -> str:
    short = _load(METRICS / "censored_length_km_qwen2.5-1.5b_t1.0_seed42_lm_head" / "summary.json")[
        "comparisons_vs_full_constant"
    ]["shortest_constant"]
    eps, rms = [], []
    for e in ("0.2", "0.5", "0.8"):
        s = _load(
            METRICS
            / f"occasional_full_group_eps{e}_qwen2.5-1.5b_t1.0_seed42_lm_head"
            / "summary.json"
        )
        eps.append(float(e))
        rms.append(s["exact_conditional_rms_relative_error"])
    kept = [(6 + 2 * e) / 8 for e in eps]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(kept + [1.0], rms + [0.0], "-o", color=BLUE, label="ε-wait (zero-mean error)", **DOT)
    for k, r, e in zip(kept, rms, eps, strict=True):
        ax.text(k + 0.006, r + 0.03, f"ε={e:g}", color=INK2, fontsize=8.5)
    ax.text(0.965, 0.0, "wait for all (ε=1)", color=INK2, fontsize=8.5, ha="right", va="bottom")
    ax.plot(
        [0.75],
        [short["relative_error"]],
        "o",
        color=ORANGE,
        label="shortest-6 (systematic error)",
        **DOT,
    )
    ax.text(
        0.756,
        short["relative_error"] - 0.07,
        f"{short['relative_error']:.2f}",
        color=INK2,
        fontsize=8.5,
    )
    ax.set_xlabel("expected fraction of responses waited for (cost proxy)")
    ax.set_ylabel("relative error vs full-group gradient")
    ax.set_ylim(0, 1.1)
    ax.set_xlim(0.72, 1.02)
    ax.set_title("Occasional full-group waiting: unbiased, but noisy at small ε")
    _subtitle(ax, "20 groups; ε-wait: exact RMS over wait decisions (independent per-group coins)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "fig4_eps_wait_tradeoff.png")


def fig_confirmatory() -> str:
    comps = _load(METRICS / "gsm8k_confirmatory_paired_comparison_qwen2.5-1.5b_seed42.json")
    names = {
        "pretrained": "Pretrained",
        "shortest6": "Shortest-6",
        "random6": "Random-6",
        "occasional_full_group_eps0.5": "ε-wait (ε=0.5)",
        "full_group": "Full-group",
    }
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    y = list(range(len(comps)))[::-1]
    for yy, c in zip(y, comps, strict=True):
        lo, hi = c["bootstrap_95ci_pp"]
        ax.plot([lo, hi], [yy, yy], color=BLUE, lw=2, zorder=2)
        ax.plot([c["delta_pp"]], [yy], "o", color=BLUE, zorder=3, **DOT)
        ax.text(
            hi + 0.15,
            yy,
            f"{c['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]",
            va="center",
            color=INK2,
            fontsize=8,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{names[c['candidate']]} − {names[c['reference']]}" for c in comps], color=INK2
    )
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-4, 4.5)
    ax.set_xlabel("accuracy difference (percentage points), paired bootstrap 95% CI")
    ax.set_title("Downstream accuracy: no detectable difference between rules")
    _subtitle(ax, "1,191 held-out GSM8K questions; 150 training groups per run; one training seed")
    return _save(fig, "fig5_confirmatory_accuracy.png")


def fig_synthetic_bias(syn: dict) -> str:
    ex = syn["exact_enumeration"]
    rows = [
        ("Shortest-6, kept-mean (C1)", "C1 shortest-6, kept-mean /K"),
        ("Exact-q HT, constant b (C3*)", "C3* exact-q HT, b=0.5 /G"),
        ("Exact-q HT, weighted LOO", "C3* exact-q, weighted LOO /G"),
        ("Exact-q HT, HT-LOO", "C3* exact-q, HT-LOO /G"),
        ("Group-ECDF q, weighted LOO (C3)", "C3 group-ECDF, weighted LOO /G"),
        ("Exact q capped at 10, b=0 (C4*)", "C4-exact-q cap 10, b=0 /G"),
        ("ε-wait, marginal π, b=0.5 (C5)", "C5 exact-pi, b=0.5 /G"),
        ("ε-wait, group-conditional, b=0.5", "C5 group-conditional (online_wait), b=0.5 /G"),
    ]
    vals = [ex[k]["rel_bias"] for _, k in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = list(range(len(rows)))[::-1]
    ax.barh(y, vals, height=0.42, color=BLUE)
    for yy, v in zip(y, vals, strict=True):
        ax.text(
            v + 0.008,
            yy,
            "0 (exact)" if v < 1e-9 else f"{100 * v:.1f}%",
            va="center",
            color=INK,
            fontsize=8.5,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], color=INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("relative bias ‖E[estimate] − ∇J‖ / ‖∇J‖ (exact)")
    ax.set_title("SYNTHETIC: which corrections are unbiased?")
    _subtitle(ax, "exact enumeration, 5-type toy policy, G=8, K=6, ε=0.2; no Monte Carlo noise")
    return _save(fig, "fig6_synthetic_exact_bias.png")


def fig_q_reliability(diag: dict) -> str:
    cal = diag["calibration"]["C0 full, b=0.5"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, zorder=1)
    ax.text(0.03, 0.075, "calibrated", rotation=38, color=MUTED, fontsize=8)
    for name, label, color in [
        ("C4 KM (censored)", "C4 censored KM", BLUE),
        ("pooled uncensored", "pooled uncensored ECDF", ORANGE),
        ("group ECDF (C3 candidate)", "group ECDF", AQUA),
    ]:
        rel = cal[name]["reliability"]
        xs = [b["mean_q"] for b in rel]
        ys = [b["kept_rate"] for b in rel]
        ax.plot(
            xs,
            ys,
            "-o",
            color=color,
            label=f"{label}  (E[kept·w]={cal[name]['E_kept_w']:.2f})",
            **DOT,
        )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("estimated keep probability q̂ (bin mean)")
    ax.set_ylabel("observed keep rate under shortest-6")
    ax.set_title("Estimated keep probabilities on real lengths")
    _subtitle(ax, "C0 rollouts, 130 groups after a 20-group warm-up")
    ax.legend(loc="lower right", fontsize=7.5)
    return _save(fig, "fig7_q_reliability_real.png")


def _rep_pen_note(s: dict) -> str:
    rp = s.get("repetition_penalty", 1.1)  # not recorded = checkpoint default 1.1
    return "" if rp == 1.0 else f", rep. penalty {rp:g} (training 1.0)"


def fig_panel_steps(panel_dir: Path) -> str | None:
    """Error of the update summed over N steps, one fresh prompt per step (stable scale)."""
    import numpy as np

    s = _load(panel_dir / "summary.json")
    R = s["rules"]
    series = [
        ("Shortest-6, b = 0.5 (C1)", "C1 shortest-6, b=0.5", ORANGE),
        ("Exact-q HT (C3*)", "C3* exact q, b=0.5", BLUE),
        ("Censored-KM HT, cap 10 (C4)", "C4 KM (window 20 groups), cap 10, b=0.5", AQUA),
        ("ε-wait 0.5, group-conditional (C5)", "C5 ε=0.5, group-conditional, b=0.5", YELLOW),
    ]
    N = np.logspace(0, 4, 200)

    def err(d):
        return np.sqrt(d["within_var"] + d["per_prompt"] ** 2 + (N - 1) * d["common_bias"] ** 2)

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ends = []
    ref = R["C0 full, b=0.5"]["decomposed"]
    ax.plot(N, err(ref), color=AXIS, lw=2, zorder=1)
    ends.append((err(ref)[-1], "full group", MUTED, 8))
    for label, key, color in series:
        d = R[key]["decomposed"]
        y = err(d)
        ax.plot(N, y, color=color, label=label)
        tag = f"{label.split(' (')[0].split(',')[0]}  shared bias {d['common_bias']:.2f}"
        ends.append((y[-1], tag, INK2, 7.5))
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(1.1, 1.08, "error = size of the true summed gradient", color=MUTED, fontsize=7.5)
    ends.sort(key=lambda e: e[0])
    ly = list(np.log10([e[0] for e in ends]))
    for i in range(1, len(ly)):
        ly[i] = max(ly[i], ly[i - 1] + 0.07)
    for (_, tag, c, fs), yl in zip(ends, ly, strict=True):
        ax.text(N[-1] * 1.05, 10**yl, tag, color=c, fontsize=fs, va="center")
    for n, lab in ((150, "one run here"), (4800, "proposal scale")):
        ax.axvline(n, color=GRID, lw=1, zorder=0)
        ax.text(
            n * 1.08,
            0.02,
            lab,
            transform=ax.get_xaxis_transform(),
            color=MUTED,
            fontsize=7.5,
            ha="left",
            va="bottom",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.5, None)  # room below the error = signal line for the reference labels
    ax.set_xlabel("training steps N (one fresh prompt each)")
    ax.set_ylabel("error of summed update / (√N · rms ‖g_x‖)")
    ax.set_title("Unbiased rules are noisier per step; shared bias grows with N")
    _subtitle(
        ax,
        f"{s['prompts']} prompts × {s['samples_per_prompt'][0]} responses, frozen "
        f"Qwen2.5-1.5B{_rep_pen_note(s)}; √(noise + per-prompt bias² + (N−1)·shared bias²)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)
    return _save(fig, "fig8_panel_rmse_vs_groups.png")


def fig_panel_rmse(panel_dir: Path) -> str | None:
    f = panel_dir / "summary.json"
    if not f.exists():
        return None
    import numpy as np

    s = _load(f)
    R = s["rules"]
    if "within_var" in R["C1 shortest-6, b=0.5"].get("decomposed", {}):
        return fig_panel_steps(panel_dir)
    series = [
        ("Shortest-6 (C1)", "C1 shortest-6, b=0.5", ORANGE),
        ("Exact-q HT (C3*)", "C3* exact q, b=0.5", BLUE),
        ("Censored-KM HT, cap 10 (C4)", "C4 KM (window 20 groups), cap 10, b=0.5", AQUA),
        ("ε-wait 0.2, group-conditional (C5)", "C5 ε=0.2, group-conditional, b=0.5", YELLOW),
    ]
    N = np.logspace(0, 4, 200)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ref = R["C0 full, b=0.5"]
    ax.plot(N, np.sqrt(ref["rel_bias"] ** 2 + ref["var1"] / N), color=AXIS, lw=2, zorder=1)
    ends = [(np.sqrt(ref["rel_bias"] ** 2 + ref["var1"] / N[-1]), "full group", MUTED, 8)]
    floor = R["C3* exact q, b=0.5"]["rel_bias"]  # exact-q HT: bias 0 by construction
    ax.axhline(floor, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(
        1.1, floor * 1.1, f"Monte Carlo floor ({floor:.2f})", color=MUTED, fontsize=7.5, va="bottom"
    )
    for label, key, color in series:
        v = R[key]
        b = 0.0 if key == "C3* exact q, b=0.5" else v["rel_bias"]
        y = np.sqrt(b**2 + v["var1"] / N)
        ax.plot(N, y, color=color, label=label)
        tag = f"{label.split(' (')[0]}  bias {'0 (exact)' if b == 0 else f'{b:.2f}'}"
        ends.append((y[-1], tag, INK2, 7.5))
    # End labels, spread to at least 0.12 decades apart so close curves stay readable.
    ends.sort(key=lambda e: e[0])
    ly = list(np.log10([e[0] for e in ends]))
    for i in range(1, len(ly)):
        ly[i] = max(ly[i], ly[i - 1] + 0.12)
    for (_, tag, c, fs), yl in zip(ends, ly, strict=True):
        ax.text(N[-1] * 1.05, 10**yl, tag, color=c, fontsize=fs, va="center")
    for n, lab in ((150, "one run here"), (4800, "proposal scale")):
        ax.axvline(n, color=GRID, lw=1, zorder=0)
        ax.text(
            n,
            0.98,
            lab,
            transform=ax.get_xaxis_transform(),
            color=MUTED,
            fontsize=7.5,
            ha="center",
            va="top",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of independent groups averaged (N)")
    ax.set_ylabel("relative RMSE vs panel gradient")
    ax.set_title("Bias does not average out; noise does")
    _subtitle(
        ax,
        f"{s['prompts']} prompts × {s['samples_per_prompt'][0]} responses, frozen "
        f"Qwen2.5-1.5B{_rep_pen_note(s)}, LM-head score; RMSE = sqrt(bias² + var/N)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)
    return _save(fig, "fig8_panel_rmse_vs_groups.png")


def fig_panel_eq2_scaled(s: dict) -> str:
    """Eq. 2 terms for shortest-6 relative to a typical prompt's own gradient norm."""
    e0 = s["exact_eq2_shortest_k"]["b=0"]["decomposed"]
    e5 = s["exact_eq2_shortest_k"]["b=0.5"]["decomposed"]
    rows = [
        ("reward–length term Cov(q, r·s)/E[q]", e5["reward_length_term"], BLUE),
        ("baseline term −b·E[q·s]/E[q], b = 0.5", e5["baseline_term"], BLUE),
        ("kept-set bias, b = 0", e0["bias"], ORANGE),
        ("kept-set bias, b = 0.5", e5["bias"], ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    for i, (_lab, d, color) in enumerate(rows):
        y = len(rows) - 1 - i
        v, se = d["per_prompt"], d["per_prompt_jk_se"]
        ax.barh(y, v, height=0.5, color=color, zorder=2)
        ax.plot([v - 1.96 * se, v + 1.96 * se], [y, y], color=INK, lw=1.2, zorder=3)
        ax.plot([d["common_bias"]], [y], marker="|", markersize=16, mew=2.5, color=INK, zorder=4)
        ax.text(
            v + 1.96 * se + 0.03,
            y,
            f"{v:.2f}  (shared {d['common_bias']:.2f})",
            va="center",
            fontsize=8,
            color=INK2,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(r[1]["per_prompt"] for r in rows) * 1.45)
    ax.set_xlabel(
        "norm relative to a typical prompt's own gradient (bar: per prompt; tick: shared)"
    )
    ax.set_title("Shortest-6 in closed form: where the bias comes from")
    _subtitle(
        ax,
        f"exact q, no resampling; {s['prompts']} prompts × {s['samples_per_prompt'][0]} "
        f"responses{_rep_pen_note(s)}; whiskers: 95% jackknife CI over prompts",
    )
    return _save(fig, "fig10_panel_eq2_terms.png")


def fig_panel_eq2(panel_dir: Path) -> str | None:
    f = panel_dir / "summary.json"
    if not f.exists() or "exact_eq2_shortest_k" not in _load(f):
        return None
    s = _load(f)
    if "decomposed" in s["exact_eq2_shortest_k"]["b=0.5"]:
        return fig_panel_eq2_scaled(s)
    e5 = s["exact_eq2_shortest_k"]["b=0.5"]  # with b = 0 the bias is the first bar alone
    rows = [
        ("reward–length term", e5, "reward_length_term_rel"),
        ("baseline term (b = 0.5)", e5, "baseline_term_rel"),
        ("Eq. 2 bias, b = 0.5", e5, "eq2_bias_rel"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    for i, (_lab, d, k) in enumerate(rows):
        v, (lo, hi) = d[k], d[k + "_ci95"]
        y = len(rows) - 1 - i
        ax.barh(y, v, height=0.5, color=BLUE if i < 2 else ORANGE, zorder=2)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=3)
        ax.text(hi + 0.04, y, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("norm relative to the true gradient ‖g‖ (95% CI over prompts)")
    ax.set_title("Shortest-6: the baseline term dominates Eq. 2")
    _subtitle(
        ax,
        f"closed form, exact q; {s['prompts']} prompts × {s['samples_per_prompt'][0]} "
        f"responses{_rep_pen_note(s)}; cos(baseline term, g) = "
        f"{e5['cos_baseline_term_g']:.2f}",
    )
    return _save(fig, "fig10_panel_eq2_terms.png")


def fig_simulated_wait() -> str | None:
    f = ROOT / "analysis" / "real" / "SIMULATED_WAIT.json"
    if not f.exists():
        return None
    d = _load(f)
    Bs = sorted(int(b) for b in d["training_rollouts"])
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.plot(Bs, [100 * d["exponential"][str(b)] for b in Bs], color=AXIS, lw=2)
    ax.text(
        Bs[-1] * 1.08,
        100 * d["exponential"][str(Bs[-1])],
        "i.i.d. exponential model",
        color=MUTED,
        fontsize=8,
        va="center",
    )
    tr = [d["training_rollouts"][str(b)] for b in Bs]
    ax.fill_between(
        Bs, [100 * t[1] for t in tr], [100 * t[2] for t in tr], color=BLUE, alpha=0.1, lw=0
    )
    series = [
        ("training lengths", [100 * t[0] for t in tr], BLUE),
        ("pilot lengths, cap 2048", [100 * d["pilot_capped"][str(b)]["2048"] for b in Bs], AQUA),
        ("pilot lengths, cap 512", [100 * d["pilot_capped"][str(b)]["512"] for b in Bs], ORANGE),
    ]
    for label, ys, color in series:
        ax.plot(Bs, ys, "-o", color=color, label=label, **DOT)
        ax.text(Bs[-1] * 1.08, ys[-1], label, color=INK2, fontsize=8, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Bs)
    ax.set_xticklabels([str(b) for b in Bs])
    ax.set_xlim(Bs[0] * 0.8, Bs[-1] * 1.25)
    ax.set_ylim(0, 100)
    ax.set_xlabel("prompts per step (B)")
    ax.set_ylabel("simulated saving (%)")
    ax.set_title("SIMULATED: decode iterations saved by keeping 6 of 8")
    _subtitle(ax, "proxy = max over prompts of the 6th vs 8th shortest length; not a measurement")
    ax.legend(loc="upper left", fontsize=7.5)
    return _save(fig, "fig9_simulated_wait_savings.png")


CAPTIONS = {
    "fig1_reward_by_length_rank.png": (
        "Reward rate by within-group length rank. In the training rollouts the two responses "
        "shortest-6 drops (ranks 7–8) are about as often correct as the kept six; in the "
        "40-prompt pilot they were much less often correct. Source: "
        "`analysis/real/ROLLOUT_DIAGNOSTICS.md` §1."
    ),
    "fig2_matched_gradient_cosine.png": (
        "Cosine between each rule's gradient and the full-group gradient on the same 40 pilot "
        "groups (lm_head subspace, frozen model). Finite-sample discrepancy, not population "
        "bias. Source: `results/metrics/matched_grpo_gradients_*`."
    ),
    "fig3_offline_correction.png": (
        "Offline correction on 20 evaluation groups, constant baseline 0.5. Estimated "
        "inclusion probabilities give near-uniform weights (max 2.4–3.8), so HT barely changes "
        "shortest-6. Source: `results/metrics/censored_length_km_*`."
    ),
    "fig4_eps_wait_tradeoff.png": (
        "Occasional full-group waiting (group-conditional weights). Its error is zero-mean and "
        "scales as √((1−ε)/ε); shortest-6's error is systematic. On 20 groups ε=0.2 is noisier "
        "than shortest-6 is biased; systematic error adds up across groups and steps, noise "
        "averages out. Source: `results/metrics/occasional_full_group_eps*`."
    ),
    "fig5_confirmatory_accuracy.png": (
        "Paired bootstrap accuracy differences on 1,191 held-out GSM8K questions. Only "
        "full-group vs pretrained is distinguishable. One training seed; CIs cover question "
        "sampling only. Source: `results/metrics/gsm8k_confirmatory_paired_comparison_*`."
    ),
    "fig6_synthetic_exact_bias.png": (
        "SYNTHETIC. Exact relative bias of each estimator in a 5-type toy policy (exact "
        "enumeration). HT with exact π and a constant baseline is exactly unbiased, as are both "
        "ε-wait variants; group baselines, plug-in q and caps are not. Source: "
        "`analysis/toy/FINDINGS_SYNTHETIC.md` §1."
    ),
    "fig8_panel_rmse_vs_groups.png": (
        "Gradient panel (frozen model, many samples per prompt). Error of the update summed over "
        "N training steps with one fresh prompt per step, from each rule's within-prompt noise, "
        "per-prompt bias and shared (prompt-common) bias, all relative to a typical prompt's own "
        "gradient norm. It is in units of √N times that norm, which is the size of the true "
        "summed gradient when prompts share no gradient direction (as in the training-matched "
        "panel); the dashed line marks error equal to signal. Noise and per-prompt bias grow "
        "like √N; the shared bias grows like N. Uses the training-matched panel when committed. "
        "Source: `analysis/panel/PANEL_RESULTS_*.md`."
    ),
    "fig10_panel_eq2_terms.png": (
        "Gradient panel, closed form (no resampling). Eq. 2 for shortest-6 with exact keep "
        "probabilities: the reward–length term Cov(q, r·s)/E[q] and the baseline term "
        "−b·E[q·s]/E[q], and the resulting kept-set bias at b = 0 and b = 0.5 (G-normalised, as "
        "in training). Bars: per-prompt norm relative to a typical prompt's own gradient; ticks: "
        "the part shared across prompts. The two terms partly cancel, so the bias is not their "
        "sum. Frozen model, LM-head score only. Source: `analysis/panel/PANEL_RESULTS_*.md`."
    ),
    "fig9_simulated_wait_savings.png": (
        "SIMULATED, not measured. Decode iterations saved per step by keeping the 6 shortest of "
        "8, from real logged lengths. Without a binding cap the saving grows with prompts per "
        "step; a binding cap removes it. Band: 95% bootstrap CI (training lengths). Source: "
        "`analysis/real/SIMULATED_WAIT.md`."
    ),
    "fig7_q_reliability_real.png": (
        "Reliability of estimated keep probabilities on real training lengths. Censored KM "
        "(C4) is close to calibrated in aggregate; uncensored pooled ECDF produces q̂≈0 for new "
        "extremes (weights hit the floor); group ECDF is a conditional 0/1 quantity. Source: "
        "`analysis/real/ROLLOUT_DIAGNOSTICS.md` §3."
    ),
}


def main() -> None:
    diag = _load(ROOT / "analysis" / "real" / "ROLLOUT_DIAGNOSTICS.json")
    syn = _load(ROOT / "analysis" / "toy" / "FINDINGS_SYNTHETIC.json")
    made = [
        fig_reward_by_rank(diag),
        fig_matched_cosine(),
        fig_offline_correction(),
        fig_eps_tradeoff(),
        fig_confirmatory(),
        fig_synthetic_bias(syn),
        fig_q_reliability(diag),
    ]
    for extra in (fig_simulated_wait(),):
        if extra:
            made.append(extra)
    # Largest panel (prompts x responses); name order is not size order (p128 < p64).
    panels = [
        p
        for p in (ROOT / "results" / "metrics").glob("gradient_panel_*")
        if (p / "summary.json").exists()
    ]

    def panel_size(p: Path) -> tuple[bool, int]:
        # Training-matched sampler first (repetition penalty 1.0, as TRL), then size.
        s = _load(p / "summary.json")
        return s.get("repetition_penalty", 1.1) == 1.0, s["prompts"] * s["samples_per_prompt"][0]

    if panels:
        for fn in (fig_panel_rmse, fig_panel_eq2):
            out = fn(max(panels, key=panel_size))
            if out:
                made.append(out)
    md = [
        "# Figures",
        "",
        "Generated by `analysis/poster/make_figures.py` from committed results. "
        "Every number shown is tabulated in the cited source file.",
        "",
    ]
    for name in made:
        md += [f"## {name}", "", f"![{name}]({name})", "", CAPTIONS[name], ""]
    (OUT / "FIGURES.md").write_text("\n".join(md))
    print("wrote", ", ".join(made))


if __name__ == "__main__":
    main()

"""Publication-quality empirical figures for GRPO-StragglerBias."""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plot_style import (
    METHOD_COLORS as M,
)
from plot_style import (
    SURFACES as S,
)
from plot_style import (
    apply_style,
)

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
REAL = ROOT / "analysis" / "real"

OUT = ROOT / "artifacts" / "figures"

OUT.mkdir(parents=True, exist_ok=True)

apply_style()

INK = S["ink"]
MUTED = S["muted"]

DATASET_COLORS = {
    "GSM8K": "#467B9D",
    "ARC-Challenge": "#B36A39",
}

DATASET_MARKERS = {
    "GSM8K": "o",
    "ARC-Challenge": "s",
}

SEEDS = (42, 43, 44)

# 97.5th percentile of Student's t with 2 df.
T95 = 4.3026527297


# ============================================================
# Shared utilities
# ============================================================


def load(path):
    return json.loads(Path(path).read_text())


def compact_legends(fig):
    """Align figure legends with the combined plotting area."""

    if not fig.legends:
        return

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()

    left = min(ax.get_position().x0 for ax in fig.axes)
    right = max(ax.get_position().x1 for ax in fig.axes)

    center = (left + right) / 2

    label_bottom = min(
        ax.xaxis.label.get_window_extent(renderer).transformed(inverse).y0
        for ax in fig.axes
        if ax.get_xlabel()
    )

    gap = 0.07 / fig.get_figheight()

    for legend in fig.legends:
        legend.set_loc("upper center")

        legend.set_bbox_to_anchor(
            (center, label_bottom - gap),
            transform=fig.transFigure,
        )


def save(fig, stem):
    compact_legends(fig)
    for ext in ("pdf", "svg", "png"):
        kwargs = {"metadata": {"CreationDate": None}} if ext == "pdf" else {}

        fig.savefig(
            OUT / f"{stem}.{ext}",
            bbox_inches="tight",
            pad_inches=0.05,
            dpi=300,
            **kwargs,
        )

    plt.close(fig)

    print(f"Generated: {stem}")


def finish(fig, stem):
    fig.tight_layout()
    save(fig, stem)


def panel_data():
    return {
        "GSM8K": load(METRICS / "gradient_panel_qwen1.5b_p128_s64_rp1" / "summary.json"),
        "ARC-Challenge": load(
            METRICS / "gradient_panel_arc_qwen1.5b_p128_s64_rp1" / "summary.json"
        ),
    }


RULES = [
    (
        r"$C_0$",
        "C0 full, b=0.5",
        "C0",
    ),
    (
        r"$C_1$",
        "C1 shortest-6, b=0.5",
        "C1",
    ),
    (
        r"$C_2$",
        "C2 random-6, b=0.5",
        "C2",
    ),
    (
        r"$C_3^*$",
        "C3* exact q, b=0.5",
        "C3",
    ),
    (
        r"$C_3$ (ECDF)",
        "C3 group ECDF, b=0.5",
        "C3",
    ),
    (
        r"$C_4^*$",
        "C4* exact q, cap 10, b=0.5",
        "C4",
    ),
    (
        r"$C_4$ (KM)",
        "C4 KM (window 20 groups), cap 10, b=0.5",
        "C4",
    ),
    (
        r"$C_5$ ($\varepsilon=0.5$)",
        "C5 ε=0.5, group-conditional, b=0.5",
        "C5",
    ),
    (
        r"$C_5$ ($\varepsilon=0.2$)",
        "C5 ε=0.2, group-conditional, b=0.5",
        "C5",
    ),
]


def decomp(panel, key):
    return panel["rules"][key]["decomposed"]


def t_interval(values):
    values = np.asarray(values, dtype=float)

    assert len(values) == 3

    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values))

    return mean - T95 * se, mean + T95 * se


# ============================================================
# Figure 1: Reward versus response-length rank
# ============================================================


def reward_length_rank():

    data = load(REAL / "ROLLOUT_DIAGNOSTICS.json")["reward_by_rank"]

    series = [
        (
            "Pilot (RP = 1.1)",
            "pilot 1.5B T=1.0 (40 prompts)",
            "#B36A39",
        ),
        (
            "Training (RP = 1.0)",
            "C0 runs pooled (300 groups)",
            "#467B9D",
        ),
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.1))

    x = np.arange(1, 9)

    ax.axvspan(
        6.5,
        8.5,
        color="#D9D9D9",
        alpha=0.7,
        lw=0,
    )

    for j, (label, key, color) in enumerate(series):
        stats = np.asarray(data[key]["by_rank"])

        mean = stats[:, 0]
        lo = stats[:, 1]
        hi = stats[:, 2]

        ax.errorbar(
            x + (j - 0.5) * 0.13,
            mean,
            yerr=[mean - lo, hi - mean],
            color=color,
            marker="o",
            label=label,
            elinewidth=1,
            capsize=2,
        )

    ax.set(
        xticks=x,
        xlim=(0.65, 8.35),
        ylim=(0, 1.02),
        xlabel=r"Within-group length rank, $k$",
        ylabel=r"Reward rate, $\mathbb{E}[r]$",
        title="Reward by response-length rank",
    )

    ax.legend(loc="lower left")

    finish(fig, "reward_length_rank")


# ============================================================
# Figure 2: Matched gradient similarity
# ============================================================


def matched_gradient_similarity_pilot():

    paths = sorted(METRICS.glob("matched_grpo_gradients_*_lm_head/summary.json"))

    if not paths:
        raise FileNotFoundError("Matched gradient summaries not found")

    shortest = []
    random = []

    for path in paths:
        d = load(path)

        shortest.append(d["shortest_vs_full"]["cosine"])

        random.append(d["random_vs_full"]["cosine"])

    shortest = np.asarray(shortest)
    random = np.asarray(random)

    # Deduplicate the shared shortest-K estimate.
    shortest = np.unique(np.round(shortest, decimals=10))

    fig, ax = plt.subplots(figsize=(4.8, 2.15))

    ax.scatter(
        shortest,
        np.zeros(len(shortest)),
        color=M["C1"],
        edgecolor=INK,
        s=40,
        zorder=3,
    )

    # Small deterministic jitter separates random masks.
    offsets = np.linspace(-0.09, 0.09, len(random))

    ax.scatter(
        random,
        1 + offsets,
        color=M["C2"],
        edgecolor=INK,
        s=35,
        alpha=0.85,
        zorder=3,
    )

    ax.axvline(
        1,
        color=MUTED,
        ls="--",
        lw=1,
    )

    ax.set(
        yticks=[0, 1],
        yticklabels=[
            r"$C_1$: Shortest-$K$",
            r"$C_2$: Random-$K$",
        ],
        ylim=(-0.5, 1.5),
        xlim=(
            min(shortest.min(), random.min()) - 0.08,
            1.03,
        ),
        xlabel=(
            r"Gradient similarity, "
            r"$\cos(\hat{\mathbf{g}},"
            r"\hat{\mathbf{g}}_{\mathrm{full}})$"
        ),
        title="Matched-rollout gradient similarity",
    )

    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)

    finish(fig, "matched_gradient_similarity_pilot")


def matched_gradient_similarity():

    correction = load(
        METRICS / "censored_length_km_qwen2.5-1.5b_t1.0_seed42_lm_head" / "summary.json"
    )

    eps = load(
        METRICS / "occasional_full_group_eps0.5_qwen2.5-1.5b_t1.0_seed42_lm_head" / "summary.json"
    )

    assert correction["evaluation_groups"] == 20
    assert eps["evaluation_groups"] == 20

    assert correction["common_constant_baseline"] == 0.5
    assert eps["common_constant_baseline"] == 0.5

    assert correction["source"] == eps["source"]

    data = correction["comparisons_vs_full_constant"]

    rows = [
        (
            r"$C_0$: Full group",
            "C0",
            [1.0],
        ),
        (
            r"$C_1$: Shortest-$K$",
            "C1",
            [data["shortest_constant"]["cosine"]],
        ),
        (
            r"$C_2$: Random-$K$",
            "C2",
            [data["random_constant"]["cosine"]],
        ),
        (
            r"$C_3$: ECDF IPW",
            "C3",
            [data["pooled_uncensored_ht"]["cosine"]],
        ),
        (
            r"$C_4$: KM IPW",
            "C4",
            [data["censored_km_ht_capped"]["cosine"]],
        ),
        (
            r"$C_5$: $\varepsilon$-wait",
            "C5",
            [r["cosine"] for r in eps["c5_seed_metrics"]],
        ),
    ]

    fig, ax = plt.subplots(figsize=(5.8, 3.0))

    y = np.arange(len(rows))[::-1]

    for yy, (_, method, values) in zip(y, rows):
        values = np.array(values)

        if method == "C5":
            offsets = np.linspace(-0.13, 0.13, len(values))

            ax.scatter(
                values,
                yy + offsets,
                color=M[method],
                edgecolor=INK,
                linewidth=0.6,
                s=22,
                alpha=0.75,
                zorder=3,
            )

            mean = values.mean()

            ax.scatter(
                mean,
                yy,
                marker="D",
                color=M[method],
                edgecolor=INK,
                s=55,
                zorder=5,
                label="Mean over wait masks",
            )

            ax.text(
                mean,
                yy + 0.30,
                f"{mean:.3f}",
                ha="center",
                fontsize=8,
            )

        else:
            value = values[0]

            ax.scatter(
                value,
                yy,
                color=M[method],
                edgecolor=INK,
                s=38,
                zorder=4,
            )

            ax.text(
                value + 0.009,
                yy,
                f"{value:.3f}",
                va="center",
                fontsize=8,
            )

    ax.axvline(
        1,
        color=MUTED,
        ls="--",
        lw=1,
    )

    ax.set(
        yticks=y,
        yticklabels=[r[0] for r in rows],
        xlim=(0.75, 1.065),
        ylim=(-0.65, len(rows) - 0.45),
        xlabel=(
            r"Gradient similarity, "
            r"$\cos(\hat{\mathbf{g}},"
            r"\hat{\mathbf{g}}_{\mathrm{full}})$"
        ),
        title="Matched-rollout gradient similarity",
    )

    ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.0])

    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)

    ax.legend(
        loc="upper left",
        fontsize=7.5,
        frameon=True,
    )

    finish(fig, "matched_gradient_similarity")


# ============================================================
# Figure 3: Gradient bias and directional distortion
# ============================================================


def gradient_bias():

    panels = panel_data()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.5),
        sharey=True,
        sharex=True,
    )

    y = np.arange(len(RULES))[::-1]
    xmax = 0

    for ax, (dataset, panel) in zip(axes, panels.items()):
        color = DATASET_COLORS[dataset]

        for yy, (_, key, _) in zip(y, RULES):
            d = decomp(panel, key)

            bias = d["per_prompt"]
            se = d["per_prompt_jk_se"]
            residual = d["per_prompt_scale_matched"]

            lo = max(0, bias - 1.96 * se)
            hi = bias + 1.96 * se

            xmax = max(xmax, hi, residual)

            # Change in bias following scalar rescaling.
            ax.plot(
                [residual, bias],
                [yy, yy],
                color=color,
                lw=2.5,
                alpha=0.65,
                zorder=2,
            )

            # Original bias uncertainty.
            ax.errorbar(
                bias,
                yy,
                xerr=[[bias - lo], [hi - bias]],
                fmt="none",
                color=color,
                elinewidth=1,
                capsize=2,
                zorder=3,
            )

            # Residual bias: open marker.
            ax.scatter(
                residual,
                yy,
                facecolor="white",
                edgecolor=color,
                s=42,
                linewidth=1.3,
                zorder=4,
            )

            # Original bias: smaller filled marker.
            ax.scatter(
                bias,
                yy,
                color=color,
                edgecolor=INK,
                s=19,
                linewidth=0.6,
                zorder=5,
            )

        ax.set(
            title=dataset,
            xlabel="Relative per-prompt bias",
            ylim=(-0.6, len(RULES) - 0.4),
        )

        ax.axvline(
            0,
            color=MUTED,
            linewidth=0.8,
            zorder=1,
        )

        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)

    axes[0].set_xlim(-0.035, xmax * 1.10)

    axes[0].set_yticks(
        y,
        [label for label, _, _ in RULES],
    )

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=INK,
            ls="-",
            markersize=4,
            label="Bias (95% CI)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color=INK,
            markerfacecolor="white",
            ls="none",
            markersize=6,
            label="After optimal rescaling",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))

    save(fig, "gradient_bias")


# ============================================================
# Figure 4: Noise and shared bias
# ============================================================


def gradient_noise():

    panels = panel_data()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.6),
        sharey=True,
    )

    y = np.arange(len(RULES))[::-1]

    for j, (dataset, panel) in enumerate(panels.items()):
        color = DATASET_COLORS[dataset]
        offset = (j - 0.5) * 0.30

        noise = np.array([np.sqrt(decomp(panel, key)["within_var"]) for _, key, _ in RULES])

        shared = np.array([decomp(panel, key)["common_bias"] for _, key, _ in RULES])

        se = np.array([decomp(panel, key)["common_bias_jk_se"] for _, key, _ in RULES])

        axes[0].scatter(
            noise,
            y + offset,
            color=color,
            marker=DATASET_MARKERS[dataset],
            edgecolor=INK,
            s=25,
            label=dataset,
        )

        # Shared bias is a nonnegative norm estimate.
        lower = np.minimum(shared, 1.96 * se)

        axes[1].errorbar(
            shared,
            y + offset,
            xerr=[lower, 1.96 * se],
            color=color,
            fmt=DATASET_MARKERS[dataset],
            markeredgecolor=INK,
            markersize=5,
            elinewidth=1,
            capsize=2,
        )

    axes[0].set(
        xscale="log",
        xlabel="Relative within-prompt noise (SD)",
        title="Estimator noise",
    )

    axes[1].set(
        xlabel="Relative shared bias",
        title="Shared bias",
        xlim=(0, None),
    )

    axes[0].set_xlim(2, 30)

    axes[0].set_xticks(
        [2, 3, 5, 10, 20, 30],
        ["2", "3", "5", "10", "20", "30"],
    )

    axes[0].minorticks_off()

    # Keep near-zero bias markers inside the plotting area.
    axes[1].set_xlim(left=-0.004)

    ticks = axes[1].get_xticks()
    axes[1].set_xticks([t for t in ticks if 0 <= t <= axes[1].get_xlim()[1]])

    axes[1].axvline(
        0,
        color=MUTED,
        linewidth=0.8,
    )

    axes[0].set_yticks(
        y,
        [label for label, _, _ in RULES],
    )

    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.01),
    )

    fig.tight_layout(rect=(0, 0.10, 1, 1))

    save(fig, "gradient_noise")


# ============================================================
# Figure 5: Bias decomposition
# ============================================================


def bias_decomposition():

    panels = panel_data()

    terms = [
        (
            "Reward–length term",
            "b=0.5",
            "reward_length_term",
        ),
        (
            "Baseline term",
            "b=0.5",
            "baseline_term",
        ),
        (
            r"Bias ($b=0$)",
            "b=0",
            "bias",
        ),
        (
            r"Bias ($b=0.5$)",
            "b=0.5",
            "bias",
        ),
    ]

    fig, ax = plt.subplots(figsize=(6.0, 2.8))

    x = np.arange(len(terms))
    width = 0.33

    for j, (dataset, panel) in enumerate(panels.items()):
        eq = panel["exact_eq2_shortest_k"]

        stats = [eq[b]["decomposed"][key] for _, b, key in terms]

        mean = np.array([d["per_prompt"] for d in stats])

        se = np.array([d["per_prompt_jk_se"] for d in stats])

        shared = np.array([d["common_bias"] for d in stats])

        xx = x + (j - 0.5) * width

        ax.bar(
            xx,
            mean,
            width=width,
            color=DATASET_COLORS[dataset],
            edgecolor=INK,
            linewidth=0.8,
            label=dataset,
            yerr=1.96 * se,
            capsize=2,
        )

        for xpos, value, error in zip(xx, mean, se):
            ax.annotate(
                f"{value:.2f}",
                (xpos, value + 1.96 * error),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )

        ax.scatter(
            xx,
            shared,
            marker="_",
            color=INK,
            s=120,
            linewidth=1.8,
            zorder=5,
        )

    ax.set_xticks(
        x,
        [label for label, _, _ in terms],
    )

    ax.set(
        ylabel="Relative gradient norm",
        title="Decomposition of shortest-K bias",
        ylim=(0, None),
    )

    handles, labels = ax.get_legend_handles_labels()

    handles.append(
        Line2D(
            [],
            [],
            marker="_",
            color=INK,
            ls="none",
            markersize=10,
        )
    )

    labels.append("Shared component")

    ax.legend(handles, labels, fontsize=7.5)

    ax.set_ylim(0, ax.get_ylim()[1] * 1.10)

    finish(fig, "bias_decomposition")


# ============================================================
# Figure 6: Inclusion-probability calibration
# ============================================================


def inclusion_calibration():

    data = load(REAL / "ROLLOUT_DIAGNOSTICS.json")

    data = data["calibration"]["C0 full, b=0.5"]

    series = [
        (
            "Censored KM",
            "C4 KM (censored)",
            M["C4"],
        ),
        (
            "Pooled ECDF",
            "pooled uncensored",
            M["C3"],
        ),
        (
            "Group ECDF",
            "group ECDF (C3 candidate)",
            M["C2"],
        ),
    ]

    fig, ax = plt.subplots(figsize=(4.3, 3.7))

    ax.plot(
        [0, 1],
        [0, 1],
        color=MUTED,
        ls="--",
        lw=1,
        label="Perfect calibration",
    )

    for label, key, color in series:
        bins = data[key]["reliability"]

        x = [b["mean_q"] for b in bins]
        y = [b["kept_rate"] for b in bins]

        ax.plot(
            x,
            y,
            marker="o",
            color=color,
            label=label,
        )

    ax.set(
        xlim=(0, 1.03),
        ylim=(0, 1.03),
        aspect="equal",
        xlabel=r"Estimated inclusion probability, $\hat q$",
        ylabel="Observed inclusion rate",
        title="Inclusion-probability calibration",
    )

    ax.grid(axis="both", visible=True)
    ax.legend(loc="lower right")

    finish(fig, "inclusion_calibration")


# ============================================================
# Figure 7: Accumulated gradient error
# ============================================================


def accumulated_error():

    panels = panel_data()

    N = np.logspace(0, 4, 400)

    selected = [
        RULES[0],  # C0
        RULES[1],  # C1
        RULES[3],  # C3*
        RULES[6],  # C4
        RULES[7],  # C5 epsilon=0.5
    ]

    styles = ["--", "-", "-.", ":", "-"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.0),
        sharey=True,
    )

    for ax, (dataset, panel) in zip(axes, panels.items()):
        for j, (label, key, method) in enumerate(selected):
            d = decomp(panel, key)

            W = d["within_var"]
            B = d["per_prompt"]
            B_shared = d["common_bias"]

            error = np.sqrt(W + B**2 + (N - 1) * B_shared**2)

            ax.plot(
                N,
                error,
                color=M[method],
                ls=styles[j],
                label=label,
            )

        # Solve for the C1-C5 crossover under
        # the frozen-panel accumulated-error model.
        d1 = decomp(panel, RULES[1][1])
        d5 = decomp(panel, RULES[7][1])

        a1 = d1["within_var"] + d1["per_prompt"] ** 2
        a5 = d5["within_var"] + d5["per_prompt"] ** 2

        b1 = d1["common_bias"] ** 2
        b5 = d5["common_bias"] ** 2

        if b1 > b5:
            cross = 1 + (a5 - a1) / (b1 - b5)

            if 1 <= cross <= N[-1]:
                error_cross = np.sqrt(a1 + (cross - 1) * b1)

                ax.scatter(
                    cross,
                    error_cross,
                    color=INK,
                    edgecolor="white",
                    s=27,
                    zorder=6,
                )

                ax.annotate(
                    rf"$N^*\approx {cross:,.0f}$",
                    (cross, error_cross),
                    xytext=(-8, -27),
                    textcoords="offset points",
                    ha="right",
                    fontsize=8,
                    arrowprops={
                        "arrowstyle": "-",
                        "color": MUTED,
                        "lw": 0.7,
                    },
                )

                print(f"{dataset}: projected C1-C5 crossover at {cross:,.0f} steps")

        ax.axvline(
            150,
            color=MUTED,
            ls="--",
            lw=0.9,
        )

        ax.axhline(
            1,
            color=MUTED,
            ls=":",
            lw=0.9,
        )

        ax.set(
            xscale="log",
            yscale="log",
            title=dataset,
            xlabel=r"Independent update steps, $N$",
        )

        ax.text(
            150,
            0.04,
            r"$N=150$",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8,
        )

    axes[0].set_ylabel(r"Normalized accumulated error, $\mathrm{RMSE}_N$")

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.015),
    )

    fig.tight_layout(rect=(0, 0.13, 1, 1))

    save(fig, "accumulated_error")


# ============================================================
# Figure 8: Gradient-norm transfer
# ============================================================


def gradient_norm_transfer():

    data = load(METRICS / "norm_transfer.json")["datasets"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.1, 3.15),
        sharex=True,
        sharey=True,
    )

    offsets = {
        "C1": (-8, -10),
        "C2": (7, 5),
        "C4": (6, 5),
        "C5": (6, 5),
    }

    for ax, (dataset, key) in zip(
        axes,
        [
            ("GSM8K", "GSM8K"),
            ("ARC-Challenge", "ARC"),
        ],
    ):
        ax.plot(
            [0.6, 1.8],
            [0.6, 1.8],
            color=MUTED,
            ls="--",
            lw=1,
        )

        for method, d in data[key]["conditions"].items():
            if method == "C0":
                continue

            x = d["panel_predicted_ratio"]
            y = d["training_rms_ratio"]
            lo, hi = d["training_ci95"]

            ax.errorbar(
                x,
                y,
                yerr=[[y - lo], [hi - y]],
                color=M[method],
                marker="o",
                markeredgecolor=INK,
                markersize=6,
                capsize=2,
                elinewidth=1.1,
            )

            ax.annotate(
                rf"$C_{method[1:]}$",
                (x, y),
                xytext=offsets[method],
                textcoords="offset points",
                fontsize=9,
            )

        ax.set(
            title=dataset,
            xlim=(0.6, 1.8),
            ylim=(0.6, 1.8),
            aspect="equal",
            xlabel="Frozen-panel prediction",
        )

        ax.grid(axis="both", visible=True)

    axes[0].set_ylabel("Relative training gradient norm")

    finish(fig, "gradient_norm_transfer")


# ============================================================
# Figure 9: Raw training gradient distributions
# ============================================================

TRAINING_STEMS = {
    "C0": "full_group",
    "C1": "shortest6",
    "C2": "random6",
    "C4": "c4_km_cap10",
    "C5": "occasional_full_group_eps0.5",
}


def training_norms(dataset, method):

    values = []

    for seed in SEEDS:
        stem = TRAINING_STEMS[method]

        base = f"{stem}_constant_baseline_qwen2.5-1.5b_t1.0_seed{seed}"

        if dataset == "GSM8K":
            run = base + "_rcc"
        else:
            run = "arc_" + base

        path = METRICS / run / "trainer_metrics.jsonl"

        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

        norms = {int(r["step"]): float(r["grad_norm"]) for r in rows if "grad_norm" in r}

        if sorted(norms) != list(range(1, 151)):
            raise ValueError(f"Unexpected training steps: {run}")

        values.extend(norms[s] for s in range(1, 151))

    values = np.asarray(values)

    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite gradient norms: {dataset}/{method}")

    return values


def training_gradient_distribution():

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.65),
        sharex=True,
        sharey=True,
    )

    methods = list(TRAINING_STEMS)
    y = np.arange(len(methods))[::-1]

    for ax, dataset in zip(
        axes,
        ["GSM8K", "ARC-Challenge"],
    ):
        for yy, method in zip(y, methods):
            values = training_norms(dataset, method)

            p05, p25, p50, p75, p95, p99 = np.percentile(
                values,
                [5, 25, 50, 75, 95, 99],
            )

            color = M[method]

            # 5th-95th percentile range.
            ax.plot(
                [p05, p95],
                [yy, yy],
                color=color,
                lw=1.1,
                zorder=2,
            )

            ax.plot(
                [p05, p95],
                [yy, yy],
                color=color,
                marker="|",
                markersize=7,
                ls="none",
            )

            # Interquartile range.
            ax.plot(
                [p25, p75],
                [yy, yy],
                color=color,
                lw=6,
                solid_capstyle="butt",
                zorder=3,
            )

            # Median.
            ax.scatter(
                p50,
                yy,
                color="white",
                edgecolor=INK,
                s=25,
                zorder=5,
            )

            # Upper-tail diagnostic.
            ax.scatter(
                p99,
                yy,
                marker="D",
                color=color,
                edgecolor=INK,
                s=26,
                zorder=4,
            )

        ax.set(
            title=dataset,
            xlabel=r"Gradient norm, $\|\hat{\mathbf{g}}\|_2$",
            xlim=(0, None),
            ylim=(-0.55, len(methods) - 0.45),
        )

        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)

    axes[0].set_yticks(
        y,
        [rf"$C_{m[1:]}$" for m in methods],
    )

    handles = [
        Line2D(
            [],
            [],
            color=INK,
            lw=1,
            label="5th–95th percentile",
        ),
        Line2D(
            [],
            [],
            color=INK,
            lw=5,
            label="Interquartile range",
        ),
        Line2D(
            [],
            [],
            color=INK,
            marker="o",
            markerfacecolor="white",
            ls="none",
            label="Median",
        ),
        Line2D(
            [],
            [],
            color=INK,
            marker="D",
            ls="none",
            markersize=4,
            label="99th percentile",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=7.5,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))

    save(fig, "training_gradient_distribution")


# ============================================================
# Figure 10: Cross-dataset downstream accuracy
# ============================================================


def downstream_accuracy():

    gsm = load(METRICS / "seed_analysis.json")
    arc = load(METRICS / "arc_seed_analysis.json")

    conditions = [
        (
            r"$C_0$ vs. pretrained",
            "C0",
            None,
            "C0_vs_pretrained",
        ),
        (
            r"$C_1$ vs. $C_0$",
            "C1",
            "shortest",
            "C1_vs_C0",
        ),
        (
            r"$C_2$ vs. $C_0$",
            "C2",
            "random",
            "C2_vs_C0",
        ),
        (
            r"$C_4$ vs. $C_0$",
            "C4",
            "c4",
            "C4_vs_C0",
        ),
        (
            r"$C_5$ vs. $C_0$",
            "C5",
            "eps",
            "C5_vs_C0",
        ),
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.0),
        sharex=True,
        sharey=True,
    )

    y = np.arange(len(conditions))[::-1]

    for ax, dataset in zip(
        axes,
        ["GSM8K", "ARC-Challenge"],
    ):
        ax.axvline(
            0,
            color=MUTED,
            ls="--",
            lw=1,
        )

        for yy, (_, method, gkey, akey) in zip(y, conditions):
            if dataset == "GSM8K":
                if method == "C0":
                    per = np.array(
                        [gsm["per_seed"][str(s)]["full"]["vs_pretrained_pp"] for s in SEEDS]
                    )

                    # Evaluations span GPU types.
                    # No pooled question interval.
                    question_ci = None

                else:
                    d = gsm["pooled"][gkey]

                    per = np.array(d["per_seed_pp"])
                    question_ci = d["question_boot_ci95_pp"]

            else:
                d = arc["comparisons"][akey]

                per = np.array(d["per_seed_pp"])
                question_ci = d["question_ci95_pp"]

            mean = per.mean()
            lo, hi = t_interval(per)

            # Thin interval: training-seed uncertainty.
            ax.plot(
                [lo, hi],
                [yy, yy],
                color=INK,
                lw=1,
                zorder=2,
            )

            # Thick interval: question uncertainty.
            if question_ci is not None:
                ax.plot(
                    question_ci,
                    [yy, yy],
                    color=M[method],
                    lw=4,
                    solid_capstyle="butt",
                    zorder=3,
                )

            # Mean difference.
            ax.scatter(
                mean,
                yy,
                color=M[method],
                edgecolor=INK,
                s=40,
                zorder=5,
            )

            # Individual training seeds.
            ax.scatter(
                per,
                np.full(len(per), yy + 0.23),
                color=MUTED,
                s=13,
                zorder=4,
            )

        ax.set(
            title=dataset,
            xlabel=r"Accuracy difference, $\Delta A$ (pp)",
            ylim=(-0.45, len(conditions) - 0.35),
        )

        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)

    axes[0].set_yticks(
        y,
        [c[0] for c in conditions],
    )

    handles = [
        Line2D(
            [],
            [],
            color=INK,
            lw=1,
            label="95% seed CI",
        ),
        Line2D(
            [],
            [],
            color="#467B9D",
            lw=4,
            label="95% question CI",
        ),
        Line2D(
            [],
            [],
            color=INK,
            marker="o",
            ls="none",
            label="Mean",
        ),
        Line2D(
            [],
            [],
            color=MUTED,
            marker="o",
            ls="none",
            markersize=4,
            label="Individual seed",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.015),
    )

    fig.tight_layout(rect=(0, 0.12, 1, 1))

    save(fig, "downstream_accuracy")


# ============================================================
# Figure 11: Simulated decoding savings
# ============================================================


def simulated_decode_savings():

    data = load(REAL / "SIMULATED_WAIT.json")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.05),
        sharey=True,
    )

    series = [
        ("GSM8K", "training_rollouts"),
        ("ARC-Challenge", "arc_training_rollouts"),
    ]

    for dataset, key in series:
        source = data[key]

        B = sorted(map(int, source))

        stats = np.array([source[str(b)] for b in B]) * 100

        color = DATASET_COLORS[dataset]

        axes[0].plot(
            B,
            stats[:, 0],
            marker=DATASET_MARKERS[dataset],
            color=color,
            label=dataset,
        )

        axes[0].fill_between(
            B,
            stats[:, 1],
            stats[:, 2],
            color=color,
            alpha=0.16,
            linewidth=0,
        )

    axes[0].set_title("Training-length distributions")
    axes[0].legend()

    # Cap sensitivity, using pilot lengths.
    source = data["pilot_capped"]

    B = sorted(map(int, source))

    for cap, color in [
        ("512", M["C1"]),
        ("1024", M["C3"]),
        ("2048", M["C5"]),
    ]:
        y = [100 * source[str(b)][cap] for b in B]

        axes[1].plot(
            B,
            y,
            marker="o",
            color=color,
            label=rf"$L_{{\max}}={cap}$",
        )

    axes[1].set_title("Generation-cap sensitivity")
    axes[1].legend()

    for ax in axes:
        ax.set_xscale("log", base=2)

        ax.set(
            xlabel=r"Prompts per step, $B$",
            ylim=(0, 100),
        )

    axes[0].set_ylabel("Simulated decode-iteration savings (%)")

    finish(fig, "simulated_decode_savings")


def eps_wait_tradeoff():
    """Bias and accumulated-error trade-off for epsilon-wait."""

    panels = panel_data()

    G, K = 8, 6
    N = 150

    fig, axes = plt.subplots(
        1, 2,
        figsize=(7.2, 3.0),
        sharex=True,
    )

    rules = [
        (0.0, "C1 shortest-6, b=0.5"),
        (0.2, "C5 ε=0.2, group-conditional, b=0.5"),
        (0.5, "C5 ε=0.5, group-conditional, b=0.5"),
        (1.0, "C0 full, b=0.5"),
    ]

    def cost(eps):
        return K / G + eps * (1 - K / G)

    def rmse_n(d):
        return np.sqrt(
            d["within_var"]
            + d["per_prompt"] ** 2
            + (N - 1) * d["common_bias"] ** 2
        )

    xs = np.array([cost(eps) for eps, _ in rules])

    all_bias = []
    all_error = []

    for dataset, panel in panels.items():

        color = DATASET_COLORS[dataset]
        marker = DATASET_MARKERS[dataset]

        bias = np.array([
            decomp(panel, key)["per_prompt"]
            for _, key in rules
        ])

        error = np.array([
            rmse_n(decomp(panel, key))
            for _, key in rules
        ])

        all_bias.append(bias)
        all_error.append(error)

        for ax, values in zip(axes, [bias, error]):

            ax.plot(
                xs,
                values,
                color=color,
                marker=marker,
                markersize=6,
                linewidth=1.8,
                label=dataset,
                zorder=3,
            )

    all_bias = np.asarray(all_bias)
    all_error = np.asarray(all_error)

    # Annotate each epsilon setting only once per panel.
    for ax, values in zip(
        axes, [all_bias, all_error]
    ):

        for i in [1, 2]:

            eps = rules[i][0]

            ax.annotate(
                rf"$\varepsilon={eps:.1f}$",
                (xs[i], values[:, i].max()),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for ax in axes:

        ax.axvline(
            K / G,
            color=MUTED,
            ls="--",
            lw=0.8,
            zorder=1,
        )

        ax.axvline(
            1.0,
            color=MUTED,
            ls="--",
            lw=0.8,
            zorder=1,
        )

        ax.set(
            xlim=(0.73, 1.02),
            xticks=np.linspace(0.75, 1.0, 6),
            xlabel=r"Expected retained fraction, $\mathbb{E}[|S|]/G$",
        )

        ax.grid(axis="both", visible=True)

    # Additional vertical headroom for annotations.
    axes[0].set(
        ylim=(-0.035, all_bias.max() * 1.22),
        ylabel="Relative per-prompt bias",
        title="Bias–cost trade-off",
    )

    axes[1].set(
        ylim=(
            all_error.min() - 0.18,
            all_error.max() * 1.12,
        ),
        ylabel=r"Projected accumulated error, $\mathrm{RMSE}_{150}$",
        title=r"Error–cost trade-off at $N=150$",
    )

    # Place C1 above the reference markers.
    axes[0].annotate(
        r"$C_1$ cost",
        (K / G, all_bias[:, 0].max()),
        xytext=(5, 12),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8,
    )

    axes[1].text(
        0.995,
        0.96,
        r"$C_0$ cost",
        transform=axes[1].get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=8,
    )

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        fontsize=8,
    )

    fig.tight_layout(rect=(0, 0.09, 1, 1))

    save(fig, "eps_wait_tradeoff")


# ============================================================
# Artifact documentation
# ============================================================

CAPTIONS = {
    "reward_length_rank": (
        "Reward by response-length rank. "
        "GSM8K pilot and training rollouts use different "
        "repetition penalties (RP). Shaded region marks "
        "the ranks excluded by shortest-6. "
        "Error bars are 95% group-bootstrap intervals."
    ),
    "matched_gradient_similarity": (
        "Matched-rollout gradient similarity. "
        "Cosine similarity with the full-group gradient "
        "on identical frozen-model pilot rollouts. "
        "Random-K points correspond to different masks. "
        "These are finite-sample discrepancies, not "
        "estimates of population bias."
    ),
    "gradient_bias": (
        "Directional distortion under response selection. "
        "Per-prompt gradient bias is normalized by the "
        "RMS per-prompt reference gradient norm. "
        "Filled markers show bias with approximate 95% "
        "jackknife intervals; open markers show residual "
        "bias after optimal scalar rescaling."
    ),
    "gradient_noise": (
        "Noise and shared bias across estimators. "
        "Within-prompt noise is the standard deviation "
        "of a single group estimate. Shared bias captures "
        "the component common across prompts. Both are "
        "normalized by the RMS per-prompt gradient norm. "
        "Shared-bias intervals use 1.96 jackknife SE."
    ),
    "bias_decomposition": (
        "Decomposition of shortest-K bias. "
        "Bars show the relative per-prompt norms of "
        "reward-length, baseline and resulting bias terms "
        "using exact inclusion probabilities. "
        "Horizontal ticks denote their shared components. "
        "The two vector terms need not add in norm. "
        "Error bars use 1.96 jackknife SE."
    ),
    "inclusion_calibration": (
        "Calibration of estimated inclusion probabilities. "
        "Observed inclusion rates are compared against "
        "mean estimated probabilities in calibration bins "
        "from GSM8K full-group training rollouts."
    ),
    "accumulated_error": (
        "Projected accumulated gradient error. "
        "Curves use the frozen-panel decomposition "
        "sqrt(W + B^2 + (N-1) B_shared^2), normalized "
        "by sqrt(N) times the RMS per-prompt gradient norm. "
        "Assumes independent groups with a fixed policy. "
        "The vertical line marks the actual training "
        "budget of 150 steps. The curves are projections, "
        "not observed long-horizon training trajectories."
    ),
    "gradient_norm_transfer": (
        "Transfer of frozen-panel noise predictions "
        "to full-parameter training. The dashed line "
        "denotes equality. Intervals are obtained by "
        "resampling paired training steps within seeds. "
        "GSM8K uses A100 runs and ARC uses H100 runs."
    ),
    "training_gradient_distribution": (
        "Distribution of logged full-parameter gradient "
        "norms across three seeds and 150 optimization "
        "steps per seed. Each empirical CDF pools 450 "
        "logged values. GSM8K uses A100 runs for all "
        "conditions; ARC uses H100 runs."
    ),
    "downstream_accuracy": (
        "Paired downstream accuracy comparisons. "
        "Thin bars denote 95% Student-t intervals over "
        "three training seeds; thick bars denote 95% "
        "paired question-bootstrap intervals. "
        "Small points denote individual seeds. "
        "The GSM8K pretrained comparison has no pooled "
        "question interval because evaluations span "
        "GPU types. Seed intervals govern claims "
        "about differences between training rules."
    ),
    "simulated_decode_savings": (
        "Simulated decoding savings under shortest-6. "
        "Left: savings based on logged training lengths "
        "with 95% bootstrap intervals. Right: sensitivity "
        "to generation caps using pilot lengths. "
        "These are decode-iteration savings, not measured "
        "wall-clock acceleration."
    ),
}


CAPTIONS["matched_gradient_similarity_pilot"] = (
    CAPTIONS["matched_gradient_similarity"] + " Exploratory 40-group pilot with group-dependent "
    "baselines; intended for the appendix."
)

CAPTIONS["matched_gradient_similarity"] = (
    "Matched-rollout gradient similarity across estimators. "
    "Twenty held-out pilot groups, constant baseline b=0.5, "
    "frozen-model LM-head gradients and retokenized responses. "
    "The first twenty pilot groups calibrate the estimated "
    "inclusion probabilities. C3 uses pooled uncensored ECDF "
    "estimates and C4 uses censored Kaplan-Meier estimates "
    "with a cap of 10. C5 uses epsilon=0.5, with ten wait-mask "
    "realizations and their mean (diamond). C0 is the reference. "
    "The correction summaries come from separate executions "
    "on the same evaluation groups and have small numerical "
    "differences in reference gradient norms. These results "
    "measure finite-sample alignment, not population bias."
)

CAPTIONS["training_gradient_distribution"] = (
    "Distribution of logged full-parameter gradient norms. "
    "Each condition pools 450 optimization steps across "
    "three training seeds. Thin lines denote the 5th–95th "
    "percentile range, thick lines the interquartile range, "
    "open circles the median, and diamonds the 99th percentile. "
    "These are descriptive quantiles, not confidence intervals. "
    "GSM8K uses A100 runs and ARC uses H100 runs."
)

CAPTIONS["accumulated_error"] += (
    " Annotated crossover points compare C1 with C5 under "
    "the fitted frozen-panel accumulated-error model; "
    "they are point estimates, not observed training outcomes."
)

CAPTIONS["gradient_bias"] += (
    " Connecting segments show the change induced by optimal "
    "scalar rescaling; coincident markers indicate that "
    "rescaling does not reduce the estimated bias."
)

CAPTIONS["eps_wait_tradeoff"] = (
    "Bias and accumulated-error trade-off under epsilon-wait. "
    "Expected retained fraction is a proxy for generation cost, "
    "not measured runtime. Positive waiting probabilities "
    "preserve conditional unbiasedness while introducing "
    "additional variance. C0 corresponds to epsilon=1. "
    "The right panel reports projected accumulated error "
    "at N=150 under the frozen-panel decomposition. "
    "Connecting lines guide the eye between evaluated "
    "estimators; C1 is a separate reference estimator, "
    "not epsilon-wait evaluated at epsilon=0."
)


def captions():

    lines = [
        "# Empirical Figures",
        "",
        "Generated from committed experimental data.",
        "",
    ]

    for stem, caption in CAPTIONS.items():
        lines.extend(
            [
                f"## {stem}",
                "",
                f"![{stem}]({stem}.png)",
                "",
                caption,
                "",
            ]
        )

    (OUT / "EMPIRICAL_FIGURES.md").write_text("\n".join(lines))


# ============================================================
# Entry point
# ============================================================


def main():

    figures = [
        reward_length_rank,
        matched_gradient_similarity,
        matched_gradient_similarity_pilot,
        eps_wait_tradeoff,
        gradient_bias,
        gradient_noise,
        bias_decomposition,
        inclusion_calibration,
        accumulated_error,
        gradient_norm_transfer,
        training_gradient_distribution,
        downstream_accuracy,
        simulated_decode_savings,
    ]

    for fn in figures:
        fn()

    captions()

    print()
    print(f"Generated {len(figures)} empirical figures.")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()

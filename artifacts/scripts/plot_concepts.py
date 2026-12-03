"""Conceptual and analytical figures for GRPO-StragglerBias."""

from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from plot_style import (
    DIAGRAM_COLORS as C,
)
from plot_style import (
    METHOD_COLORS as M,
)
from plot_style import (
    apply_style,
)

OUT = Path(__file__).resolve().parents[1] / "figures"

G, K = 8, 6

# Schematic response lengths.
L = np.array(
    [
        2.1,
        3.0,
        1.4,
        4.4,
        2.6,
        1.8,
        3.3,
        2.3,
    ]
)

T = np.sort(L)[K - 1]
INK = C["border"]


# ============================================================
# Shared utilities
# ============================================================


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)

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


def serif():
    apply_style()

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Liberation Serif",
                "STIXGeneral",
            ],
            "mathtext.fontset": "stix",
            "hatch.linewidth": 0.55,
        }
    )


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        (x2, y2),
        (x1, y1),
        arrowprops={
            "arrowstyle": "->",
            "lw": 0.9,
            "color": INK,
            "mutation_scale": 9,
        },
        annotation_clip=False,
    )


# ============================================================
# Figure 1: Straggler selection
# ============================================================


def _draw_rollout_panel(
    ax,
    stop,
    label_left,
    cutoff_label,
    show_hatched,
    panel_label,
):
    ax.set_xlim(0, 5.35)
    ax.set_ylim(-0.80, 2.80)
    ax.axis("off")

    x0 = 0.55
    top = 2.15
    spacing = 0.28
    h = 0.18

    ax.text(
        x0,
        2.60,
        label_left,
        ha="left",
        va="center",
        fontsize=13,
    )

    for i, length in enumerate(L):
        y = top - i * spacing
        dropped = show_hatched and length > stop

        ax.text(
            x0 - 0.12,
            y + h / 2,
            rf"$y_{{{i + 1}}}$",
            ha="right",
            va="center",
            fontsize=10,
        )

        ax.add_patch(
            Rectangle(
                (x0, y),
                min(length, stop),
                h,
                facecolor=C["excluded" if dropped else "sampling"],
                edgecolor=INK,
                lw=0.65,
            )
        )

        if dropped:
            ax.add_patch(
                Rectangle(
                    (x0 + stop, y),
                    length - stop,
                    h,
                    facecolor="white",
                    edgecolor="#888888",
                    hatch="///",
                    linestyle="--",
                    lw=0.65,
                )
            )

    bottom_y = top - (G - 1) * spacing

    # Selection threshold.
    ax.plot(
        [x0 + stop] * 2,
        [bottom_y - 0.08, top + 0.28],
        color=INK,
        ls="--",
        lw=0.8,
    )

    ax.text(
        x0 + stop,
        top + 0.34,
        cutoff_label,
        ha="center",
        va="bottom",
        fontsize=11,
    )

    # Common decoding horizon.
    arrow(
        ax,
        x0,
        -0.04,
        x0 + max(L) + 0.15,
        -0.04,
    )

    ax.text(
        x0 + max(L) / 2,
        -0.23,
        "Decode iterations",
        ha="center",
        va="center",
        fontsize=10,
    )

    ax.text(
        x0 + max(L) / 2,
        -0.57,
        panel_label,
        ha="center",
        va="center",
        fontsize=11,
    )


def selection():
    serif()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.75),
    )

    _draw_rollout_panel(
        axes[0],
        stop=max(L),
        label_left=r"$C_0$",
        cutoff_label=r"$L_{(G)}$",
        show_hatched=False,
        panel_label=r"(a) Full-group GRPO",
    )

    _draw_rollout_panel(
        axes[1],
        stop=T,
        label_left=r"$C_1$",
        cutoff_label=r"$L_{(K)}$",
        show_hatched=True,
        panel_label=r"(b) Shortest-$K$ selection",
    )

    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.02,
        wspace=0.10,
    )

    save(fig, "straggler_selection")


# ============================================================
# Figure 2: Analytical inclusion probability
# ============================================================


def keep_probability():
    apply_style()

    u = np.linspace(0, 1, 501)

    q = sum(comb(G - 1, j) * u**j * (1 - u) ** (G - 1 - j) for j in range(K))

    fig, ax = plt.subplots(figsize=(4.7, 3.0))

    ax.plot(
        u,
        q,
        color=M["C1"],
        label=r"Shortest-$K$, $q(L)$",
    )

    ax.axhline(
        K / G,
        color=M["C2"],
        ls="--",
        label=r"Random-$K$, $K/G$",
    )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.04),
        xlabel=r"Length quantile, $F(L)$",
        ylabel=r"Keep probability, $q(L)$",
        title=r"Length-dependent inclusion ($G=8$, $K=6$)",
    )

    ax.legend(loc="lower left")

    fig.tight_layout()

    save(fig, "keep_probability")


# ============================================================
# Figure 3: Estimator comparison
# ============================================================


def corrections():
    serif()

    fig, ax = plt.subplots(figsize=(5.8, 3.1))

    ax.set_xlim(0, 7.35)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    x0 = 1.05
    w = 0.65
    h = 0.44

    gap = 0.10
    group_gap = 0.12

    # Estimator families:
    # C0-C2: Selection
    # C3-C4: Reweighting
    # C5:    Stochastic restoration

    ys = [
        4.15,
        3.55,
        2.95,
        2.10,
        1.50,
        0.65,
    ]

    def cell_x(i):
        return x0 + i * (w + gap) + (group_gap if i >= K else 0)

    # Kept and dropped sets under shortest-K.
    ax.text(
        (cell_x(0) + cell_x(K - 1) + w) / 2,
        4.72,
        r"$S_K$",
        ha="center",
        va="center",
        fontsize=13,
    )

    ax.text(
        (cell_x(K) + cell_x(G - 1) + w) / 2,
        4.72,
        r"$D$",
        ha="center",
        va="center",
        fontsize=13,
    )

    # Schematic realization of a random-K mask.
    # It retains exactly K responses, irrespective of length.
    random_kept = {0, 1, 3, 4, 6, 7}

    for rule, y in enumerate(ys):
        ax.text(
            0.40,
            y,
            rf"$C_{rule}$",
            ha="center",
            va="center",
            fontsize=14,
        )

        for i in range(G):
            tail = i >= K

            symbol = r"$1$"
            fill = C["sampling"]
            edge = INK
            linestyle = "-"

            # C0: Full group.
            if rule == 0:
                pass

            # C1: Shortest-K.
            elif rule == 1:
                if tail:
                    symbol = r"$0$"

            # C2: Random-K.
            elif rule == 2:
                if i not in random_kept:
                    symbol = r"$0$"

            # C3: Horvitz-Thompson weighting.
            elif rule == 3:
                symbol = r"$0$" if tail else r"$1/\hat{q}_i$"
                fill = C["correction"]

            # C4: Censored KM with capped weights.
            elif rule == 4:
                symbol = r"$0$" if tail else r"$w_i$"
                fill = C["correction"]

            # C5: Epsilon-wait.
            elif rule == 5:
                if tail:
                    symbol = r"$c/\varepsilon$"
                    fill = C["correction"]
                    linestyle = "--"

            # Excluded contributions.
            if symbol == r"$0$":
                fill = C["excluded"]
                edge = "#888888"
                linestyle = "--"

            x = cell_x(i)

            ax.add_patch(
                Rectangle(
                    (x, y - h / 2),
                    w,
                    h,
                    facecolor=fill,
                    edgecolor=edge,
                    lw=0.75,
                    linestyle=linestyle,
                )
            )

            ax.text(
                x + w / 2,
                y,
                symbol,
                ha="center",
                va="center",
                fontsize=11,
            )

    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.99,
        bottom=0.01,
    )

    save(fig, "correction_mechanisms")


# ============================================================
# Manuscript captions
# ============================================================


def captions():

    (OUT / "CONCEPT_CAPTIONS.tex").write_text(r"""
% straggler_selection.pdf

\caption{
\textbf{Length-dependent response selection in GRPO.}
(a) Full-group GRPO retains all $G$ sampled responses
and waits until the maximum response length $L_{(G)}$.
(b) Shortest-$K$ selection retains the $K$ shortest
responses, indexed by $S_K$, and terminates generation
at the $K$-th order statistic $L_{(K)}$ in an idealized
early-termination system.
Grey prefixes represent excluded responses, while
hatched regions denote counterfactual decoding beyond
the selection threshold.
Under Dr.\ GRPO, the normalization remains fixed at $G$.
The schematic illustrates the selection mechanism,
not measured runtime savings.
}


% keep_probability.pdf

\caption{
\textbf{Length-dependent inclusion probability.}
Under a continuous response-length distribution $F$,
shortest-$K$ selection retains a response of length $L$
with probability
$q(L)=\Pr[\mathrm{Bin}(G-1,F(L))\leq K-1]$.
Random-$K$ retains each response with constant
probability $K/G$.
The curves are analytical for $G=8$ and $K=6$;
discrete length ties require the corresponding
tie-aware formulation.
}


% correction_mechanisms.pdf

\caption{
\textbf{Response weighting across selection and correction rules.}
Columns represent $G=8$ responses ordered by length,
with $S_K$ denoting the $K=6$ shortest responses and
$D$ their complement.
$C_0$ retains all responses,
$C_1$ retains the shortest $K$, and
$C_2$ retains a uniformly sampled subset of size $K$,
illustrated by one possible selection mask.
$C_3$ applies inverse-probability weights
$1/\hat{q}_i$, with the oracle variant $C_3^*$
using exact inclusion probabilities.
$C_4$ uses censored Kaplan--Meier estimates with
capped weights
$w_i=\min(1/\hat{q}_{\mathrm{KM},i},10)$.
$C_5$ restores the dropped contributions with weight
$c/\varepsilon$, where
$c\sim\mathrm{Bernoulli}(\varepsilon)$
is shared across the group.
Blue, green, and grey cells denote unit-weight,
corrected, and excluded contributions, respectively.
The diagram represents multiplicative contribution
weights under a common fixed denominator $G$ and
does not distinguish baseline variants.
}
""")


# ============================================================
# Entry point
# ============================================================


def main():

    selection()
    keep_probability()
    corrections()
    captions()

    print("Generated 3 conceptual/analytical figures.")


if __name__ == "__main__":
    main()

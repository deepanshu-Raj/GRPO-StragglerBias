"""Shared publication style for GRPO-StragglerBias."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

STYLE = json.loads(
    (ROOT / "style.json").read_text()
)

SURFACES = STYLE["surfaces"]
METHOD_COLORS = STYLE["estimators"]
DIAGRAM_COLORS = STYLE["diagrams"]


def apply_style():
    plt.rcParams.update({
        "font.family": STYLE["typography"]["plots"],
        "mathtext.fontset": STYLE["typography"]["mathtext"],

        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,

        "figure.facecolor": SURFACES["canvas"],
        "axes.facecolor": SURFACES["plot"],
        "savefig.facecolor": SURFACES["canvas"],

        "text.color": SURFACES["ink"],
        "axes.labelcolor": SURFACES["ink"],
        "axes.edgecolor": SURFACES["ink"],
        "axes.linewidth": 1.0,

        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.axisbelow": True,

        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": SURFACES["grid"],
        "grid.linewidth": 1.0,

        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "lines.markeredgewidth": 0.8,
        "lines.markeredgecolor": SURFACES["ink"],

        "patch.edgecolor": SURFACES["ink"],
        "patch.force_edgecolor": True,
        "patch.linewidth": 0.8,

        "errorbar.capsize": 2,
        "legend.frameon": True,
        "legend.facecolor": SURFACES["canvas"],
        "legend.edgecolor": "#CCCCCC",

        "pdf.fonttype": STYLE["export"]["pdf_fonttype"],
        "svg.fonttype": STYLE["export"]["svg_fonttype"],
        "savefig.dpi": STYLE["export"]["preview_dpi"],
    })


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    for fmt in STYLE["export"]["formats"]:
        fig.savefig(
            path.with_suffix(f".{fmt}"),
            bbox_inches="tight",
            pad_inches=0.04,
        )

    plt.close(fig)

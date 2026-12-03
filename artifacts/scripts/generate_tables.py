"""Publication-quality LaTeX tables for GRPO-StragglerBias."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
METRICS = ROOT / "results" / "metrics"

OUT = ARTIFACTS / "tables"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
T95 = 4.3026527297

CAPTIONS = {}


# ============================================================
# Shared utilities
# ============================================================


def load(path):
    return json.loads(Path(path).read_text())


def panels():
    return [
        load(METRICS / "gradient_panel_qwen1.5b_p128_s64_rp1" / "summary.json"),
        load(METRICS / "gradient_panel_arc_qwen1.5b_p128_s64_rp1" / "summary.json"),
    ]


def fmt(x, digits=2):
    return f"{float(x):.{digits}f}"


def signed(x, digits=2):
    return f"{float(x):+.{digits}f}"


def delta(x, digits=2):
    """Color indicates sign, not statistical significance."""

    value = signed(x, digits)

    if x > 0:
        return rf"\positive{{{value}}}"

    if x < 0:
        return rf"\negative{{{value}}}"

    return value


def interval(values, digits=2):

    if values is None:
        return "--"

    lo, hi = values

    return f"[{signed(lo, digits)}, {signed(hi, digits)}]"


def seed_ci(values):

    values = np.asarray(values, dtype=float)

    assert len(values) == 3

    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values))

    return (
        mean - T95 * se,
        mean + T95 * se,
    )


def estimate_se(value, se, digits=2):

    if round(se, digits) == 0:
        return fmt(value, digits)

    return (
        rf"${fmt(value, digits)}"
        rf"\pm{fmt(se, digits)}$"
    )


def row(*cells, highlight=False):

    prefix = r"\highlightrow " if highlight else ""

    return prefix + " & ".join(map(str, cells)) + r" \\"


def band(n, title):

    return (
        rf"\blockheader{{{n}}}"
        rf"{{\textbf{{{title}}}}}"
    )


def table(stem, columns, rows, caption, colsep=5):

    lines = [
        "% Automatically generated. Do not edit manually.",
        r"\begingroup",
        r"\tablestyle",
        rf"\setlength{{\tabcolsep}}{{{colsep}pt}}",
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\endgroup",
        "",
    ]

    path = OUT / f"{stem}.tex"
    path.write_text("\n".join(lines))

    CAPTIONS[stem] = caption

    print(f"Generated: {path.name}")

    return path


# ============================================================
# Table 1: Estimator taxonomy
# ============================================================


def estimator_taxonomy():

    rows = [
        row(
            r"\textbf{Method}",
            r"\textbf{Selection}",
            r"\textbf{Weight}",
            r"\textbf{Bias guarantee}",
            r"\textbf{Waiting}",
        ),
        r"\midrule",
        band(5, "Selection rules"),
        row(
            r"$C_0$ Full group",
            r"All $G$",
            r"$1$",
            "Unbiased",
            r"$L_{(G)}$",
        ),
        row(
            r"$C_1$ Shortest-$K$",
            r"$S_K$",
            r"$1$",
            "Directional bias",
            r"$L_{(K)}$",
        ),
        row(
            r"$C_2$ Random-$K$",
            r"Uniform $K$",
            r"$1$",
            r"Scale: $K/G$",
            r"$L_{(G)}$",
        ),
        r"\midrule",
        band(5, "Inverse-probability corrections"),
        row(
            r"$C_3$ HT",
            r"$S_K$",
            r"$1/\hat q_i$",
            "No general guarantee",
            r"$L_{(K)}$",
        ),
        row(
            r"$C_3^*$ Oracle HT",
            r"$S_K$",
            r"$1/q_i$",
            "Unbiased",
            r"$L_{(K)}$",
        ),
        row(
            r"$C_4$ Capped KM",
            r"$S_K$",
            r"$\min(1/\hat q_i,10)$",
            "Generally biased",
            r"$L_{(K)}$",
        ),
        row(
            r"$C_4^*$ Oracle capped",
            r"$S_K$",
            r"$\min(1/q_i,10)$",
            "Generally biased",
            r"$L_{(K)}$",
        ),
        r"\midrule",
        band(5, "Stochastic restoration"),
        row(
            r"\textbf{$C_5$ $\varepsilon$-wait}",
            r"$S_K\cup cD$",
            r"$1$ on $S_K$; $c/\varepsilon$ on $D$",
            "Conditionally unbiased",
            r"$L_{(K)}+c\Delta L$",
            highlight=True,
        ),
    ]

    return table(
        "estimator_taxonomy",
        "llllc",
        rows,
        (
            r"\textbf{Selection and correction rules.} "
            r"All guarantees assume a group-independent "
            r"baseline and fixed denominator $G$. "
            r"$S_K$ is the set of shortest responses, "
            r"$D$ its complement, and "
            r"$c\sim\mathrm{Bernoulli}(\varepsilon)$. "
            r"The notation $cD$ means $D$ when $c=1$ "
            r"and the empty set otherwise. "
            r"$q_i=q(L_i)$ is the true tie-aware "
            r"inclusion probability. Oracle HT requires "
            r"positivity wherever the contribution is nonzero. "
            r"$\Delta L=L_{(G)}-L_{(K)}$. "
            r"Waiting horizons are idealized decode-iteration "
            r"proxies, not measured runtime. Random-$K$ "
            r"does not implement early termination."
        ),
        colsep=4,
    )


# ============================================================
# Table 2: Experimental configuration
# ============================================================


def experimental_setup():

    gsm, arc = panels()

    rows = [
        row(
            r"\textbf{Parameter}",
            r"\textbf{GSM8K}",
            r"\textbf{ARC-Challenge}",
        ),
        r"\midrule",
        band(3, "Model and optimization"),
        row(
            "Model",
            r"\multicolumn{2}{c}{Qwen2.5-1.5B-Instruct}",
        ),
        row("Training objective", "Dr. GRPO", "Dr. GRPO"),
        row("Optimizer", "AdamW", "AdamW"),
        row(
            "Learning rate",
            r"$10^{-6}$",
            r"$10^{-6}$",
        ),
        row("Precision", "bf16", "bf16"),
        row("KL coefficient", "0", "0"),
        row(
            "Optimization steps",
            "150",
            "150",
        ),
        row("Prompts per step", "1", "1"),
        row(
            "Training seeds",
            "42, 43, 44",
            "42, 43, 44",
        ),
        r"\midrule",
        band(3, "Response generation"),
        row(r"Group size, $G$", "8", "8"),
        row(r"Retained size, $K$", "6", "6"),
        row(
            r"Constant baseline, $b$",
            "0.5",
            "0.5",
        ),
        row("Temperature", "1.0", "1.0"),
        row(r"Top-$p$", "0.95", "0.95"),
        row(r"Top-$k$", "Disabled", "Disabled"),
        row("Training repetition penalty", "1.0", "1.0"),
        row(
            "Generation cap (tokens)",
            "2,048",
            "2,048",
        ),
        row(
            r"$C_4$ weight cap",
            "10",
            "10",
        ),
        row(
            r"$C_4$ KM window (groups)",
            "20",
            "20",
        ),
        row(
            r"$C_5$ training $\varepsilon$",
            "0.5",
            "0.5",
        ),
        r"\midrule",
        band(3, "Frozen gradient panels"),
        row(
            "Prompts",
            gsm["prompts"],
            arc["prompts"],
        ),
        row(
            "Responses per prompt",
            gsm["samples_per_prompt"][0],
            arc["samples_per_prompt"][0],
        ),
        row(
            "Resampled groups per prompt",
            f"{gsm['resamples_per_prompt']:,}",
            f"{arc['resamples_per_prompt']:,}",
        ),
        row(
            "Gradient sketch dimension",
            f"{gsm['sketch_dim']:,}",
            f"{arc['sketch_dim']:,}",
        ),
        row(
            "Mean response length (tokens)",
            fmt(gsm["mean_length"], 1),
            fmt(arc["mean_length"], 1),
        ),
        row(
            r"Reward rate (\%)",
            fmt(100 * gsm["reward_rate"]),
            fmt(100 * arc["reward_rate"]),
        ),
        row(
            r"Truncation rate (\%)",
            fmt(100 * gsm["truncated_frac"], 3),
            fmt(100 * arc["truncated_frac"], 3),
        ),
        r"\midrule",
        band(3, "Held-out evaluation"),
        row("Test questions", "1,191", "1,172"),
        row("Decoding", "Greedy", "Greedy"),
        row("Evaluation repetition penalty", "1.1", "1.1"),
        row(
            "Question bootstrap resamples",
            "10,000",
            "10,000",
        ),
        row(
            "Training hardware",
            "H100 / A100",
            "H100 NVL",
        ),
    ]

    return table(
        "experimental_setup",
        "lcc",
        rows,
        (
            r"\textbf{Experimental configuration.} "
            r"Both datasets use the same model, training "
            r"hyperparameters and gradient-panel construction. "
            r"The panels use frozen-model LM-head gradients, "
            r"while training updates all parameters. "
            r"Evaluation uses the same decoding configuration "
            r"across all methods within each dataset."
        ),
        colsep=7,
    )


# ============================================================
# Table 3: Cross-dataset gradient-panel results
# ============================================================

PANEL_RULES = [
    (
        r"$C_0$ Full group",
        "C0 full, b=0.5",
    ),
    (
        r"$C_1$ Shortest-6",
        "C1 shortest-6, b=0.5",
    ),
    (
        r"$C_2$ Random-6",
        "C2 random-6, b=0.5",
    ),
    (
        r"$C_3^*$ Exact $q$",
        "C3* exact q, b=0.5",
    ),
    (
        r"$C_3$ Group ECDF",
        "C3 group ECDF, b=0.5",
    ),
    (
        r"$C_4^*$ Exact $q$, cap 10",
        "C4* exact q, cap 10, b=0.5",
    ),
    (
        r"$C_4$ KM, cap 10",
        "C4 KM (window 20 groups), cap 10, b=0.5",
    ),
    (
        r"$C_5$ ($\varepsilon=0.2$)",
        "C5 ε=0.2, group-conditional, b=0.5",
    ),
    (
        r"$C_5$ ($\varepsilon=0.5$)",
        "C5 ε=0.5, group-conditional, b=0.5",
    ),
]


def gradient_panel_results():

    data = panels()

    rows = [
        row(
            "",
            r"\multicolumn{4}{c}{\textbf{GSM8K}}",
            r"\multicolumn{4}{c}{\textbf{ARC-Challenge}}",
        ),
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        row(
            r"\textbf{Method}",
            "Bias",
            "Rescaled",
            "Shared",
            "Noise",
            "Bias",
            "Rescaled",
            "Shared",
            "Noise",
        ),
        r"\midrule",
        band(
            9,
            r"Qwen2.5-1.5B-Instruct "
            r"($b=0.5$, $G=8$, $K=6$)",
        ),
    ]

    for i, (label, key) in enumerate(PANEL_RULES):
        if i in (3, 7):
            rows.append(r"\midrule")

        cells = []

        for panel in data:
            d = panel["rules"][key]["decomposed"]

            cells.extend(
                [
                    estimate_se(
                        d["per_prompt"],
                        d["per_prompt_jk_se"],
                    ),
                    fmt(d["per_prompt_scale_matched"]),
                    fmt(d["common_bias"], 3),
                    fmt(np.sqrt(d["within_var"])),
                ]
            )

        rows.append(
            row(
                label,
                *cells,
                highlight=i >= 7,
            )
        )

    return table(
        "gradient_panel_results",
        "lcccccccc",
        rows,
        (
            r"\textbf{Bias and noise across datasets.} "
            r"All quantities are normalized by the RMS "
            r"per-prompt reference gradient norm. "
            r"Bias denotes per-prompt bias with jackknife "
            r"standard error; Rescaled denotes residual "
            r"bias after optimal scalar rescaling; "
            r"Shared denotes the estimated common bias "
            r"across prompts; Noise is the within-prompt "
            r"standard deviation of one group's estimator. "
            r"Values rounded to zero need not be exactly zero. "
            r"The highlighted rows identify $\varepsilon$-wait, "
            r"not statistically superior performance."
        ),
        colsep=3.5,
    )


# ============================================================
# Shared accuracy data
# ============================================================

ACCURACY_RULES = [
    (r"$C_0$ vs. pretrained", "C0", "full"),
    (r"$C_1$ Shortest-6", "C1", "shortest"),
    (r"$C_2$ Random-6", "C2", "random"),
    (r"$C_4$ Capped KM", "C4", "c4"),
    (r"$C_5$ $\varepsilon$-wait", "C5", "eps"),
]


def accuracy_data():

    gsm = load(METRICS / "seed_analysis.json")
    arc = load(METRICS / "arc_seed_analysis.json")

    records = []

    for label, method, key in ACCURACY_RULES:
        if method == "C0":
            gseed = [gsm["per_seed"][str(s)]["full"]["vs_pretrained_pp"] for s in SEEDS]

            gquestion = None
            akey = "C0_vs_pretrained"

        else:
            gd = gsm["pooled"][key]

            gseed = gd["per_seed_pp"]
            gquestion = gd["question_boot_ci95_pp"]

            akey = f"{method}_vs_C0"

        ad = arc["comparisons"][akey]

        aseed = ad["per_seed_pp"]
        aquestion = ad["question_ci95_pp"]

        records.append(
            {
                "label": label,
                "method": method,
                "gsm_seed": gseed,
                "gsm_mean": np.mean(gseed),
                "gsm_question": gquestion,
                "gsm_seed_ci": seed_ci(gseed),
                "arc_seed": aseed,
                "arc_mean": np.mean(aseed),
                "arc_question": aquestion,
                "arc_seed_ci": seed_ci(aseed),
            }
        )

    return gsm, arc, records


# ============================================================
# Table 4: Downstream accuracy
# ============================================================


def downstream_accuracy():

    _, _, records = accuracy_data()

    rows = [
        row(
            "",
            r"\multicolumn{3}{c}{\textbf{GSM8K}}",
            r"\multicolumn{3}{c}{\textbf{ARC-Challenge}}",
        ),
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        row(
            r"\textbf{Method}",
            r"$\Delta A$",
            "Question CI",
            "Seed CI",
            r"$\Delta A$",
            "Question CI",
            "Seed CI",
        ),
        r"\midrule",
        band(
            7,
            "Qwen2.5-1.5B-Instruct (150 optimization steps)",
        ),
    ]

    for d in records:
        method = d["method"]

        rows.append(
            row(
                d["label"],
                signed(d["gsm_mean"]),
                interval(d["gsm_question"]),
                interval(d["gsm_seed_ci"]),
                signed(d["arc_mean"]),
                interval(d["arc_question"]),
                interval(d["arc_seed_ci"]),
                highlight=method == "C5",
            )
        )

        if method == "C0":
            rows.append(r"\midrule")

    return table(
        "downstream_accuracy",
        "lcccccc",
        rows,
        (
            r"\textbf{Held-out accuracy differences.} "
            r"$\Delta A$ is measured in percentage points "
            r"relative to the full-group run of the same "
            r"seed and GPU type, except the first row, "
            r"which compares full-group training against "
            r"the pretrained model. Question intervals "
            r"are paired 95\% bootstrap intervals; seed "
            r"intervals are 95\% Student-$t$ intervals "
            r"over three seeds. The GSM8K full-group "
            r"comparison has no pooled question interval "
            r"because evaluation spans GPU types. "
            r"No tested drop or correction rule is reliably "
            r"distinguishable from full-group training "
            r"at this training horizon."
        ),
        colsep=4,
    )


# ============================================================
# Table 5: Repetition-penalty ablation
# ============================================================


def sampling_ablation():

    data = load(METRICS / "panel_sampler_comparison_p128.json")

    stats = data["stats"]

    metrics = [
        (
            "Mean length (tokens)",
            "mean_length",
            1,
            1,
        ),
        (
            r"Reward rate (\%)",
            "reward",
            100,
            2,
        ),
        (
            r"Truncation rate (\%)",
            "truncated",
            100,
            3,
        ),
        (
            "Longest quarter vs. rest (pp)",
            "quarter_gap",
            1,
            2,
        ),
        (
            "Longest-2 vs. shortest-6 (pp)",
            "long2_short6",
            1,
            2,
        ),
    ]

    rows = [
        row(
            r"\textbf{Metric}",
            r"\textbf{RP = 1.1}",
            r"\textbf{RP = 1.0}",
            r"$\boldsymbol{\Delta}$",
            r"\textbf{95\% CI}",
        ),
        r"\midrule",
        band(
            5,
            f"GSM8K: {data['prompts_in_common']} shared prompts",
        ),
    ]

    for label, key, scale, digits in metrics:
        d = stats[key]

        a = d["a"][0] * scale
        b = d["b"][0] * scale

        change, lo, hi = (v * scale for v in d["b_minus_a"])

        # Only color the reward-rate improvement.
        # Other quantities have no universal better direction.
        change_text = delta(change, digits) if key == "reward" else signed(change, digits)

        rows.append(
            row(
                label,
                fmt(a, digits),
                fmt(b, digits),
                change_text,
                interval([lo, hi], digits),
                highlight=key == "reward",
            )
        )

    return table(
        "sampling_ablation",
        "lcccc",
        rows,
        (
            r"\textbf{Effect of repetition penalty on sampling.} "
            r"The two frozen panels use the same 128 prompts "
            r"with 64 responses per prompt. "
            r"Differences are computed as RP=1.0 minus RP=1.1; "
            r"intervals are paired 95\% prompt-bootstrap "
            r"intervals. Changes in the reward and truncation "
            r"rates are reported in percentage points. "
            r"Removing the repetition penalty improves reward "
            r"and largely eliminates the observed reward gap "
            r"between short and long responses."
        ),
        colsep=5,
    )


# ============================================================
# Table 6: Per-seed accuracy and hardware reruns
# ============================================================


def per_seed_accuracy():

    gsm, arc, records = accuracy_data()

    rows = [
        row(
            "",
            r"\multicolumn{3}{c}{\textbf{GSM8K}}",
            r"\multicolumn{3}{c}{\textbf{ARC-Challenge}}",
        ),
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        row(
            r"\textbf{Method}",
            "42",
            "43",
            "44",
            "42",
            "43",
            "44",
        ),
        r"\midrule",
        band(7, r"Held-out accuracy (\%)"),
    ]

    for label, method, key in ACCURACY_RULES:
        gvalues = [gsm["per_seed"][str(s)][key]["accuracy"] * 100 for s in SEEDS]

        avalues = arc["accuracy"][method]["per_seed_percent"]

        if method == "C0":
            label = r"$C_0$ Full group"

        rows.append(
            row(
                label,
                *[fmt(v) for v in gvalues],
                *[fmt(v) for v in avalues],
                highlight=method == "C5",
            )
        )

    rows.extend(
        [
            r"\midrule",
            band(7, "Paired accuracy difference (pp)"),
        ]
    )

    for d in records:
        rows.append(
            row(
                d["label"],
                *[signed(v) for v in d["gsm_seed"]],
                *[signed(v) for v in d["arc_seed"]],
                highlight=d["method"] == "C5",
            )
        )

    rows.extend(
        [
            r"\midrule",
            band(
                7,
                "GSM8K seed-42 A100 reruns "
                r"(accuracy, \%)",
            ),
        ]
    )

    for label, method, key in ACCURACY_RULES:
        if key not in gsm["replicas_seed42"]:
            continue

        d = gsm["replicas_seed42"][key]

        if method == "C0":
            label = r"$C_0$ Full group"

        rows.append(
            row(
                label,
                fmt(100 * d["rcc_accuracy"]),
                "--",
                "--",
                "--",
                "--",
                "--",
                highlight=method == "C5",
            )
        )

    return table(
        "per_seed_accuracy",
        "lcccccc",
        rows,
        (
            r"\textbf{Per-seed evaluation results.} "
            r"Absolute accuracy and paired differences "
            r"are reported separately. GSM8K seed 42 "
            r"uses H100 for $C_0$--$C_2$ and $C_5$, "
            r"while $C_4$ uses A100; seeds 43 and 44 "
            r"use A100. The seed-42 difference for $C_4$ "
            r"is calculated against the A100 full-group "
            r"rerun shown in the final block, not the "
            r"H100 full-group result. ARC training uses "
            r"H100 throughout. The hardware reruns are "
            r"not included as independent training seeds."
        ),
        colsep=6,
    )


# ============================================================
# Standalone LaTeX rendering
# ============================================================


def has_tex_package(name):

    if shutil.which("kpsewhich") is None:
        return False

    result = subprocess.run(
        ["kpsewhich", name],
        capture_output=True,
        text=True,
    )

    return bool(result.stdout.strip())


def check_dependencies():

    commands = [
        "pdflatex",
        "pdftocairo",
        "kpsewhich",
    ]

    missing = [cmd for cmd in commands if shutil.which(cmd) is None]

    if missing:
        raise RuntimeError("Missing rendering commands: " + ", ".join(missing))

    packages = [
        "standalone.cls",
        "booktabs.sty",
        "multirow.sty",
        "xcolor.sty",
        "colortbl.sty",
    ]

    missing = [pkg for pkg in packages if not has_tex_package(pkg)]

    if missing:
        raise RuntimeError("Missing LaTeX packages: " + ", ".join(missing))

    style = ARTIFACTS / "table_style.tex"

    if not style.exists():
        raise FileNotFoundError(style)


def render(path):

    stem = path.stem

    # Times-compatible text and math.
    if has_tex_package("newtxtext.sty") and has_tex_package("newtxmath.sty"):
        fonts = r"\usepackage{newtxtext,newtxmath}"

    elif has_tex_package("mathptmx.sty"):
        fonts = r"\usepackage{mathptmx}"

    else:
        raise RuntimeError("Neither newtx nor mathptmx is installed.")

    wrapper = "\n".join(
        [
            r"\documentclass[border=3pt]{standalone}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{amsmath,amssymb}",
            fonts,
            r"\usepackage{booktabs,multirow}",
            r"\usepackage[table]{xcolor}",
            r"\input{table_style.tex}",
            r"\begin{document}",
            r"\input{body.tex}",
            r"\end{document}",
        ]
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        shutil.copy2(
            ARTIFACTS / "table_style.tex",
            tmp / "table_style.tex",
        )

        shutil.copy2(path, tmp / "body.tex")

        (tmp / "standalone.tex").write_text(wrapper)

        result = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "standalone.tex",
            ],
            cwd=tmp,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            log = OUT / f"{stem}.log"

            log.write_text(result.stdout + "\n" + result.stderr)

            raise RuntimeError(f"LaTeX compilation failed. See {log}")

        pdf = OUT / f"{stem}.pdf"

        shutil.copy2(
            tmp / "standalone.pdf",
            pdf,
        )

    # PNG: raster preview at 300 DPI.
    subprocess.run(
        [
            "pdftocairo",
            "-png",
            "-r",
            "300",
            "-singlefile",
            str(pdf),
            str(OUT / stem),
        ],
        check=True,
    )

    # SVG: vector conversion from the same PDF.
    subprocess.run(
        [
            "pdftocairo",
            "-svg",
            str(pdf),
            str(OUT / f"{stem}.svg"),
        ],
        check=True,
    )

    print(f"Rendered: {stem}.pdf / .png / .svg")


# ============================================================
# Documentation
# ============================================================


def documentation():

    lines = [
        "# Research Tables",
        "",
        "Generated from committed experimental summaries.",
        "",
    ]

    latex = [
        "% Generated manuscript captions.",
        "",
    ]

    for stem, caption in CAPTIONS.items():
        lines.extend(
            [
                f"## {stem}",
                "",
                f"![{stem}]({stem}.png)",
                "",
                f"Source: `{stem}.tex`",
                "",
            ]
        )

        latex.extend(
            [
                f"% {stem}.tex",
                rf"\caption{{{caption}}}",
                "",
            ]
        )

    (OUT / "TABLES.md").write_text("\n".join(lines))

    (OUT / "TABLE_CAPTIONS.tex").write_text("\n".join(latex))


# ============================================================
# Entry point
# ============================================================


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Generate LaTeX sources without rendering.",
    )

    args = parser.parse_args()

    generators = [
        estimator_taxonomy,
        experimental_setup,
        gradient_panel_results,
        downstream_accuracy,
        sampling_ablation,
        per_seed_accuracy,
    ]

    paths = [fn() for fn in generators]

    documentation()

    if not args.no_render:
        check_dependencies()

        for path in paths:
            render(path)

    print()
    print(f"Generated {len(paths)} tables.")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()

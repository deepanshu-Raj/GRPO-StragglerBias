
# Frozen-Policy Gradient Panels

## Objective

Measure estimator bias and variance independently of finite-horizon training outcomes.

For each prompt, a fixed population of sampled responses is generated from a frozen pretrained policy. Groups are resampled with replacement from this population, enabling direct comparison of expected gradient estimates.

## Primary configuration

| Parameter | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Datasets | GSM8K, ARC-Challenge |
| Prompts | 128 per dataset |
| Responses per prompt | 64 |
| Group size | 8 |
| Retained group size | 6 |
| Maximum new tokens | 2048 |
| Temperature | 1.0 |
| Top-p | 0.95 |
| Repetition penalty | 1.0 |
| Score sketch dimension | 8192 |
| Resampled groups per prompt | 20000 |
| Baseline | 0.5 |

The analysis additionally evaluates alternative baselines, oracle inclusion probabilities, capped importance weights, and group-conditional epsilon-wait.

## Generation

Run from the repository root with the pinned model cached locally and the corresponding datasets prepared under `data/`.

### GSM8K

```bash
python analysis/panel/generate_panel.py \
    --prompts 128 --samples 64 --chunk 64 \
    --max-new-tokens 2048 \
    --temperature 1.0 --top-p 0.95 \
    --repetition-penalty 1.0 \
    --out data/panel/qwen1.5b_p128_s64_rp1
```

### ARC-Challenge

```bash
python analysis/panel/generate_arc_panel.py \
    --prompts 128 --samples 64 --chunk 64 \
    --max-new-tokens 2048 \
    --temperature 1.0 --top-p 0.95 \
    --repetition-penalty 1.0 \
    --out data/panel/arc_qwen1.5b_p128_s64_rp1
```

## Verification and analysis

```bash
python analysis/panel/verify_sketch.py \
    data/panel/qwen1.5b_p128_s64_rp1

python analysis/panel/analyze_panel.py \
    data/panel/qwen1.5b_p128_s64_rp1

python analysis/panel/analyze_panel.py \
    data/panel/arc_qwen1.5b_p128_s64_rp1
```

The analysis produces per-prompt bias, residual bias after global rescaling, shared bias, within-prompt noise, and projected accumulated gradient error.

## Outputs

- `data/panel/`: sampled responses, metadata and score sketches.
- `results/metrics/gradient_panel_*/`: numerical summaries.
- `analysis/panel/PANEL_RESULTS_*.md`: analysis reports.
- `artifacts/figures/`: publication figures.

Raw score sketches are not versioned. The committed summaries support publication artifact generation without repeating GPU experiments.

## Scope

The panel estimates bias relative to finite empirical response populations using centered, sketched LM-head scores. It does not measure full-parameter directional bias throughout training.

The earlier GSM8K panels generated with repetition penalty 1.1 are retained as sampling-ablation controls.

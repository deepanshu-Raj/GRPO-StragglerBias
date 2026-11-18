# GRPO-StragglerBias — Experimental Setup & Log

This document tracks the computational environment, reproducibility settings, experimental milestones, and execution instructions.

## 1. Environment

Validated on November 15, 2026.

| Component | Configuration |
|---|---|
| Cluster | UChicago Cronus |
| GPU | NVIDIA L40S / H100 |
| Python | 3.12.12 |
| PyTorch | 2.9.1 + CUDA 12.8 |
| TRL | 1.17.1 |
| Transformers | 5.22.2 |
| Dependencies | `env/requirements-lock.txt` |

### Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r env/requirements-lock.txt
python -m pip check
```

### Persistent artifact storage

All Hugging Face artifacts are cached within this repository.

```bash
source env/cluster.sh
```

The script sets `HF_HOME` to `<repo>/.cache/huggingface`.

| Artifact | Identifier / Location |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Dataset | `openai/gsm8k`, `main` |
| Dataset location | `data/gsm8k_main/` |
| Dataset size | 7,473 train / 1,319 test |

Model and dataset files are excluded from version control.

## 2. Cluster Execution

Interactive L40S allocation:

```bash
srun --partition=l40s --qos=gpu \
  --gres=gpu:l40s:1 \
  --cpus-per-task=8 \
  --mem=32G \
  --time=02:00:00 \
  --pty bash
```

GPU experiments use interactive Slurm sessions managed through `tmux`, with persistent logs under `logs/srun/`.

## 3. Experimental Configuration

Initial research configuration:

| Parameter | Value |
|---|---|
| Training objective | Dr. GRPO |
| Group size (G) | 8 |
| Retained completions (K) | 6 |
| Completion cap | 1,024 tokens |
| Reward scaling | None |
| Initial training | 100–150 steps, one seed |

Experimental conditions: C0 (full group), C1 (shortest-K), C2 (random-K), and C3 (oracle correction, definition pending).

## 4. Milestone Log

**S1 — Environment and estimator validation: PASS**

- CUDA/PyTorch environment validated on L40S.
- TRL advantage and loss implementations inspected.
- Completion-selection and advantage-estimation primitives implemented.
- Dr. GRPO loss and autograd tests completed.
- Verification: **10/10 unit tests passed**.

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

**S2.1 — Model and dataset smoke test: PASS**

- Qwen2.5-0.5B-Instruct loaded successfully.
- Model parameters: 494,032,768.
- GPU peak allocated memory: 1.01 GB.
- Inference successful with 128-token smoke-test cap.
- Model and GSM8K dataset stored on persistent storage.

```bash
python scripts/smoke_model_data.py
```

## S2.3 — Generation Pilot (2026-11-15)

- Model: Qwen2.5-0.5B-Instruct (pinned revision).
- Dataset: GSM8K train, 40 prompts × 8 completions.
- Decoding: temperature=1.0, top_p=1.0, top_k=0.
- Maximum completion length: 2048 tokens.
- Reward: numeric exact match using final #### or boxed answer.
- Tests: 18/18 passing.

### Results
- Correctness: 33/320 (10.31%).
- Parseable answers: 47.81%.
- Informative groups: 20/40 (50%).
- Median length: 275.5 tokens.
- P90 length: 1372.7 tokens.
- Truncation at 2048: 7.19%.

### Findings
- Strict #### parsing substantially undercounted correct answers.
- The expanded reward parser improved coverage, but remains heuristic.
- Some generations were incoherent or excessively long.
- The earlier P0/P1 pilot comparison was not paired due to
  sampling differences.

### Next
Compare Qwen2.5-0.5B and 1.5B under matched prompts and
sampling settings (temperature=0.8), then benchmark training
memory and throughput before choosing the C0 model.


## Pilot Model Selection and Straggler Diagnostics

**Date:** November 15, 2026 (America/Chicago)
**Status:** Completed
**Decision:** Qwen2.5-1.5B-Instruct, temperature 1.0

### Objective

Identify a model and decoding configuration suitable for studying
length-dependent straggler dropping in Group Relative Policy
Optimization (GRPO).

We require:
- Mixed correct and incorrect trajectories within prompt groups.
- Meaningful variation in trajectory length.
- A measurable association between reward and completion length.
- Feasible generation and training costs.

### Experimental preparation

1. Downloaded GSM8K and pinned Qwen2.5 model revisions.
2. Tested initial prompts and identified answer-format failures,
   short-answer collapse, and occasional generation loops.
3. Adopted P2: arithmetic reasoning instructions, a synthetic worked
   example, and a requested final numerical answer.
4. Improved deterministic reward extraction to accept explicit markers,
   LaTeX answers, terminal equations, and unambiguous concluding prose.
5. Validated reward extraction using regression tests and an offline
   80-completion probe. Correctly credited answers increased from
   31/80 to 48/80; extraction coverage reached 76/80.
6. Ran four matched generation pilots.
7. Compared full-group rewards against shortest-6 selection.

### Experimental configuration

| Parameter | Configuration |
|---|---|
| Dataset | GSM8K train |
| Prompts | 40 matched questions |
| Sampling seed | 42 |
| Group size | 8 completions |
| Models | Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct |
| Temperatures | 0.8, 1.0 |
| Top-p | 0.95 |
| Top-k | 0 (disabled) |
| Maximum output tokens | 2048 |
| Prompt | P2 |
| Reward | Binary final-answer correctness |
| GPU | NVIDIA L40S |
| Total completions | 1280 |

Model revisions:

- 0.5B: `7ae557604adf67be50417f59c2c2f167def9a775`
- 1.5B: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

### Pilot results

| Model | T | Full % | Short6 % | Long2 % | Bias (pp) | Info6 % |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 1.0 | 20.9 | 23.8 | 12.5 | +2.8 | 60.0 |
| 0.5B | 0.8 | 33.4 | 32.9 | 35.0 | -0.5 | 65.0 |
| 1.5B | 1.0 | 54.7 | 58.3 | 43.8 | +3.6 | 72.5 |
| 1.5B | 0.8 | 63.7 | 68.3 | 50.0 | +4.6 | 62.5 |

Within-prompt reward-length association:

| Model | T | Short6 - Long2 (pp) | 95% bootstrap CI | Mean lengths (Short6 / Long2) |
|---|---:|---:|---|---:|
| 0.5B | 1.0 | +11.2 | [+1.2, +20.8] | 149.3 / 477.2 |
| 0.5B | 0.8 | -2.1 | [-12.1, +7.1] | 143.0 / 277.7 |
| 1.5B | 1.0 | +14.6 | [+4.2, +24.6] | 133.4 / 317.5 |
| 1.5B | 0.8 | +18.3 | [+7.5, +29.2] | 123.0 / 209.7 |

Each configuration contains 40 prompt groups with eight completions
per group. Short6 consists of the six shortest completions within
each group; Long2 consists of the discarded two. Equal lengths are
resolved using completion index.

Confidence intervals use 5000 prompt-level bootstrap resamples
(seed 42), preserving the grouped experimental structure.

### Metric interpretation

- **Full %:** mean reward across all eight completions.
- **Short6 %:** mean reward among the six shortest completions.
- **Long2 %:** mean reward among the two longest completions.
- **Bias (pp):** Short6 minus Full, in percentage points.
- **Short6 - Long2:** paired within-prompt reward difference.
- **Info6 %:** percentage of retained groups containing both
  successful and unsuccessful completions.
- **Mean length:** generated output tokens, excluding prompt tokens.

A positive selection bias indicates that shortest-6 selection
overstates the average reward observed across all eight rollouts.

With six retained and two discarded trajectories:

    Short6 - Full = (Short6 - Long2) / 4

This identity applies to group-averaged reward differences.

### Model selection

**Selected: Qwen2.5-1.5B-Instruct, T=1.0, top-p=0.95.**

Reasons:

1. The highest informative-group retention among the 1.5B settings:
   72.5% after shortest-6 selection.
2. A balanced reward rate of 54.7%, supporting reward variation.
3. A substantial completion-length tail (P99 approximately 1542
   tokens), compared with approximately 455 at T=0.8.
4. Short6 exceeds Long2 by 14.6 percentage points, with a 95%
   bootstrap CI of [+4.2, +24.6] pp.

Although T=0.8 exhibits a larger observed reward-selection effect,
T=1.0 provides a preferable balance of reward diversity and
trajectory-length variability for the proposed study.

### Scope and limitations

These results demonstrate a reward-length association and a shift
in observed mean reward under shortest-6 selection.

They do NOT yet establish:
- Bias in the GRPO gradient estimator.
- A causal effect of length on correctness.
- Harm to downstream policy learning.
- Equivalent effects under actual asynchronous rollout scheduling.

Generated-token length is a proxy for straggler behavior; individual
rollout latency was not independently measured.

The pilot uses only 40 matched questions. The results are exploratory.

### Artifacts and reproducibility

Raw outputs:
`results/metrics/pilot_qwen2.5-*/`

Per-configuration generation logs:
`logs/srun/pilot_qwen2.5-*.log`

Comparison report and metric glossary:
`logs/srun/pilot_comparison.log`

Comparison implementation:
`scripts/compare_pilot_stragglers.py`

Generation implementation:
`scripts/pilot_generation.py`

Reward implementation:
`src/grpo_straggler_bias/rewards.py`

### Next stage

Freeze the chosen model, decoding configuration, and reward parser.

Implement and compare:

- C0: Full-group GRPO (all eight rollouts).
- C1: Shortest-6 straggler dropping.
- C2: Random-6 dropping control.
- C3: Bias-correction method, subject to estimator design.

Deterministic shortest-6 selection excludes some trajectories with
zero selection probability, so ordinary inverse-probability weighting
alone cannot generally recover the full-group estimator.

Subsequent experiments must separately evaluate gradient-estimator
differences, training outcomes, and computational savings.

## Full-Group GRPO Baseline — November 17, 2026

**Status:** Completed and evaluated.

### Configuration
- Model: Qwen2.5-1.5B-Instruct (pinned revision)
- Dataset: GSM8K train; held-out evaluation on GSM8K test
- Training: Full-parameter fine-tuning, Dr. GRPO
- Group size: 8, no dropping
- Temperature: 1.0; top-p: 0.95
- Learning rate: 1e-6
- Optimizer steps: 150; seed: 42
- Hardware: 1x NVIDIA H100

### Training
- Runtime: 505.05 seconds (8m 25s)
- Throughput: 0.297 optimizer steps/second
- Peak allocated GPU memory: 12.97 GB
- Peak reserved GPU memory: 14.02 GB
- Checkpoints: every 50 steps, last 2 retained

### Held-Out Evaluation
Identical 128 GSM8K test questions; greedy decoding.

| Metric | Pretrained | Trained |
|---|---:|---:|
| Correct | 79/128 | 78/128 |
| Accuracy | 61.72% | 60.94% |
| Mean completion tokens | 131.77 | 136.75 |

Accuracy changed by -0.78 percentage points (one example).
The difference is too small to establish a generalization effect.

### Training Method Benchmark
10 steps on the same H100:
- LoRA: 60.4 seconds
- Full fine-tuning: 32.7 seconds

Full fine-tuning was 1.85x faster in this short benchmark.
No general performance conclusion is drawn from this alone.

### Interpretation
The full-group reference training pipeline was successfully
validated. These results do not yet establish selection-induced
gradient bias or downstream performance differences.

Next: shortest-6 selection, random-6 control, and corrections.


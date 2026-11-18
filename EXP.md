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

Deterministic shortest-6 selection assigns zero conditional inclusion probability to discarded responses in a realized group. However, marginal inclusion probabilities across sampled groups can remain positive. Correctly specified inverse-probability weighting can recover a population gradient under positivity and suitable baseline assumptions, although it cannot reconstruct the full-group gradient of an individual realized group.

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

## Shortest-6 vs. Random-6: Training and Gradient Analysis

**Date:** November 18, 2026  
**Status:** C0/C1/C2 completed; matched-gradient diagnostic completed.

### 1. Experimental Setup

Three independent full-parameter GRPO training runs were performed from the same pinned Qwen2.5-1.5B-Instruct checkpoint.

- **C0:** Full-group GRPO (G=8).
- **C1:** Shortest-6 (retain six shortest completions).
- **C2:** Random-6 (uniformly retain six completions).
- Dataset: GSM8K train; 150 optimizer steps; seed 42.
- Configuration: Dr. GRPO, temperature 1.0, top-p 0.95, learning rate 1e-6, maximum completion length 2048.
- Hardware: NVIDIA H100; full-parameter fine-tuning.
- All conditions generate eight completions per prompt. Dropped completions receive zero advantage while the loss retains the constant G=8 normalization.

Thus, these experiments isolate selection effects; they do not implement actual early-stopped generation or demonstrate computational savings.

### 2. Training and Held-Out Evaluation

| Metric | Full-group | Shortest-6 | Random-6 |
|---|---:|---:|---:|
| Training steps | 150 | 150 | 150 |
| Runtime (s) | 505.05 | 517.11 | 506.62 |
| Mean reward, all completions | 61.92% | 60.25% | 61.42% |
| Mean reward, retained | 61.92% | 59.56% | 61.33% |
| Mean reward, discarded | — | 62.33% | 61.67% |
| Informative groups | 70.67% | 59.33% | 64.00% |
| Mean retained length (tokens) | 113.61 | 102.42 | 114.12 |
| GSM8K correct / 128 | 78 | 77 | **86** |
| GSM8K accuracy | 60.94% | 60.16% | **67.19%** |

The pretrained checkpoint achieved 79/128 (61.72%) on the same test subset. Evaluation used greedy decoding.

**Observations:**

1. Random-6 achieved 67.19% accuracy, exceeding Full-group by 6.25 percentage points and Shortest-6 by 7.03 percentage points.
2. Shortest-6 retained the fewest informative groups (59.33%) and preferentially retained shorter completions.
3. Shortest-6 discarded responses with slightly higher mean correctness than its retained responses in its own training trajectory.
4. Training runtime was comparable across conditions, consistent with generating all eight responses before applying selection.

These comparisons are exploratory: one training seed and 128 held-out questions are insufficient to establish statistically reliable downstream performance differences. Moreover, policies diverge during training, so differences between independently trained runs cannot be attributed solely to selection.

### 3. Matched-Rollout Selection Analysis

Selection rules were reapplied to the same 150 groups recorded during Full-group training.

| Metric | Full-group | Shortest-6 | Random-6 (expected) |
|---|---:|---:|---:|
| Mean selected reward | 61.92% | 61.89% | 61.92% |
| Informative-group rate | 70.67% | 59.33% | 63.07% |
| Informative groups | 106 | 89 | ~95 |

The Random-6 informative rate is the exact expectation over uniformly sampled size-six subsets, conditional on each observed group's rewards.

**Findings:**

- Shortest-6 changed mean observed reward by only **−0.03 percentage points**.
- Nevertheless, it eliminated the nonzero-advantage learning signal from **17 of 106 informative groups**.
- Random-6 also loses information due to retaining fewer responses. The matched analysis suggests an additional loss under length-based selection, though its magnitude needs uncertainty quantification.

Therefore, mean reward shift alone is an inadequate measure of GRPO gradient distortion.

### 4. Matched-Rollout Gradient Discrepancy

A separate frozen-model diagnostic used the original Qwen2.5-1.5B pilot: 40 prompts × 8 completions (320 responses).

For each group, the Full-group, Shortest-6, and Random-6 policy-gradient estimators were compared using identical saved responses and the same pretrained model.

Gradients were computed in the `lm_head.weight` parameter subspace using the Dr. GRPO surrogate derivative at policy ratio 1.

| Metric vs. Full-group | Shortest-6 | Random-6 (seed 42) |
|---|---:|---:|
| Aggregate gradient cosine | **0.5611** | 0.8820 |
| Relative gradient error | 83.09% | 49.09% |
| Scale-matched error | 82.78% | 47.13% |
| Gradient norm ratio | 0.4893 | 0.7447 |
| Mean defined per-group cosine | 0.7578 | 0.8670 |

**Random-mask sensitivity:** Ten additional Random-6 mask seeds (43–52) produced:

| Statistic | Gradient cosine |
|---|---:|
| Mean | **0.914** |
| Minimum | 0.877 |
| Maximum | 0.951 |
| Shortest-6 reference | **0.561** |

Every tested Random-6 mask was more aligned with the Full-group gradient than Shortest-6.

The substantial difference in cosine similarity indicates a change in gradient direction, not merely magnitude. On these fixed rollouts, length-dependent selection introduced substantially greater directional discrepancy than random dropping.

**Limitations:**

- This is finite-sample gradient discrepancy, not an estimate of population gradient bias.
- Only the LM-head parameter subspace was analyzed.
- The diagnostic used retokenized saved text rather than original sampled token IDs; 19 length mismatches occurred among 248 scored completions.
- Only 40 rollout groups were available. Ten random masks reuse these same groups and are not independent rollout datasets.
- The aggregate cosine comparison is descriptive; no formal confidence interval or hypothesis test was computed.

### 5. Interpretation and Next Steps

The experiments provide converging preliminary evidence that shortest-K selection can remove useful gradient information and substantially change the direction of GRPO updates.

The central result is that **near-zero mean reward shift can coexist with large gradient-estimator discrepancy**.

This motivates testing C3 importance-weighted correction against the Full-group gradient reference, explicitly measuring gradient alignment, relative error, weight variance, and effective sample size.

For correction, distinguish two inclusion probabilities:

- **Conditional on a fixed realized group:** deterministic Shortest-6 assigns inclusion indicators of zero or one.
- **Marginal over newly sampled groups:** a completion with length \(L\) may have positive inclusion probability \(q(L)\), depending on the response-length distribution and tie-breaking rule.

Horvitz–Thompson weighting can recover a population gradient under correct marginal inclusion probabilities, positivity, and appropriate baseline assumptions. It cannot reconstruct the missing contributions of one fixed realized group exactly. Estimated probabilities, group-dependent baselines, and extreme weights can introduce bias or substantial variance.

## Offline Bias-Correction Diagnostics — November 18, 2026

**Status:** Completed. This section compares methods using matched frozen-model rollouts, not online training or observed runtime improvements.

### Design

- Model: pinned Qwen2.5-1.5B-Instruct, temperature 1.0; 40 pilot prompt groups of 8 completions.
- The first 20 groups calibrate length-distribution estimates; the last 20 groups (160 completions) are used for matched-gradient evaluation.
- All comparisons use a **constant baseline of 0.5** and a fixed Dr. GRPO normalization by `G=8`; the reference is the full-group gradient under this same baseline.
- Gradients are measured only in `lm_head.weight` at the frozen pretrained model; decoded completions were retokenized (11 length mismatches among 160 scored completions).
- Uncensored pooled importance weighting estimates inclusion probabilities from all eight lengths in the calibration groups. Censored Kaplan–Meier uses only the shortest-six observed lengths and treats the other two as right-censored at the sixth-shortest length.
- Both length estimators pool across prompts using a group-specific length normalization; neither provides the true prompt-conditional inclusion probability.

### Matched gradient alignment

Numbers below come from the **single censored-vs-uncensored comparison run**, so rows share the same full-group reference and selection masks.

| Method | Gradient cosine ↑ | Relative error ↓ | Scale-matched error ↓ | Norm ratio |
|---|---:|---:|---:|---:|
| Shortest-6, unweighted | 0.8374 | 61.07% | 54.66% | 0.5650 |
| Random-6, unweighted | 0.9238 | 44.21% | 38.29% | 0.7028 |
| Uncensored pooled HT | 0.8212 | 60.29% | 57.06% | 1.0158 |
| Censored Kaplan–Meier HT | 0.8450 | 53.63% | 53.48% | 0.8057 |

Diagnostics: uncensored pooled HT had maximum uncapped weight **3.7595**, mean per-group effective sample size **5.747/6**; censored KM HT had maximum uncapped weight **2.3749**, mean ESS **5.857/6**. With a cap of 10, **no weights were capped**, and the capped/uncapped estimates were identical. The inclusion-probability floor (0.001) was never activated for retained responses.

The earlier separate pooled-HT diagnostic gave essentially the same directional result (cosine 0.8213). Censored KM improved alignment slightly over unweighted Shortest-6 (0.8450 versus 0.8374), while uncensored weighting reduced it. Neither method matched Random-6's alignment on these groups. This is a finite-sample result; correct marginal HT weights can be unbiased in expectation even when a single realized estimate is poorly aligned.

### Occasional full-group waiting: sensitivity sweep

With probability `ε`, retain all eight responses; otherwise retain the shortest six. Conditional on a **fixed fully generated group**, the two longest responses are selected with probability `ε` and assigned weight `1/ε`; the six shortest always have weight 1. This yields the fixed-group full-gradient estimator in expectation over wait coins under the constant baseline.

| Wait probability ε | Mean cosine ↑ | Mean relative error ↓ | Exact conditional RMS relative error ↓ | Maximum weight | Expected retained / 8 |
|---|---:|---:|---:|---:|---:|
| 0.2 | 0.7442 | 88.41% | 96.23% | 5.0 | 6.4 |
| 0.5 | 0.8966 | 51.10% | 48.11% | 2.0 | 7.0 |
| 0.8 | 0.9762 | 23.00% | 24.06% | 1.25 | 7.6 |

Cosines and realized relative errors are means over **10 independent wait-seed realizations**, all on the same 20 evaluation groups. The exact RMS error enumerates the wait-decision variance analytically and does not depend on the sampled wait seeds. Results use independent **per-group** wait coins; a single shared coin across multi-prompt training steps would have different covariance. Greater waiting improves alignment but diminishes possible straggler-dropping savings. No actual generation-time savings were measured because all eight responses were generated in every offline condition.

### Interpretation and artifacts

Selection-induced gradient discrepancies are detectable, but the effectiveness of importance-weight corrections depends on estimated inclusion probabilities and variance. A cap of 10 does not change the observed results here because no weights reach that threshold. These diagnostics are **not** population-bias estimates, full-model gradients, or standard group-mean-baseline GRPO training comparisons.

Reproducibility files:
- `scripts/compare_pooled_importance_gradients.py`
- `scripts/compare_censored_length_gradients.py`
- `scripts/compare_occasional_full_group_gradients.py`
- `results/metrics/pooled_uncensored_ht_qwen2.5-1.5b_t1.0_seed42_lm_head/`
- `results/metrics/censored_length_km_qwen2.5-1.5b_t1.0_seed42_lm_head/`
- `results/metrics/occasional_full_group_eps{0.2,0.5,0.8}_qwen2.5-1.5b_t1.0_seed42_lm_head/`

## Confirmatory Online Training Evaluation — November 18, 2026

**Status:** Completed.

Four GRPO conditions were independently trained for 150 optimizer steps from the same pinned Qwen2.5-1.5B-Instruct checkpoint, using a constant reward baseline of 0.5, G=8, K=6, and seed 42.

The occasional-full-group condition used a configured wait probability of ε=0.5. Full-group waiting occurred in 60/150 groups (40% observed).

### Confirmatory GSM8K Evaluation

We evaluated the pretrained model and all four trained policies on the same 1,191 previously unused GSM8K test questions. These examples excluded the original 128-question exploratory subset using the same seeded dataset permutation. Evaluation used greedy decoding.

| Condition | Correct / 1191 | Accuracy |
|---|---:|---:|
| Pretrained | 715 | 60.03% |
| Full-group | 736 | **61.80%** |
| Shortest-6 | 731 | 61.38% |
| Random-6 | 727 | 61.04% |
| Occasional Full-group (ε=0.5) | 730 | 61.29% |

### Paired Statistical Analysis

Paired bootstrap confidence intervals were calculated over evaluation questions using 10,000 resamples, seed 42.

| Comparison | Difference (pp) | 95% CI (pp) |
|---|---:|---|
| Pretrained − Full-group | −1.763 | [−3.359, −0.168] |
| Shortest-6 − Full-group | −0.420 | [−2.015, +1.259] |
| Random-6 − Full-group | −0.756 | [−2.351, +0.840] |
| Occasional Full-group − Full-group | −0.504 | [−2.183, +1.092] |
| Occasional Full-group − Shortest-6 | −0.084 | [−1.763, +1.595] |

Full-group outperformed the pretrained checkpoint on this evaluation subset, with a paired confidence interval excluding zero.

No selection condition exhibited a distinguishable accuracy difference from Full-group at the 95% paired-bootstrap level. Occasional Full-group did not demonstrate an improvement over Shortest-6.

The apparent Random-6 advantage observed on the exploratory 128-question subset did not persist in the larger confirmatory evaluation.

### Experimental Conclusions

1. Shortest-K selection can remove informative responses and substantially alter finite-sample GRPO gradient direction.
2. Random dropping produced better gradient alignment than deterministic shortest-K selection on matched offline rollouts.
3. Pooled importance weighting did not reliably restore gradient alignment. Censored Kaplan–Meier estimation provided a modest improvement.
4. Occasional full-group waiting provides exact conditional gradient recovery in expectation for a fixed group under the constant-baseline estimator, but introduces finite-sample variance.
5. None of the selection or correction methods demonstrated a reliable downstream accuracy advantage after 150 optimizer steps.

**Limitations:** One model, one training seed, a limited training horizon, and LM-head-only offline gradient diagnostics. Bootstrap intervals account for evaluation-question variation, not training-seed variation. All online conditions generated eight responses before selection; therefore no actual generation-time or straggler-latency savings were demonstrated.

**Overall conclusion:** Substantial finite-sample gradient-estimator distortion can coexist with small, statistically unresolved downstream accuracy differences. Correcting selection effects involves an important bias–variance tradeoff, and gradient alignment alone does not guarantee improved policy performance.

### Reproducing the confirmatory paired confidence intervals

The paired question-level comparison above is independently reproducible from committed predictions (no GPU):

```bash
python scripts/analyze_gsm8k_paired_bootstrap.py --check-existing
```

This reconstructs the same five paired comparisons from `results/metrics/gsm8k_confirmatory_*_completions.jsonl`, aligning rows by `dataset_idx` and using 10,000 paired question-level bootstrap resamples (seed 42, batches of 500). The script verifies the existing committed JSON without overwriting it. Intervals describe variation across test questions for the **fixed trained checkpoints**, not uncertainty across independent training seeds.

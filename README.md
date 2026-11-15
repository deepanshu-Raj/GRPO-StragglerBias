# GRPO-StragglerBias

**Don't Wait for the Slowest, Don't Trust the Fastest: Correcting Straggler-Dropping Bias in LLM Reinforcement Learning**

Research project for CMSC 35428 / DATA 35428 — Large-Scale Machine Learning in Practice, University of Chicago.

## Research Objective

Study whether dropping slow LLM rollouts during Group Relative Policy Optimization (GRPO) introduces systematic gradient bias, and whether importance-based corrections can reduce that bias while preserving rollout-time savings.

The central concern is that rollout completion time is correlated with response length, which may itself correlate with reward and gradient contribution.

## Hypotheses

- **H1 — Selection Bias:** Keeping the fastest K of G rollouts changes the expected policy-gradient update relative to full-group training. The direction depends on the relationship between response length and reward.
- **H2 — Bias–Variance Tradeoff:** Inverse-probability weighting can reduce selection bias, but rare retained trajectories can receive large weights, increasing update variance.
- **H3 — Systems Tradeoff:** Batch-level time savings are smaller than single-prompt estimates suggest. We will quantify the accuracy, bias, variance, and estimated runtime tradeoff.
- **H4 — Policy Staleness (Extension):** Under asynchronous or delayed-policy rollouts, selection correction may interact with policy staleness and amplify update variance.

## Experimental Setup

Initial model: Qwen2.5-0.5B-Instruct  
Dataset: GSM8K  
Algorithm: GRPO  
Rollouts per prompt: G = 8  
Retained rollouts: K = 6  
Maximum response length: 1,024 tokens

### Experimental Conditions

| ID | Condition | Purpose |
|---|---|---|
| C0 | Full-group GRPO | Reference |
| C1 | Fastest K rollouts | Selection bias |
| C2 | Random K rollouts | Matched sample-size control |
| C3 | Oracle-informed reweighting | Correction diagnostic |
| C4 | Estimated, capped weighting | Practical correction |
| C5 | Occasional full-group collection | Variance control |

**Presentation scope:** C0–C2 and one correction, initially one seed, with additional seeds or steps based on pilot results.

The remaining conditions are reserved for subsequent experiments.

## Research Checkpoints

### P0 — Theory & Experimental Contract
- [ ] Understand GRPO's objective and gradient estimator.
- [ ] Validate selection-bias and importance-weighting derivations.
- [ ] Define consistent gradient normalization and baseline treatment.
- [ ] Freeze hypotheses, metrics, and experimental controls.

### P1 — Baseline & Instrumentation
- [ ] Set up the Python and GPU environment.
- [ ] Reproduce baseline GRPO training on GSM8K.
- [ ] Log completion order, token lengths, rewards, and timings.
- [ ] Benchmark a short pilot to estimate GPU requirements.

### P2 — Selection & Correction
- [ ] Implement fastest-K selection.
- [ ] Implement random-K control.
- [ ] Implement the first bias-correction method.
- [ ] Validate selection and estimator behavior using shared rollout samples.

### P3 — Controlled Experiments
- [ ] Run the reduced training comparison.
- [ ] Measure response-length and reward relationships.
- [ ] Compare update bias and variance.
- [ ] Evaluate correctness, length dynamics, and simulated batch latency.
- [ ] Repeat key conditions if compute permits.

### P4 — Analysis & Presentation
- [ ] Generate comparison figures.
- [ ] Summarize evidence for each hypothesis.
- [ ] Document limitations and negative findings.
- [ ] Prepare December 2 poster/presentation.
- [ ] Expand experiments for the December 6 final report.

## Evaluation

Primary measurements:
1. Gradient-update discrepancy against the full-group reference.
2. Update variance and importance-weight behavior.
3. GSM8K accuracy.
4. Response-length distributions and truncation.
5. Counterfactual batch-level rollout time.

Actual end-to-end training speedups are not claimed when all rollouts are generated before applying selection.

## Compute & Reproducibility

Target hardware: NVIDIA H100 and L40S GPUs.

Initial provisional budget: 15–30 H100-equivalent GPU-hours, to be recalibrated after the pilot.

Every experiment should record its seed, configuration, Git commit, GPU information, execution command, and relevant metrics.

Slurm logs are retained under `logs/sbatch/` and `logs/srun/`. Small diagnostic outputs and publication figures belong in `results/`.

## Milestones

- **November 15 onward:** P0 and P1
- **November 17–25:** P2 and P3, depending on pilot runtime
- **November 26–December 1:** Analysis and presentation preparation
- **December 2:** Project presentation
- **December 6:** Final report

The priority is a reproducible, interpretable proof of concept rather than an exhaustive experimental grid.


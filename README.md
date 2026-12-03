# Straggler-Dropping Bias in LLM Reinforcement Learning

**Deepanshu Raj · Aniket Agrawal · Shiva Tipireddy**  
The University of Chicago

## Overview

Discarding slow rollouts can reduce synchronization costs in
large language model reinforcement learning. However, rollout
completion order depends on the sampled trajectory, introducing
selection bias into the policy-gradient estimator.

We characterize this bias in Group Relative Policy Optimization
(GRPO), investigate importance-weighting corrections, and study
group-conditional ε-wait as an unbiased alternative with an
explicit variance–retention trade-off.

<p align="center">
  <img src="artifacts/figures/straggler_selection.svg" width="85%">
</p>

## Main Findings

- Shortest-K retention introduces substantial gradient bias
  that cannot be removed by global rescaling.
- Exact inverse-probability weighting eliminates selection
  bias but substantially increases gradient variance.
- Group-conditional ε-wait recovers the full-group gradient
  in expectation without estimating inclusion probabilities.
- Short-horizon training remains noise-dominated, with no
  reliable downstream accuracy differences across selection
  and correction rules after 150 optimizer steps.

<p align="center">
  <img src="artifacts/figures/gradient_bias.svg" width="85%">
  <img src="artifacts/figures/eps_wait_tradeoff.svg" width="85%">
</p>

## Experimental Setup

Experiments use Qwen2.5-1.5B-Instruct on GSM8K and
ARC-Challenge, with frozen-policy gradient panels and
full-parameter Dr. GRPO training.

| Condition | Estimator |
|---|---|
| C0 | Full-group reference |
| C1 | Shortest-K retention |
| C2 | Random-K retention |
| C3 | Inverse-probability weighting |
| C4 | Capped Kaplan–Meier weighting |
| C5 | Group-conditional ε-wait |

Gradient panels use 128 prompts and 64 responses per prompt.
Training experiments use eight responses per group, retain
six under partial selection, and run for 150 optimizer steps
across three seeds per dataset.

<p align="center">
  <img src="artifacts/figures/downstream_accuracy.svg" width="85%">
</p>

All rollouts are generated before applying selection.
Reported decoding savings are simulated rather than
measured wall-clock speedups.

## Repository Structure

```text
artifacts/    Publication figures, tables and generators
analysis/     Gradient panels and statistical analyses
configs/      Frozen experimental configuration
docs/         Derivations and reproduction instructions
env/          Environment specifications
results/      Experimental records and numerical summaries
scripts/      Training and evaluation pipelines
slurm/        Cluster execution scripts
src/          Selection and correction implementations
tests/        Mathematical and implementation tests
```

## Reproducibility

- [Experimental configuration](configs/experiments.json)
- [Reproduction instructions](docs/reproducibility.md)
- [Mathematical derivations](docs/derivation.md)
- [Gradient-panel methodology](docs/gradient_panel.md)
- [Figures](artifacts/figures/)
- [Tables](artifacts/tables/)

Publication artifacts can be regenerated from the committed
numerical summaries without repeating GPU experiments.

## License

This repository is released under the [MIT License](LICENSE).
# Straggler-Dropping Bias in LLM Reinforcement Learning

**Deepanshu Raj · Aniket Agrawal · Shiva Tipireddy**

The University of Chicago

## Abstract

Dropping slow rollouts in LLM reinforcement learning introduces selection bias when completion length and policy-gradient contributions are dependent. We characterize this bias in GRPO and examine its correction through inverse-probability weighting and group-conditional ε-wait. Experiments on GSM8K and ARC-Challenge distinguish systematic gradient bias from sampling noise and finite-horizon training outcomes.

<p align="center">
  <img src="artifacts/figures/straggler_selection.svg" width="90%">
</p>

## Methodology

<p align="center">
  <img src="artifacts/figures/correction_mechanisms.svg" width="90%">
</p>

<p align="center">
  <img src="artifacts/tables/estimator_taxonomy.png" width="100%">
</p>

## Experimental Setup

<p align="center">
  <img src="artifacts/tables/experimental_setup.png" width="90%">
</p>

## Results

### Gradient Bias

Shortest-6 retention produces normalized per-prompt gradient biases of 0.56 on GSM8K and 0.70 on ARC-Challenge. Global rescaling does not remove this bias.

<p align="center">
  <img src="artifacts/figures/gradient_bias.svg" width="90%">
</p>

<p align="center">
  <img src="artifacts/tables/gradient_panel_results.png" width="100%">
</p>

### Bias–Variance Trade-off

Group-conditional ε-wait recovers the full-group gradient in expectation without estimating inclusion probabilities, at the expense of additional variance.

<p align="center">
  <img src="artifacts/figures/eps_wait_tradeoff.svg" width="90%">
</p>

### Accumulated Gradient Error

Under a frozen-policy approximation, the projected crossover between shortest-6 and ε-wait occurs at approximately 4,400 steps on GSM8K and 9,000 on ARC-Challenge.

<p align="center">
  <img src="artifacts/figures/accumulated_error.svg" width="90%">
</p>

### Downstream Accuracy

Across three training seeds and 150 optimizer steps, downstream accuracy differences between selection and correction rules remain statistically unresolved at the seed level.

<p align="center">
  <img src="artifacts/figures/downstream_accuracy.svg" width="90%">
</p>

<p align="center">
  <img src="artifacts/tables/downstream_accuracy.png" width="100%">
</p>

### Simulated Decoding Savings

<p align="center">
  <img src="artifacts/figures/simulated_decode_savings.svg" width="90%">
</p>

All response groups are generated before selection. Decoding savings are simulated, not measured wall-clock speedups.

## Reproducibility

- [Experimental configuration](configs/experiments.json)
- [Reproduction instructions](docs/reproducibility.md)
- [Mathematical derivations](docs/derivation.md)
- [Gradient-panel methodology](docs/gradient_panel.md)

## Citation

If you use this work, please cite:

```bibtex
@misc{raj2026straggler,
  title  = {Straggler-Dropping Bias in LLM Reinforcement Learning},
  author = {Raj, Deepanshu and Agrawal, Aniket and Tipireddy, Shiva},
  year   = {2026},
  url    = {https://github.com/deepanshu-Raj/GRPO-StragglerBias}
}
```

## License

The original code in this repository is released under the
[MIT License](LICENSE).

Third-party models, datasets, and associated materials remain
subject to their respective licenses and terms of use:

- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

Experimental records containing third-party dataset content
remain subject to the applicable upstream licenses.

# Straggler-Dropping Bias in LLM Reinforcement Learning

In group-based reinforcement learning, retaining the earliest completed responses reduces the need to wait for slow rollouts, but changes the distribution of trajectories used for policy optimization. We investigate the resulting gradient bias in GRPO and evaluate importance-weighting and randomized waiting as correction mechanisms.

Across GSM8K and ARC-Challenge, retaining the shortest six of eight responses produces normalized gradient biases of **0.56 and 0.70**, respectively. Group-conditional ε-wait eliminates this bias in expectation without requiring estimates of response inclusion probabilities. Downstream accuracy differences remain unresolved across three seeds after 150 optimization steps.

## Code map

The core estimator implementations reside in `src/grpo_straggler_bias/`, with separate pipelines for training, evaluation, and gradient analysis.

```text
src/grpo_straggler_bias/
├── selection.py           Response selection rules
├── keep_prob.py           Tie-aware inclusion probabilities
├── weights.py             Importance weighting and baselines
├── censored.py            Kaplan–Meier length estimation
├── online_wait.py         Group-conditional ε-wait
└── online_correction.py   Online importance-weight correction

scripts/
├── train_grpo_online_correction.py   GSM8K training
├── train_grpo_arc.py                 ARC-Challenge training
├── evaluate_gsm8k.py                 GSM8K evaluation
└── evaluate_arc.py                   ARC-Challenge evaluation

analysis/
├── panel/                 Frozen-policy gradient estimation
├── real/                  Statistical analysis of experiments
└── toy/                   Synthetic estimator validation

artifacts/                 Publication figures, tables and generators
configs/                   Experimental configuration
docs/                      Derivations and reproducibility
results/                   Experimental records and numerical summaries
tests/                     Mathematical and implementation tests
```

## Straggler-dropping bias

Consider a group of G responses sampled independently from the same policy. Shortest-K retains only the K responses with the lowest completion lengths. Consequently, the probability of including a response in the gradient estimate depends on its length.

<p align="center">
  <img src="artifacts/figures/straggler_selection.svg" alt="Full-group and shortest-K response selection" width="70%">
</p>

When response length and policy-gradient contributions are dependent, this selection changes both the magnitude and direction of the expected update. Random-K retention provides a control: under fixed-group normalization, its expected update differs from the full-group reference only by a scalar factor.

We compare exact and estimated inverse-probability weights, capped Kaplan–Meier weights, and group-conditional ε-wait.

<p align="center">
  <img src="artifacts/tables/estimator_taxonomy.png" alt="Selection rules and correction estimators" width="70%">
</p>

Exact inverse-probability weighting is an oracle reference. The Kaplan–Meier estimator instead uses retained lengths and right-censored observations from preceding groups.

**REF:** [Mathematical derivations](docs/derivation.md)

## Gradient bias and variance

We construct frozen-policy gradient panels independently of the training experiments. For each dataset, 64 responses are sampled for each of 128 prompts. Their LM-head score vectors are projected into 8,192-dimensional sketches and centered within each prompt.

Repeated sampling from these empirical populations separates systematic estimator bias from within-prompt sampling noise.

<p align="center">
  <img src="artifacts/tables/gradient_panel_results.png" alt="Gradient bias and variance across estimators on GSM8K and ARC-Challenge" width="70%">
</p>

**Table.** Bias and noise are normalized by the RMS per-prompt reference gradient norm. Rescaled bias measures the residual after optimal global scalar correction.

Shortest-6 retains biases of **0.56 and 0.70** even after rescaling, whereas random-6's bias is removed by rescaling. The difference establishes that length-based selection introduces directional distortion beyond the reduction in group size.

Exact inclusion probabilities recover an approximately unbiased estimate, but within-prompt noise increases from 3.35 to 18.16 on GSM8K and from 3.49 to 22.76 on ARC-Challenge. Estimating or capping the weights reduces this variance at the expense of residual bias.

**REF:** [Gradient-panel methodology](docs/gradient_panel.md)

## Randomized waiting

Group-conditional ε-wait retains the shortest K responses with probability 1 − ε and waits for the complete group with probability ε. When the full group is retained, the otherwise omitted responses receive weight 1/ε.

Conditioned on the realized group, the corrected gradient equals the full-group gradient in expectation. The additional variance is controlled by the waiting probability rather than an estimated length distribution.

<p align="center">
  <img src="artifacts/figures/eps_wait_tradeoff.svg" alt="Bias and variance trade-off under randomized waiting" width="70%">
</p>

At ε = 0.5, normalized within-prompt noise is **3.91 on GSM8K and 4.27 on ARC-Challenge**, substantially below the exact inverse-probability estimator. The expected retained fraction is 87.5% of the full group.

The frozen-panel error decomposition projects a crossover between shortest-6 and ε-wait at approximately 4,400 steps on GSM8K and 9,000 steps on ARC-Challenge. These estimates assume a fixed policy and independent groups; they are not observed training crossover points.

## Downstream training

We train Qwen2.5-1.5B-Instruct using full-parameter Dr. GRPO for 150 optimizer steps, with three seeds per dataset. All conditions use G = 8, K = 6 for partial retention, a constant reward baseline of 0.5, and a learning rate of 1e-6. Evaluation uses 1,191 held-out GSM8K questions and the 1,172-question ARC-Challenge test split.

<p align="center">
  <img src="artifacts/tables/downstream_accuracy.png" alt="Paired downstream accuracy comparisons with question-level and seed-level confidence intervals" width="70%">
</p>

**Table.** Accuracy differences are expressed in percentage points relative to full-group training, except for the pretrained comparison.

Shortest-6 differs from full-group training by −0.76 percentage points on GSM8K and −0.37 on ARC-Challenge. Although the gradient panels establish substantial selection bias, every selection and correction comparison has a seed-level confidence interval containing zero.

The experiments therefore establish estimator-level bias without establishing a corresponding short-horizon accuracy degradation. They do not demonstrate equivalence between training conditions.

- [Experimental configuration](configs/experiments.json) ·
- [GSM8K analysis](analysis/real/SEED_ANALYSIS.md) ·
- [ARC-Challenge analysis](analysis/real/ARC_SEED_ANALYSIS.md)

## Decoding cost

Using recorded response lengths, shortest-6 reduces the estimated single-group decoding horizon by 23% on GSM8K and 45% on ARC-Challenge.

All eight responses are generated before selection in our implementation. These estimates describe simulated decode-iteration savings rather than measured throughput or wall-clock acceleration. Prefill, scheduling and preemption costs are not included.

**REF:** [Decode-iteration analysis](analysis/real/SIMULATED_WAIT.md)

## Reproduce

The committed experimental summaries support publication artifact generation without repeating GPU experiments.

From the configured Python environment:

~~~bash
python artifacts/scripts/plot_concepts.py
python artifacts/scripts/plot_empirical.py
python artifacts/scripts/generate_tables.py --no-render
python artifacts/scripts/make_numbers.py
python -m pytest -q
~~~

Model and dataset preparation, gradient-panel generation, training, evaluation, and statistical analysis are documented in the [reproduction instructions](docs/reproducibility.md).

Raw score sketches, downloaded datasets and model checkpoints are excluded from version control.

## Citation

If you use this work, please cite:

~~~bibtex
@misc{raj2026straggler,
  title  = {Straggler-Dropping Bias in LLM Reinforcement Learning},
  author = {Raj, Deepanshu and Agrawal, Aniket and Tipireddy, Shiva},
  year   = {2026},
  url    = {https://github.com/deepanshu-Raj/GRPO-StragglerBias}
}
~~~

## License

Original code is released under the [MIT License](LICENSE).

Third-party models, datasets, and associated materials remain subject to their respective licenses and terms of use.

- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

Experimental records containing third-party dataset content remain subject to the applicable upstream licenses.

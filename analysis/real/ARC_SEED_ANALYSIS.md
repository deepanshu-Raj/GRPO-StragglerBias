# ARC-Challenge multi-seed analysis

All 15 training runs and 16 evaluations validated.
Training: H100 NVL. Evaluation: L40S.
Identical prompt order within each training seed.

Pretrained accuracy: 68.86%.

## Held-out accuracy

| Condition | Seed 42 | Seed 43 | Seed 44 | Mean | Seed SD (pp) |
|---|---:|---:|---:|---:|---:|
| C0 Full group | 70.90% | 71.42% | 70.48% | 70.93% | 0.47 |
| C1 Shortest-6 | 70.39% | 70.48% | 70.82% | 70.56% | 0.23 |
| C2 Random-6 | 69.45% | 70.56% | 70.90% | 70.31% | 0.76 |
| C4 KM correction | 68.52% | 69.71% | 70.22% | 69.48% | 0.88 |
| C5 ε-wait (0.5) | 71.50% | 70.99% | 68.69% | 70.39% | 1.50 |

## Paired accuracy differences (percentage points)

| Comparison | Seed 42 | Seed 43 | Seed 44 | Mean | Question 95% CI | Seed SD |
|---|---:|---:|---:|---:|---|---:|
| C0_vs_pretrained | +2.05 | +2.56 | +1.62 | +2.08 | [+0.68, +3.50] | 0.47 |
| C1_vs_C0 | -0.51 | -0.94 | +0.34 | -0.37 | [-1.31, +0.57] | 0.65 |
| C2_vs_C0 | -1.45 | -0.85 | +0.43 | -0.63 | [-1.51, +0.28] | 0.96 |
| C4_vs_C0 | -2.39 | -1.71 | -0.26 | -1.45 | [-2.39, -0.51] | 1.09 |
| C5_vs_C0 | +0.60 | -0.43 | -1.79 | -0.54 | [-1.48, +0.40] | 1.20 |
| C4_vs_C1 | -1.88 | -0.77 | -0.60 | -1.08 | [-2.02, -0.17] | 0.69 |
| C5_vs_C1 | +1.11 | +0.51 | -2.13 | -0.17 | [-1.14, +0.82] | 1.73 |

Intervals resample the same test questions across all three fixed training seeds. They do not capture training-seed uncertainty. Seed SD is reported separately; three seeds provide limited statistical power.

## Cross-dataset gradient panel

| Condition | GSM8K bias | ARC bias | GSM8K variance | ARC variance |
|---|---:|---:|---:|---:|
| C0 | 0.000 | 0.000 | 11.20 | 12.15 |
| C1 | 0.562 | 0.699 | 7.45 | 6.61 |
| C2 | 0.250 | 0.250 | 8.39 | 9.11 |
| C3 | 0.000 | 0.016 | 329.92 | 517.87 |
| C4 | 0.631 | 0.679 | 31.95 | 27.35 |
| C5 | 0.000 | 0.000 | 15.30 | 18.20 |

## Cross-dataset downstream comparison

Mean paired difference to full-group training, pp.

| Condition | GSM8K mean [95% CI] | ARC mean [95% CI] |
|---|---|---|
| C1 | -0.76 [-1.74, +0.22] | -0.37 [-1.31, +0.57] |
| C2 | -0.78 [-1.71, +0.11] | -0.63 [-1.51, +0.28] |
| C4 | -0.42 [-1.34, +0.50] | -1.45 [-2.39, -0.51] |
| C5 | -0.56 [-1.46, +0.34] | -0.54 [-1.48, +0.40] |

## Training diagnostics

| Condition | Mean reward | Mean tokens | Grad RMS | Max grad norm | Mean ESS |
|---|---:|---:|---:|---:|---:|
| C0 | 0.709 | 48.01 | 0.135 | 0.324 | 8.00 |
| C1 | 0.702 | 48.37 | 0.103 | 0.183 | 6.00 |
| C2 | 0.710 | 48.51 | 0.116 | 0.201 | 6.00 |
| C4 | 0.717 | 48.17 | 0.198 | 0.980 | 5.54 |
| C5 | 0.702 | 48.37 | 0.154 | 0.328 | 6.50 |

## Limitations

- Gradient measurements use frozen-model LM-head sketches.
- Bias is relative to an empirical response distribution.
- All eight rollouts are generated before selection.
- No actual straggler-dropping speedup is established.
- Downstream results are conditional on the fixed decoding configuration.
- Three seeds do not establish statistical equivalence.
- GSM8K and ARC have different task distributions and prompts.


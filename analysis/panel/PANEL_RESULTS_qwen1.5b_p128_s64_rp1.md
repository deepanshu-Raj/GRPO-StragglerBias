# Gradient panel results: `qwen1.5b_p128_s64_rp1`

Qwen/Qwen2.5-1.5B-Instruct (rev `989aa798`), frozen. 128 GSM8K train prompts × 64 responses (T=1.0, top-p=0.95, repetition penalty 1, cap 2048), LM-head score sketched to 8192 dims. 20000 groups of 8 resampled per prompt (with replacement). Reward rate 0.641; mean length 110; truncated 0.0%; prompts with mixed rewards 115/128. Longest quarter of each prompt's responses minus the rest: -0.0 pp reward.

Bias is measured against each prompt's own response distribution, so exact-q HT has zero bias by construction; its measured value is the Monte Carlo floor (0.121; independent seed 0.123).

| rule | rel. bias [95% CI over prompts] | cosine | scale-matched err | per-group var | RMSE, N=1 | RMSE, N=20 | RMSE, N=150 | RMSE, N=4800 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 full, group mean | 0.125 [0.123, 0.129] | 1.000 | 0.019 | 811.1 | 28.481 | 6.370 | 2.329 | 0.430 |
| C0 full, RLOO | 0.019 [0.016, 0.023] | 1.000 | 0.019 | 1059.5 | 32.549 | 7.278 | 2.658 | 0.470 |
| C0 full, b=0.5 | 0.021 [0.018, 0.027] | 1.000 | 0.021 | 1461.3 | 38.227 | 8.548 | 3.121 | 0.552 |
| C1 shortest-6, kept mean | 0.561 [0.501, 0.627] | 0.869 | 0.495 | 466.5 | 21.605 | 4.862 | 1.850 | 0.642 |
| C1 shortest-6, b=0.5 | 0.707 [0.531, 0.781] | 0.723 | 0.690 | 970.9 | 31.167 | 7.003 | 2.641 | 0.838 |
| C2 random-6, kept mean | 0.375 [0.373, 0.378] | 1.000 | 0.022 | 560.2 | 23.672 | 5.306 | 1.969 | 0.507 |
| C2 random-6, b=0.5 | 0.251 [0.248, 0.254] | 1.000 | 0.025 | 1073.3 | 32.763 | 7.330 | 2.687 | 0.535 |
| C3* exact q, b=0.5 | 0.121 [0.090, 0.183] | 0.993 | 0.116 | 39676.1 | 199.189 | 44.540 | 16.264 | 2.878 |
| C3* exact q, weighted LOO | 0.138 [0.098, 0.214] | 0.990 | 0.138 | 37065.3 | 192.524 | 43.050 | 15.720 | 2.782 |
| C3* exact q, HT-LOO | 5.490 [2.427, 9.485] | 0.153 | 0.988 | 55421959.8 | 7444.595 | 1664.671 | 607.873 | 107.594 |
| C3 group ECDF, weighted LOO | 0.457 [0.390, 0.538] | 0.893 | 0.450 | 958.6 | 30.965 | 6.938 | 2.569 | 0.639 |
| C3 group ECDF, b=0.5 | 0.635 [0.476, 0.706] | 0.786 | 0.619 | 1351.7 | 36.771 | 8.246 | 3.068 | 0.827 |
| C4* exact q, cap 10, b=0.5 | 0.364 [0.287, 0.420] | 0.931 | 0.364 | 2994.0 | 54.719 | 12.241 | 4.482 | 0.870 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.706 [0.501, 0.967] | 0.789 | 0.614 | 3984.8 | 63.130 | 14.133 | 5.202 | 1.153 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.717 [0.494, 0.986] | 0.782 | 0.624 | 3649.2 | 60.413 | 13.527 | 4.984 | 1.129 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.032 [0.025, 0.041] | 0.999 | 0.032 | 2693.4 | 51.898 | 11.605 | 4.238 | 0.750 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.035 [0.028, 0.045] | 0.999 | 0.035 | 3430.2 | 58.568 | 13.096 | 4.782 | 0.846 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.025 [0.021, 0.032] | 1.000 | 0.025 | 1876.2 | 43.315 | 9.686 | 3.537 | 0.626 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.026 [0.021, 0.033] | 1.000 | 0.026 | 1952.9 | 44.192 | 9.882 | 3.608 | 0.638 |

RMSE_N = sqrt(bias² + var/N)/‖g‖ for an average of N independent groups (relative to the panel gradient g). N=150 is one of our training runs; N=4800 is the proposal's 32 prompts × 150 steps.

## Eq. 2 in closed form (shortest-6, constant baseline, exact q; no resampling)

Expected kept-set update divided by E[q] = K/G: g + Cov(q, r·s)/E[q] − b·E[q·s]/E[q]. Norms relative to ‖g‖, 95% CI over prompts. The G-normalised row is the closed form of the resampled C1 b=0.5 entry above.

| b | reward–length term | baseline term | cos(baseline term, g) | Eq. 2 bias (÷E[q]) | rel. bias (G-normalised) | cosine (G-normalised) |
|---:|---|---|---:|---|---|---:|
| 0 | 2.125 [1.312, 2.091] | 0.000 [0.000, 0.000] | — | 2.125 [1.312, 2.091] | 1.617 [1.008, 1.613] | 0.415 |
| 0.5 | 2.125 [1.312, 2.091] | 1.524 [0.954, 1.492] | -0.079 | 0.820 [0.582, 0.911] | 0.705 [0.532, 0.773] | 0.726 |

## Bias against a stable scale (mean per-prompt ‖g_x‖²)

‖mean g‖ is a poor denominator when prompts share little gradient direction. Here every quantity is relative to the root-mean-square per-prompt gradient. Per-prompt: each prompt's expected update vs its own gradient (Monte Carlo noise subtracted; one prompt per step, as in our training). Shared: the part common to all prompts, from inner products between different prompts (it adds up over steps). ± jackknife SE over prompts. Shared part of the true gradient: 0.023 ± 0.046.

| rule | per-prompt bias | after best rescaling | shared bias | within-prompt var |
|---|---:|---:|---:|---:|
| C0 full, group mean | 0.125 ± 0.000 | 0.000 (×1.14) | 0.003 ± 0.006 | 6.01 |
| C0 full, RLOO | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.001 | 7.84 |
| C0 full, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.000 | 11.20 |
| C1 shortest-6, kept mean | 0.556 ± 0.010 | 0.491 (×1.43) | 0.015 ± 0.020 | 3.52 |
| C1 shortest-6, b=0.5 | 0.562 ± 0.016 | 0.562 (×1.02) | 0.041 ± 0.010 | 7.45 |
| C2 random-6, kept mean | 0.375 ± 0.000 | 0.000 (×1.60) | 0.009 ± 0.017 | 4.29 |
| C2 random-6, b=0.5 | 0.250 ± 0.000 | 0.000 (×1.33) | 0.006 ± 0.011 | 8.39 |
| C3* exact q, b=0.5 | 0.000 ± 0.022 | 0.000 (×1.00) | 0.000 ± 0.004 | 329.92 |
| C3* exact q, weighted LOO | 0.085 ± 0.028 | 0.084 (×1.01) | 0.000 ± 0.000 | 308.19 |
| C3* exact q, HT-LOO | 2.334 ± 1.172 | 0.931 (×0.15) | 0.169 ± 0.173 | 462249.84 |
| C3 group ECDF, weighted LOO | 0.453 ± 0.012 | 0.449 (×1.08) | 0.012 ± 0.015 | 7.32 |
| C3 group ECDF, b=0.5 | 0.509 ± 0.017 | 0.508 (×0.96) | 0.037 ± 0.009 | 10.48 |
| C4* exact q, cap 10, b=0.5 | 0.318 ± 0.012 | 0.318 (×0.99) | 0.018 ± 0.006 | 24.06 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.631 ± 0.071 | 0.558 (×0.74) | 0.028 ± 0.014 | 31.95 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.625 ± 0.075 | 0.562 (×0.75) | 0.032 ± 0.012 | 29.21 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.001 ± 0.001 | 21.47 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.003 | 27.62 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.001 | 14.66 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.000 | 15.30 |

Closed form (shortest-6, exact q), same scale:

| b | term | per-prompt | shared |
|---:|---|---:|---:|
| 0 | bias | 0.757 ± 0.025 | 0.132 ± 0.013 |
| 0 | reward_length_term | 0.913 ± 0.036 | 0.177 ± 0.017 |
| 0 | baseline_term | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0 | eq2_bias | 0.913 ± 0.036 | 0.177 ± 0.017 |
| 0.5 | bias | 0.562 ± 0.016 | 0.041 ± 0.010 |
| 0.5 | reward_length_term | 0.913 ± 0.036 | 0.177 ± 0.017 |
| 0.5 | baseline_term | 0.652 ± 0.023 | 0.127 ± 0.011 |
| 0.5 | eq2_bias | 0.617 ± 0.023 | 0.052 ± 0.011 |

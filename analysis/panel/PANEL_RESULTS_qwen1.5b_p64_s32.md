# Gradient panel results: `qwen1.5b_p64_s32`

Qwen/Qwen2.5-1.5B-Instruct (rev `989aa798`), frozen. 64 GSM8K train prompts × 32 responses (T=1.0, top-p=0.95, repetition penalty 1.1 (model default, not recorded); training samples with 1.0, cap 1024), LM-head score sketched to 8192 dims. 20000 groups of 8 resampled per prompt (with replacement). Reward rate 0.387; mean length 160; truncated 1.3%; prompts with mixed rewards 61/64. Longest quarter of each prompt's responses minus the rest: -9.2 pp reward.

Bias is measured against each prompt's own response distribution, so exact-q HT has zero bias by construction; its measured value is the Monte Carlo floor (0.039; independent seed 0.034).

| rule | rel. bias [95% CI over prompts] | cosine | scale-matched err | per-group var | RMSE, N=1 | RMSE, N=20 | RMSE, N=150 | RMSE, N=4800 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 full, group mean | 0.127 [0.125, 0.129] | 1.000 | 0.004 | 27.9 | 5.288 | 1.189 | 0.450 | 0.148 |
| C0 full, RLOO | 0.005 [0.005, 0.009] | 1.000 | 0.004 | 36.5 | 6.041 | 1.351 | 0.493 | 0.087 |
| C0 full, b=0.5 | 0.008 [0.007, 0.013] | 1.000 | 0.006 | 59.9 | 7.738 | 1.730 | 0.632 | 0.112 |
| C1 shortest-6, kept mean | 0.664 [0.614, 0.707] | 0.923 | 0.384 | 13.2 | 3.697 | 1.050 | 0.727 | 0.666 |
| C1 shortest-6, b=0.5 | 1.007 [0.796, 1.233] | 0.149 | 0.989 | 30.9 | 5.647 | 1.600 | 1.105 | 1.011 |
| C2 random-6, kept mean | 0.377 [0.375, 0.379] | 1.000 | 0.005 | 18.9 | 4.365 | 1.043 | 0.518 | 0.382 |
| C2 random-6, b=0.5 | 0.254 [0.251, 0.256] | 1.000 | 0.007 | 43.5 | 6.597 | 1.496 | 0.595 | 0.271 |
| C3* exact q, b=0.5 | 0.039 [0.031, 0.086] | 0.999 | 0.036 | 1580.3 | 39.753 | 8.889 | 3.246 | 0.575 |
| C3* exact q, weighted LOO | 0.132 [0.098, 0.168] | 0.998 | 0.064 | 849.2 | 29.141 | 6.517 | 2.383 | 0.441 |
| C3* exact q, HT-LOO | 0.333 [0.198, 0.604] | 0.984 | 0.177 | 18937.1 | 137.613 | 30.773 | 11.241 | 2.014 |
| C3 group ECDF, weighted LOO | 0.519 [0.460, 0.586] | 0.938 | 0.348 | 29.3 | 5.434 | 1.316 | 0.681 | 0.525 |
| C3 group ECDF, b=0.5 | 0.905 [0.703, 1.121] | 0.427 | 0.904 | 49.7 | 7.106 | 1.817 | 1.072 | 0.911 |
| C4* exact q, cap 10, b=0.5 | 0.514 [0.404, 0.667] | 0.913 | 0.408 | 148.7 | 12.203 | 2.774 | 1.120 | 0.543 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.607 [0.486, 0.957] | 0.806 | 0.592 | 223.8 | 14.972 | 3.400 | 1.364 | 0.644 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.611 [0.482, 0.985] | 0.802 | 0.597 | 222.5 | 14.928 | 3.391 | 1.362 | 0.648 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.012 [0.010, 0.021] | 1.000 | 0.011 | 153.4 | 12.387 | 2.770 | 1.011 | 0.179 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.013 [0.012, 0.023] | 1.000 | 0.013 | 186.7 | 13.663 | 3.055 | 1.116 | 0.198 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.010 [0.008, 0.016] | 1.000 | 0.008 | 88.8 | 9.424 | 2.107 | 0.770 | 0.136 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.010 [0.009, 0.016] | 1.000 | 0.008 | 91.5 | 9.565 | 2.139 | 0.781 | 0.138 |

RMSE_N = sqrt(bias² + var/N)/‖g‖ for an average of N independent groups (relative to the panel gradient g). N=150 is one of our training runs; N=4800 is the proposal's 32 prompts × 150 steps.

## Eq. 2 in closed form (shortest-6, constant baseline, exact q; no resampling)

Expected kept-set update divided by E[q] = K/G: g + Cov(q, r·s)/E[q] − b·E[q·s]/E[q]. Norms relative to ‖g‖, 95% CI over prompts. The G-normalised row is the closed form of the resampled C1 b=0.5 entry above.

| b | reward–length term | baseline term | cos(baseline term, g) | Eq. 2 bias (÷E[q]) | rel. bias (G-normalised) | cosine (G-normalised) |
|---:|---|---|---:|---|---|---:|
| 0 | 0.501 [0.400, 0.668] | 0.000 [0.000, 0.000] | — | 0.501 [0.400, 0.668] | 0.214 [0.172, 0.375] | 0.982 |
| 0.5 | 0.501 [0.400, 0.668] | 1.457 [1.166, 1.771] | -0.926 | 1.032 [0.792, 1.341] | 1.005 [0.815, 1.224] | 0.157 |

## Bias against a stable scale (mean per-prompt ‖g_x‖²)

‖mean g‖ is a poor denominator when prompts share little gradient direction. Here every quantity is relative to the root-mean-square per-prompt gradient. Per-prompt: each prompt's expected update vs its own gradient (Monte Carlo noise subtracted; one prompt per step, as in our training). Shared: the part common to all prompts, from inner products between different prompts (it adds up over steps). ± jackknife SE over prompts. Shared part of the true gradient: 0.312 ± 0.030.

| rule | per-prompt bias | after best rescaling | shared bias | within-prompt var |
|---|---:|---:|---:|---:|
| C0 full, group mean | 0.126 ± 0.001 | 0.003 (×1.14) | 0.040 ± 0.004 | 2.44 |
| C0 full, RLOO | 0.003 ± 0.002 | 0.003 (×1.00) | 0.000 ± 0.001 | 3.19 |
| C0 full, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.002 ± 0.001 | 5.80 |
| C1 shortest-6, kept mean | 0.644 ± 0.018 | 0.560 (×1.62) | 0.208 ± 0.020 | 1.23 |
| C1 shortest-6, b=0.5 | 0.824 ± 0.054 | 0.807 (×0.78) | 0.323 ± 0.035 | 2.89 |
| C2 random-6, kept mean | 0.376 ± 0.001 | 0.001 (×1.60) | 0.118 ± 0.011 | 1.77 |
| C2 random-6, b=0.5 | 0.252 ± 0.000 | 0.000 (×1.34) | 0.079 ± 0.008 | 4.35 |
| C3* exact q, b=0.5 | 0.048 ± 0.050 | 0.048 (×1.00) | 0.000 ± 0.006 | 175.59 |
| C3* exact q, weighted LOO | 0.151 ± 0.021 | 0.132 (×1.08) | 0.039 ± 0.008 | 94.07 |
| C3* exact q, HT-LOO | 0.447 ± 0.115 | 0.390 (×0.81) | 0.088 ± 0.024 | 2113.52 |
| C3 group ECDF, weighted LOO | 0.535 ± 0.023 | 0.515 (×1.21) | 0.161 ± 0.016 | 2.80 |
| C3 group ECDF, b=0.5 | 0.766 ± 0.056 | 0.748 (×0.80) | 0.289 ± 0.034 | 4.88 |
| C4* exact q, cap 10, b=0.5 | 0.535 ± 0.040 | 0.532 (×0.93) | 0.159 ± 0.019 | 15.82 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.918 ± 0.197 | 0.757 (×0.56) | 0.167 ± 0.030 | 23.65 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.940 ± 0.235 | 0.766 (×0.54) | 0.167 ± 0.030 | 23.46 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.002 ± 0.001 | 16.24 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.002 ± 0.001 | 19.95 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.002 ± 0.001 | 9.03 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.002 ± 0.001 | 9.33 |

Closed form (shortest-6, exact q), same scale:

| b | term | per-prompt | shared |
|---:|---|---:|---:|
| 0 | bias | 0.436 ± 0.040 | 0.047 ± 0.012 |
| 0 | reward_length_term | 0.534 ± 0.045 | 0.155 ± 0.015 |
| 0 | baseline_term | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0 | eq2_bias | 0.534 ± 0.045 | 0.155 ± 0.015 |
| 0.5 | bias | 0.822 ± 0.054 | 0.322 ± 0.035 |
| 0.5 | reward_length_term | 0.534 ± 0.045 | 0.155 ± 0.015 |
| 0.5 | baseline_term | 1.017 ± 0.076 | 0.474 ± 0.041 |
| 0.5 | eq2_bias | 0.906 ± 0.081 | 0.328 ± 0.044 |

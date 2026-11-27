# Gradient panel results: `qwen1.5b_p128_s64`

Qwen/Qwen2.5-1.5B-Instruct (rev `989aa798`), frozen. 128 GSM8K train prompts × 64 responses (T=1.0, top-p=0.95, repetition penalty 1.1 (model default, not recorded); training samples with 1.0, cap 2048), LM-head score sketched to 8192 dims. 20000 groups of 8 resampled per prompt (with replacement). Reward rate 0.486; mean length 159; truncated 0.3%; prompts with mixed rewards 125/128. Longest quarter of each prompt's responses minus the rest: -13.0 pp reward.

Bias is measured against each prompt's own response distribution, so exact-q HT has zero bias by construction; its measured value is the Monte Carlo floor (0.052; independent seed 0.044).

| rule | rel. bias [95% CI over prompts] | cosine | scale-matched err | per-group var | RMSE, N=1 | RMSE, N=20 | RMSE, N=150 | RMSE, N=4800 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 full, group mean | 0.127 [0.125, 0.128] | 1.000 | 0.003 | 33.2 | 5.759 | 1.294 | 0.487 | 0.151 |
| C0 full, RLOO | 0.004 [0.004, 0.006] | 1.000 | 0.003 | 43.3 | 6.580 | 1.471 | 0.537 | 0.095 |
| C0 full, b=0.5 | 0.005 [0.005, 0.009] | 1.000 | 0.005 | 72.5 | 8.512 | 1.903 | 0.695 | 0.123 |
| C1 shortest-6, kept mean | 0.725 [0.694, 0.751] | 0.941 | 0.338 | 14.9 | 3.922 | 1.126 | 0.791 | 0.727 |
| C1 shortest-6, b=0.5 | 1.004 [0.838, 1.197] | 0.155 | 0.988 | 33.7 | 5.890 | 1.641 | 1.110 | 1.007 |
| C2 random-6, kept mean | 0.376 [0.375, 0.377] | 1.000 | 0.004 | 23.0 | 4.808 | 1.136 | 0.543 | 0.382 |
| C2 random-6, b=0.5 | 0.251 [0.249, 0.253] | 1.000 | 0.005 | 53.3 | 7.306 | 1.652 | 0.647 | 0.272 |
| C3* exact q, b=0.5 | 0.052 [0.050, 0.097] | 0.999 | 0.051 | 6432.3 | 80.202 | 17.934 | 6.549 | 1.159 |
| C3* exact q, weighted LOO | 0.159 [0.129, 0.195] | 0.997 | 0.075 | 3153.1 | 56.153 | 12.557 | 4.588 | 0.826 |
| C3* exact q, HT-LOO | 0.642 [0.399, 1.328] | 0.949 | 0.317 | 303595.0 | 550.995 | 123.208 | 44.993 | 7.979 |
| C3 group ECDF, weighted LOO | 0.600 [0.562, 0.635] | 0.953 | 0.304 | 31.5 | 5.648 | 1.392 | 0.756 | 0.606 |
| C3 group ECDF, b=0.5 | 0.923 [0.765, 1.107] | 0.385 | 0.923 | 49.4 | 7.087 | 1.822 | 1.087 | 0.928 |
| C4* exact q, cap 10, b=0.5 | 0.550 [0.470, 0.656] | 0.890 | 0.456 | 165.1 | 12.860 | 2.925 | 1.184 | 0.580 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.524 [0.461, 0.643] | 0.874 | 0.486 | 235.7 | 15.362 | 3.473 | 1.359 | 0.569 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.507 [0.446, 0.624] | 0.886 | 0.463 | 232.6 | 15.260 | 3.448 | 1.344 | 0.553 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.009 [0.009, 0.017] | 1.000 | 0.008 | 202.9 | 14.244 | 3.185 | 1.163 | 0.206 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.010 [0.010, 0.019] | 1.000 | 0.009 | 240.4 | 15.505 | 3.467 | 1.266 | 0.224 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.006 [0.007, 0.012] | 1.000 | 0.006 | 111.1 | 10.542 | 2.357 | 0.861 | 0.152 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.006 [0.007, 0.012] | 1.000 | 0.006 | 114.3 | 10.692 | 2.391 | 0.873 | 0.154 |

RMSE_N = sqrt(bias² + var/N)/‖g‖ for an average of N independent groups (relative to the panel gradient g). N=150 is one of our training runs; N=4800 is the proposal's 32 prompts × 150 steps.

## Eq. 2 in closed form (shortest-6, constant baseline, exact q; no resampling)

Expected kept-set update divided by E[q] = K/G: g + Cov(q, r·s)/E[q] − b·E[q·s]/E[q]. Norms relative to ‖g‖, 95% CI over prompts. The G-normalised row is the closed form of the resampled C1 b=0.5 entry above.

| b | reward–length term | baseline term | cos(baseline term, g) | Eq. 2 bias (÷E[q]) | rel. bias (G-normalised) | cosine (G-normalised) |
|---:|---|---|---:|---|---|---:|
| 0 | 0.573 [0.491, 0.685] | 0.000 [0.000, 0.000] | — | 0.573 [0.491, 0.685] | 0.228 [0.182, 0.321] | 0.988 |
| 0.5 | 0.573 [0.491, 0.685] | 1.519 [1.299, 1.772] | -0.955 | 1.029 [0.814, 1.280] | 1.004 [0.841, 1.186] | 0.156 |

## Bias against a stable scale (mean per-prompt ‖g_x‖²)

‖mean g‖ is a poor denominator when prompts share little gradient direction. Here every quantity is relative to the root-mean-square per-prompt gradient. Per-prompt: each prompt's expected update vs its own gradient (Monte Carlo noise subtracted; one prompt per step, as in our training). Shared: the part common to all prompts, from inner products between different prompts (it adds up over steps). ± jackknife SE over prompts. Shared part of the true gradient: 0.385 ± 0.017.

| rule | per-prompt bias | after best rescaling | shared bias | within-prompt var |
|---|---:|---:|---:|---:|
| C0 full, group mean | 0.126 ± 0.001 | 0.000 (×1.14) | 0.049 ± 0.002 | 4.48 |
| C0 full, RLOO | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.001 | 5.85 |
| C0 full, b=0.5 | 0.001 ± 0.006 | 0.001 (×1.00) | 0.000 ± 0.000 | 10.36 |
| C1 shortest-6, kept mean | 0.686 ± 0.012 | 0.608 (×1.67) | 0.280 ± 0.012 | 2.09 |
| C1 shortest-6, b=0.5 | 0.895 ± 0.050 | 0.852 (×0.66) | 0.388 ± 0.032 | 4.59 |
| C2 random-6, kept mean | 0.376 ± 0.000 | 0.000 (×1.60) | 0.145 ± 0.006 | 3.22 |
| C2 random-6, b=0.5 | 0.251 ± 0.001 | 0.005 (×1.33) | 0.096 ± 0.004 | 7.77 |
| C3* exact q, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.01) | 0.007 ± 0.008 | 993.78 |
| C3* exact q, weighted LOO | 0.179 ± 0.031 | 0.153 (×1.10) | 0.059 ± 0.008 | 486.87 |
| C3* exact q, HT-LOO | 1.097 ± 0.607 | 0.694 (×0.46) | 0.191 ± 0.043 | 46942.05 |
| C3 group ECDF, weighted LOO | 0.595 ± 0.014 | 0.571 (×1.25) | 0.231 ± 0.011 | 4.48 |
| C3 group ECDF, b=0.5 | 0.855 ± 0.051 | 0.811 (×0.68) | 0.356 ± 0.030 | 6.92 |
| C4* exact q, cap 10, b=0.5 | 0.612 ± 0.034 | 0.606 (×0.90) | 0.210 ± 0.016 | 24.80 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.863 ± 0.079 | 0.762 (×0.61) | 0.191 ± 0.019 | 35.38 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.854 ± 0.079 | 0.760 (×0.62) | 0.184 ± 0.020 | 34.92 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.013 ± 0.005 | 0.013 (×1.00) | 0.000 ± 0.001 | 30.53 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.012 ± 0.006 | 0.012 (×1.00) | 0.000 ± 0.004 | 36.33 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.008 ± 0.007 | 0.008 (×1.00) | 0.000 ± 0.000 | 16.34 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.008 ± 0.008 | 0.008 (×1.00) | 0.000 ± 0.000 | 16.84 |

Closed form (shortest-6, exact q), same scale:

| b | term | per-prompt | shared |
|---:|---|---:|---:|
| 0 | bias | 0.427 ± 0.026 | 0.081 ± 0.012 |
| 0 | reward_length_term | 0.560 ± 0.030 | 0.221 ± 0.014 |
| 0 | baseline_term | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0 | eq2_bias | 0.560 ± 0.030 | 0.221 ± 0.014 |
| 0.5 | bias | 0.896 ± 0.050 | 0.388 ± 0.032 |
| 0.5 | reward_length_term | 0.560 ± 0.030 | 0.221 ± 0.014 |
| 0.5 | baseline_term | 1.138 ± 0.070 | 0.591 ± 0.038 |
| 0.5 | eq2_bias | 1.009 ± 0.076 | 0.396 ± 0.043 |

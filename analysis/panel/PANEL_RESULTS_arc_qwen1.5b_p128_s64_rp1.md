# Gradient panel results: `arc_qwen1.5b_p128_s64_rp1`

Qwen/Qwen2.5-1.5B-Instruct (rev `989aa798`), frozen. 128 ARC-Challenge train prompts × 64 responses (T=1.0, top-p=0.95, repetition penalty 1, cap 2048), LM-head score sketched to 8192 dims. 20000 groups of 8 resampled per prompt (with replacement). Reward rate 0.702; mean length 49; truncated 0.0%; prompts with mixed rewards 117/128. Longest quarter of each prompt's responses minus the rest: -3.7 pp reward.

Bias is measured against each prompt's own response distribution, so exact-q HT has zero bias by construction; its measured value is the Monte Carlo floor (0.142; independent seed 0.154).

| rule | rel. bias [95% CI over prompts] | cosine | scale-matched err | per-group var | RMSE, N=1 | RMSE, N=20 | RMSE, N=150 | RMSE, N=4800 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 full, group mean | 0.126 [0.124, 0.129] | 1.000 | 0.017 | 670.8 | 25.899 | 5.793 | 2.118 | 0.395 |
| C0 full, RLOO | 0.017 [0.015, 0.021] | 1.000 | 0.017 | 876.1 | 29.599 | 6.619 | 2.417 | 0.428 |
| C0 full, b=0.5 | 0.020 [0.018, 0.026] | 1.000 | 0.020 | 1320.6 | 36.340 | 8.126 | 2.967 | 0.525 |
| C1 shortest-6, kept mean | 0.604 [0.577, 0.691] | 0.848 | 0.530 | 293.9 | 17.155 | 3.881 | 1.525 | 0.653 |
| C1 shortest-6, b=0.5 | 0.711 [0.582, 0.865] | 0.792 | 0.610 | 724.3 | 26.923 | 6.060 | 2.310 | 0.810 |
| C2 random-6, kept mean | 0.376 [0.374, 0.378] | 1.000 | 0.021 | 462.1 | 21.500 | 4.822 | 1.795 | 0.487 |
| C2 random-6, b=0.5 | 0.253 [0.249, 0.255] | 1.000 | 0.024 | 971.9 | 31.176 | 6.976 | 2.558 | 0.516 |
| C3* exact q, b=0.5 | 0.142 [0.117, 0.191] | 0.990 | 0.138 | 52147.5 | 228.358 | 51.063 | 18.646 | 3.299 |
| C3* exact q, weighted LOO | 0.155 [0.121, 0.215] | 0.988 | 0.155 | 43629.7 | 208.877 | 46.707 | 17.055 | 3.019 |
| C3* exact q, HT-LOO | 6.451 [3.353, 9.842] | 0.352 | 0.936 | 66738860.5 | 8169.388 | 1826.742 | 667.059 | 118.091 |
| C3 group ECDF, weighted LOO | 0.510 [0.471, 0.610] | 0.867 | 0.498 | 667.0 | 25.832 | 5.798 | 2.170 | 0.632 |
| C3 group ECDF, b=0.5 | 0.665 [0.536, 0.819] | 0.826 | 0.564 | 1092.2 | 33.055 | 7.420 | 2.779 | 0.818 |
| C4* exact q, cap 10, b=0.5 | 0.464 [0.364, 0.564] | 0.905 | 0.425 | 3193.8 | 56.516 | 12.645 | 4.638 | 0.939 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.773 [0.586, 0.937] | 0.815 | 0.580 | 2862.4 | 53.507 | 11.988 | 4.436 | 1.092 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.768 [0.584, 0.929] | 0.813 | 0.582 | 2376.2 | 48.752 | 10.927 | 4.053 | 1.041 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.033 [0.029, 0.042] | 0.999 | 0.033 | 2936.3 | 54.187 | 12.117 | 4.425 | 0.783 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.039 [0.034, 0.048] | 0.999 | 0.039 | 3753.8 | 61.269 | 13.700 | 5.003 | 0.885 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.024 [0.022, 0.031] | 1.000 | 0.024 | 1846.2 | 42.967 | 9.608 | 3.508 | 0.621 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.025 [0.023, 0.033] | 1.000 | 0.025 | 1928.5 | 43.915 | 9.820 | 3.586 | 0.634 |

RMSE_N = sqrt(bias² + var/N)/‖g‖ for an average of N independent groups (relative to the panel gradient g). N=150 is one of our training runs; N=4800 is the proposal's 32 prompts × 150 steps.

## Eq. 2 in closed form (shortest-6, constant baseline, exact q; no resampling)

Expected kept-set update divided by E[q] = K/G: g + Cov(q, r·s)/E[q] − b·E[q·s]/E[q]. Norms relative to ‖g‖, 95% CI over prompts. The G-normalised row is the closed form of the resampled C1 b=0.5 entry above.

| b | reward–length term | baseline term | cos(baseline term, g) | Eq. 2 bias (÷E[q]) | rel. bias (G-normalised) | cosine (G-normalised) |
|---:|---|---|---:|---|---|---:|
| 0 | 3.129 [2.049, 3.004] | 0.000 [0.000, 0.000] | — | 3.129 [2.049, 3.004] | 2.261 [1.497, 2.208] | 0.610 |
| 0.5 | 3.129 [2.049, 3.004] | 2.312 [1.542, 2.119] | -0.430 | 0.968 [0.705, 1.113] | 0.711 [0.582, 0.861] | 0.792 |

## Bias against a stable scale (mean per-prompt ‖g_x‖²)

‖mean g‖ is a poor denominator when prompts share little gradient direction. Here every quantity is relative to the root-mean-square per-prompt gradient. Per-prompt: each prompt's expected update vs its own gradient (Monte Carlo noise subtracted; one prompt per step, as in our training). Shared: the part common to all prompts, from inner products between different prompts (it adds up over steps). ± jackknife SE over prompts. Shared part of the true gradient: 0.046 ± 0.020.

| rule | per-prompt bias | after best rescaling | shared bias | within-prompt var |
|---|---:|---:|---:|---:|
| C0 full, group mean | 0.125 ± 0.001 | 0.000 (×1.14) | 0.006 ± 0.003 | 5.92 |
| C0 full, RLOO | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.000 | 7.73 |
| C0 full, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.000 | 12.15 |
| C1 shortest-6, kept mean | 0.663 ± 0.012 | 0.601 (×1.54) | 0.014 ± 0.020 | 2.66 |
| C1 shortest-6, b=0.5 | 0.699 ± 0.019 | 0.696 (×0.92) | 0.035 ± 0.016 | 6.61 |
| C2 random-6, kept mean | 0.375 ± 0.000 | 0.000 (×1.60) | 0.017 ± 0.008 | 4.21 |
| C2 random-6, b=0.5 | 0.250 ± 0.000 | 0.000 (×1.33) | 0.012 ± 0.005 | 9.11 |
| C3* exact q, b=0.5 | 0.016 ± 0.073 | 0.014 (×1.01) | 0.000 ± 0.005 | 517.87 |
| C3* exact q, weighted LOO | 0.089 ± 0.027 | 0.085 (×1.03) | 0.003 ± 0.009 | 433.16 |
| C3* exact q, HT-LOO | 1.582 ± 0.181 | 0.845 (×0.29) | 0.369 ± 0.094 | 664022.73 |
| C3 group ECDF, weighted LOO | 0.569 ± 0.013 | 0.560 (×1.14) | 0.007 ± 0.031 | 6.12 |
| C3 group ECDF, b=0.5 | 0.654 ± 0.021 | 0.646 (×0.88) | 0.033 ± 0.016 | 10.13 |
| C4* exact q, cap 10, b=0.5 | 0.428 ± 0.015 | 0.425 (×0.95) | 0.027 ± 0.009 | 30.89 |
| C4 KM (window 20 groups), cap 10, b=0.5 | 0.679 ± 0.031 | 0.621 (×0.74) | 0.046 ± 0.015 | 27.35 |
| C4 KM (window 160 groups), cap 10, b=0.5 | 0.679 ± 0.030 | 0.630 (×0.75) | 0.046 ± 0.015 | 22.58 |
| C5 ε=0.2, marginal π (exact q), b=0.5 | 0.000 ± 0.002 | 0.000 (×1.00) | 0.000 ± 0.001 | 28.23 |
| C5 ε=0.2, group-conditional, b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.001 ± 0.001 | 36.36 |
| C5 ε=0.5, marginal π (exact q), b=0.5 | 0.000 ± 0.000 | 0.000 (×1.00) | 0.000 ± 0.000 | 17.38 |
| C5 ε=0.5, group-conditional, b=0.5 | 0.000 ± 0.006 | 0.000 (×1.00) | 0.000 ± 0.000 | 18.20 |

Closed form (shortest-6, exact q), same scale:

| b | term | per-prompt | shared |
|---:|---|---:|---:|
| 0 | bias | 0.996 ± 0.043 | 0.209 ± 0.017 |
| 0 | reward_length_term | 1.240 ± 0.061 | 0.293 ± 0.024 |
| 0 | baseline_term | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0 | eq2_bias | 1.240 ± 0.061 | 0.293 ± 0.024 |
| 0.5 | bias | 0.698 ± 0.019 | 0.035 ± 0.016 |
| 0.5 | reward_length_term | 1.240 ± 0.061 | 0.293 ± 0.024 |
| 0.5 | baseline_term | 0.788 ± 0.028 | 0.221 ± 0.012 |
| 0.5 | eq2_bias | 0.766 ± 0.028 | 0.069 ± 0.017 |

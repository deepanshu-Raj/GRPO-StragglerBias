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

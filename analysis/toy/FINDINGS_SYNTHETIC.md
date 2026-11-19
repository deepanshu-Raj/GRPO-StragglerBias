# SYNTHETIC findings: straggler-dropping bias and weighting (toy models only)

**Everything in this file is synthetic** (toy policies with known length distributions). None of it is a GSM8K, training, or timing result. Regenerate with `python analysis/toy/run_findings.py`. Generated at commit `3c30172` with G=8, K=6, eps=0.2, cap=10.

## 1. Exact enumeration (discrete SYNTHETIC model; no Monte Carlo noise)

Types (p, length, reward): (.30, 2, 1), (.20, 3, 1), (.15, 1, 0), (.30, 7, 0), (.05, 12, 1). Softmax scores s = e_k - p. Exact tie-aware q per type: 0.9918, 0.8868, 1.0000, 0.4145, 0.0154. G=8, K=6, eps=0.2, cap=10. Expectations are sums over all 495 distinguishable shortest-K outcomes.

| condition | rel. bias  \|E[est]-g\|/\|g\| | cosine | exact tr(Var)/\|g\|^2 |
|---|---:|---:|---:|
| C0 group-mean /G | 0.1250 | 1.00000 | 0.25 |
| C0 RLOO /G | 0.0000 | 1.00000 | 0.33 |
| C1 shortest-6, kept-mean /K | 0.3802 | 0.93859 | 0.37 |
| C1 shortest-6, kept-mean /G | 0.4947 | 0.93859 | 0.21 |
| C2 random-6, kept-mean /K | 0.1667 | 1.00000 | 0.33 |
| C3* exact-q HT, b=0 /G | 0.0000 | 1.00000 | 9.26 |
| C3* exact-q HT, b=0.5 /G | 0.0000 | 1.00000 | 2.59 |
| C3* exact-q, weighted LOO /G | 0.0853 | 0.99835 | 3.31 |
| C3* exact-q, HT-LOO /G | 0.2323 | 0.97341 | 190.88 |
| C3 group-ECDF, weighted LOO /G | 0.1255 | 0.99362 | 0.64 |
| C3 group-ECDF, b=0 /G | 0.2168 | 0.97853 | 0.76 |
| C4-exact-q cap 10, b=0 /G | 0.1834 | 0.98318 | 0.89 |
| C4-exact-q cap 10, weighted LOO /G | 0.1184 | 0.99519 | 0.68 |
| C5 exact-pi, b=0 /G | 0.0000 | 1.00000 | 1.37 |
| C5 exact-pi, weighted LOO /G | 0.0638 | 0.99911 | 0.74 |
| C5 exact-pi, HT-LOO /G | 0.0473 | 0.99902 | 0.79 |
| C5 with plain q (WRONG), b=0 /G | 2.7657 | 0.41844 | 131.96 |
| C5 exact-pi, b=0.5 /G | 0.0000 | 1.00000 | 0.58 |
| C5 group-conditional (online_wait), b=0.5 /G | 0.0000 | 1.00000 | 0.90 |

The two C5 rows with b=0.5 compare the proposal's marginal weighting (1/pi with pi = eps + (1-eps) q, needs q) with the group-conditional weighting used in `online_wait.py` (weight 1/eps on the realized dropped responses of a waited step, no q needed). Both are exactly unbiased with a constant baseline; see derivation.md §7.

### 1b. eps-wait: exact variance of the two unbiased weightings (b = 0.5)

Same 5-type model. Full-group (C0, b=0.5) exact tr(Var)/\|g\|^2 = 0.263.

| eps | marginal pi: rel. bias | marginal pi: tr(Var)/\|g\|^2 | group-conditional: rel. bias | group-conditional: tr(Var)/\|g\|^2 |
|---:|---:|---:|---:|---:|
| 0.2 | 5.2e-16 | 0.576 | 4.8e-16 | 0.898 |
| 0.5 | 5.8e-16 | 0.396 | 5.1e-16 | 0.421 |
| 0.8 | 4.9e-16 | 0.306 | 5.7e-16 | 0.302 |

## 2. Continuous toy, Monte Carlo (2,000,000 groups, seed 0)

Same model as `toy_bias_check.py` (types p=(.30,.25,.15,.30), r=(1,1,0,0), lognormal lengths with medians 150/300/120/700, sigma=.35), computed with the library (`weighted_advantages`). `C3*` = exact (oracle) q. The C5 coin is per simulated group.

**Caveat:** in this model exact 1/q has infinite variance (Section 3), so for uncapped HT/LOO rows the sample variance (and any std/sqrt(N) standard error) is not a population quantity; it grows with N. The bias column still converges (finite mean), but slowly.

| condition | rel. bias | cosine | sample tr(Var)/\|g\|^2 (N-dependent if uncapped) |
|---|---:|---:|---:|
| C0 group-mean /G | 0.1249 | 1.00000 | 0.23 |
| C0 RLOO /G | 0.0009 | 1.00000 | 0.30 |
| C1 shortest-6, kept-mean /K | 0.4402 | 0.91879 | 0.34 |
| C2 random-6, kept-mean /K | 0.1665 | 1.00000 | 0.30 |
| C3* true-q HT, b=0 /G | 0.0011 | 1.00000 | 0.75 |
| C3* true-q HT, b=0.5 /G | 0.0045 | 1.00000 | 7.72 |
| C3* true-q, weighted LOO /G | 0.1365 | 0.99594 | 7.36 |
| C3* true-q, HT-LOO /G | 0.0408 | 0.99972 | 7.68 |
| C3 group-ECDF, weighted LOO /G | 0.3770 | 0.95323 | 0.37 |
| C3 group-ECDF, b=0 /G | 0.0285 | 0.99973 | 0.73 |
| C4-oracle-q cap 10, b=0 /G | 0.0007 | 1.00000 | 0.74 |
| C4-oracle-q cap 10, weighted LOO /G | 0.1927 | 0.99134 | 0.74 |
| C5 true-pi, b=0 /G | 0.0012 | 1.00000 | 0.71 |
| C5 true-pi, weighted LOO /G | 0.1067 | 0.99755 | 0.68 |
| C5 true-pi, HT-LOO /G | 0.0132 | 0.99997 | 0.74 |
| C5 with plain q (WRONG), b=0 /G | 0.0598 | 0.99877 | 71.96 |

## 3. Infinite variance of exact HT weights

For continuous lengths with unbounded support and K = G-2, q(L) ~ C(G-1,2)(1-F(L))^2 as F -> 1, so E[1/q] = infinity and P(w > t | kept) ~ t^(-3/2): finite mean, infinite variance (docs/derivation.md §4). Sample variance on growing prefixes of Section 2:

| condition | N=10,000 | N=100,000 | N=1,000,000 |
|---|---:|---:|---:|
| C3* true-q HT, b=0.5 /G | 4.17 | 4.15 | 10.81 |
| C3* true-q, weighted LOO /G | 1.94 | 3.21 | 10.34 |
| C4-oracle-q cap 10, b=0 /G | 0.74 | 0.74 | 0.74 |

Capped weights (C4) have bounded variance; the uncapped rows drift upward.

## 4. Mechanism of the LOO bias (continuous toy)

Given i is kept, S\i is the K-1 shortest of the other G-1 and i is kept iff L_i < T (T = K-th shortest of the others), so b_{-i} depends on the others only and the bias of the LOO-baselined HT estimator is -E[b_{-i} g(T)] = -Cov(b_{-i}, g(T)) with g(T) = E[1{L<T} s / q(L)] and E[g(T)] = 0. Predicted (numerical integral over 2,000,000 simulated 'other' sets) vs Monte Carlo bias from Section 2:

| baseline | predicted bias vector | MC bias vector | E[g(T)] (should be 0) |
|---|---|---|---|
| weighted LOO | (-0.0143, -0.0078, -0.0072, +0.0293) | (-0.0147, -0.0077, -0.0072, +0.0297) | (+0.0000, +0.0001, +0.0000, -0.0001) |
| HT-LOO | (-0.0037, -0.0027, -0.0018, +0.0082) | (-0.0042, -0.0028, -0.0019, +0.0089) | (+0.0000, +0.0001, +0.0000, -0.0001) |

## 5. Calibration of estimated q vs known F

Online simulation: 64 prompts/step, G=8, K=6, KM window 20 steps, 20 warm-up + 60 evaluated steps, seeds [0, 1, 2]; mean (half-range over seeds). Families and metrics are defined in `src/grpo_straggler_bias/synthetic_calibration.py`. `ratio_u` = E[1{kept} w | true quantile u in bin] (1 = calibrated HT weight); `bias_tail` = relative bias of the HT estimate of P(u > 0.75); `oracle` = exact q (isolates cap bias); `c4_km_oracle_scale` normalises by the true per-prompt scale (diagnostic only).

### cap = 10.0

| family | estimator | mae | bias_tail | bias_mean_u | ratio_u0.5-0.75 | ratio_u0.9-1.0 |
|---|---|---:|---:|---:|---:|---:|
| scale | oracle | +0.000 (0.000) | -0.211 (0.037) | -0.100 (0.015) | +0.999 (0.006) | +0.479 (0.021) |
| scale | c4_km | +0.077 (0.002) | -0.411 (0.010) | -0.146 (0.002) | +1.101 (0.005) | +0.241 (0.014) |
| scale | c4_km_oracle_scale | +0.002 (0.000) | -0.217 (0.016) | -0.103 (0.003) | +0.999 (0.004) | +0.475 (0.011) |
| scale | pooled_uncensored | +0.079 (0.002) | -0.340 (0.018) | -0.098 (0.006) | +1.151 (0.009) | +0.277 (0.012) |
| scale | group_ecdf | +0.079 (0.002) | -0.670 (0.013) | -0.299 (0.003) | +0.978 (0.003) | +0.081 (0.005) |
| shape_sigma | oracle | +0.000 (0.000) | -0.171 (0.023) | -0.082 (0.010) | +1.003 (0.005) | +0.524 (0.037) |
| shape_sigma | c4_km | +0.088 (0.002) | -0.423 (0.003) | -0.130 (0.005) | +1.158 (0.014) | +0.209 (0.012) |
| shape_sigma | c4_km_oracle_scale | +0.034 (0.001) | -0.209 (0.007) | -0.085 (0.002) | +1.058 (0.004) | +0.344 (0.025) |
| shape_sigma | pooled_uncensored | +0.097 (0.002) | -0.249 (0.008) | +0.020 (0.005) | +1.369 (0.015) | +0.274 (0.023) |
| shape_sigma | group_ecdf | +0.080 (0.001) | -0.659 (0.009) | -0.295 (0.003) | +0.981 (0.003) | +0.087 (0.005) |
| shape_mixture | oracle | +0.000 (0.000) | -0.188 (0.010) | -0.094 (0.002) | +0.998 (0.003) | +0.502 (0.010) |
| shape_mixture | c4_km | +0.073 (0.001) | -0.372 (0.008) | -0.135 (0.003) | +1.108 (0.004) | +0.246 (0.009) |
| shape_mixture | c4_km_oracle_scale | +0.065 (0.002) | -0.197 (0.012) | -0.065 (0.006) | +1.092 (0.009) | +0.391 (0.030) |
| shape_mixture | pooled_uncensored | +0.077 (0.001) | -0.270 (0.015) | -0.064 (0.005) | +1.191 (0.003) | +0.280 (0.002) |
| shape_mixture | group_ecdf | +0.080 (0.001) | -0.664 (0.006) | -0.300 (0.003) | +0.978 (0.003) | +0.083 (0.003) |

### cap = None

| family | estimator | mae | bias_tail | bias_mean_u | ratio_u0.5-0.75 | ratio_u0.9-1.0 |
|---|---|---:|---:|---:|---:|---:|
| scale | oracle | +0.000 (0.000) | +0.062 (0.180) | +0.034 (0.085) | +0.999 (0.006) | +1.157 (0.415) |
| scale | c4_km | +0.077 (0.002) | -0.287 (0.006) | -0.086 (0.002) | +1.114 (0.007) | +0.399 (0.020) |
| scale | c4_km_oracle_scale | +0.002 (0.000) | -0.059 (0.025) | -0.026 (0.012) | +0.999 (0.004) | +0.872 (0.060) |
| scale | pooled_uncensored | +0.079 (0.002) | +0.160 (0.233) | +0.144 (0.108) | +1.193 (0.005) | +1.043 (0.406) |
| scale | group_ecdf | +0.079 (0.002) | -0.670 (0.013) | -0.299 (0.003) | +0.978 (0.003) | +0.081 (0.005) |
| shape_sigma | oracle | +0.000 (0.000) | +0.015 (0.056) | +0.008 (0.028) | +1.003 (0.005) | +0.978 (0.173) |
| shape_sigma | c4_km | +0.088 (0.002) | -0.242 (0.032) | -0.039 (0.018) | +1.193 (0.012) | +0.396 (0.038) |
| shape_sigma | c4_km_oracle_scale | +0.034 (0.001) | +0.029 (0.036) | +0.028 (0.018) | +1.058 (0.004) | +0.874 (0.046) |
| shape_sigma | pooled_uncensored | +0.097 (0.002) | +1.178 (0.360) | +0.756 (0.145) | +1.691 (0.044) | +1.763 (0.314) |
| shape_sigma | group_ecdf | +0.080 (0.001) | -0.659 (0.009) | -0.295 (0.003) | +0.981 (0.003) | +0.087 (0.005) |
| shape_mixture | oracle | +0.000 (0.000) | +0.084 (0.054) | +0.038 (0.029) | +0.998 (0.003) | +1.183 (0.148) |
| shape_mixture | c4_km | +0.073 (0.001) | -0.211 (0.035) | -0.061 (0.014) | +1.112 (0.006) | +0.492 (0.094) |
| shape_mixture | c4_km_oracle_scale | +0.065 (0.002) | +0.080 (0.051) | +0.067 (0.028) | +1.092 (0.009) | +1.054 (0.128) |
| shape_mixture | pooled_uncensored | +0.077 (0.001) | +2.415 (2.749) | +1.235 (1.345) | +1.212 (0.010) | +6.305 (6.541) |
| shape_mixture | group_ecdf | +0.080 (0.001) | -0.664 (0.006) | -0.300 (0.003) | +0.978 (0.003) | +0.083 (0.003) |

_Runtime: 17 s._

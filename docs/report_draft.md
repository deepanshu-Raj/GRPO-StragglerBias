# Don't Wait for the Slowest, Don't Trust the Fastest: Straggler-Dropping Bias in GRPO

*Final-report draft (CMSC 35428). Aniket Agrawal, Tipireddy Shiva Rama Krishna Reddy,
Deepanshu Raj. Every number is copied from a committed result file, cited in brackets.*

## Abstract

GRPO waits for all G sampled responses per prompt, so a few long responses set the step
time. A tempting shortcut, borrowed from K-sync SGD, keeps the K responses that finish first.
We show that this rule changes the GRPO gradient estimator whenever response length is
related to reward or to the score. We derive the bias, and show that inverse-probability
(Horvitz–Thompson, HT) weighting removes it exactly only under a constant baseline and the
true marginal keep probability. We identify three failure modes of the proposed corrections:
a biased leave-one-out baseline, infinite-variance weights, and miscalibrated keep
probabilities estimated from censored lengths. On GSM8K with Qwen2.5-1.5B-Instruct,
shortest-6 selection changes the realized gradient direction far more than random-6 does
(cosine 0.56 vs 0.88–0.95), although mean reward barely moves. Downstream accuracy after 150
training groups is indistinguishable across rules. A gradient panel (64 prompts × 32
responses) measures bias and variance separately. Shortest-6 with the constant baseline
b = 0.5 has relative bias 1.01, and its expected update is nearly orthogonal to the true
gradient (cosine 0.15), mostly because of the baseline term of the bias. ε-wait is unbiased
within Monte Carlo error, and its extra noise falls below shortest-6's bias after about 60
groups. No wall-clock savings are measured: all responses are generated before selection.

## 1. Introduction

* Long-tailed rollout lengths and synchronous GRPO; the K-of-G shortcut (proposal §1).
* The K-sync assumption that runtime is independent of the gradient fails because runtime
  ≈ length.
* Contributions:
  1. exact keep probabilities and bias decomposition, including token-count ties;
  2. conditions for unbiased correction, and three failure modes;
  3. a group-conditional ε-wait estimator that needs no keep-probability model;
  4. GSM8K measurements on matched rollouts, a gradient panel, and training runs.

## 2. Related work

Reuse the proposal paragraph (stragglers in distributed SGD; length effects in reasoning RL;
long-tail rollout systems; selection-bias correction).

## 3. Theory (docs/derivation.md)

**Setup.** For a prompt x, responses y_i ~ π_θ are i.i.d., with length L_i ~ F, reward r_i
and score s_i = ∇log π_θ(y_i), E[s] = 0.

**Keep probability.** Under shortest-K a response is kept with
q(L) = P[Bin(G−1, F(L)) ≤ K−1]. With ties broken uniformly at random, the exact form is
q(l) = Σ_{a,t} Mult(a, t, ·) · clip((K−a)/(t+1), 0, 1). It satisfies E[q] = K/G, and at a length
cap q > 0 where the naive formula gives 0. [`tests/test_keep_prob.py`]

**Bias (Eq. 2).** For a constant baseline b, the kept-set estimator has bias
Cov(q, r·s)/E[q] − b·E[q·s]/E[q]: a reward–length term plus a baseline term that pushes
probability toward rarely-kept responses.

**HT correction.** (1/G)·Σ_kept (r_i − b)s_i/π_i is unbiased if (i) π_i is the true marginal
inclusion probability of the rule actually run, (ii) π > 0 (positivity), (iii) b is constant,
and (iv) the denominator is the constant G. All four are verified by exact enumeration.
[`tests/test_weights.py`]

**Failure modes.**
1. *Group baselines.* The proposal's weighted leave-one-out baseline has bias
   −Cov(b₋ᵢ, g(T)), with g(T) = E[1{L<T}·s/q(L)] and T the K-th shortest of the other
   responses. The formula matches Monte Carlo to ~3 decimals. [FINDINGS §4]
2. *Tail weights.* As F → 1, q ≈ C(G−1, G−K)(1−F)^{G−K}, so exact 1/q has infinite variance
   (tail ∝ t^{−3/2}). Uncapped Monte Carlo variances grow with N. [FINDINGS §3]
3. *Estimated q.* Normalising by the ⌈K/2⌉-th shortest length and pooling across prompts
   miscalibrates q even in a pure scale family. Capping (w ≤ 10) adds bias in the tail.
   [derivation §10]
4. *Deadlines.* A fixed time deadline gives π = 0 for long responses, so no reweighting can
   recover them.

**ε-wait.** With probability ε the step waits for everything:
* *Marginal π.* Weighting by 1/(ε + (1−ε)q) is unbiased.
* *Group-conditional.* Weighting the would-be-dropped responses of a waited step by 1/ε is
  unbiased *conditionally on the group* and needs no q.
* *Error behaviour.* Its error is zero-mean with RMS ∝ √((1−ε)/ε), whereas shortest-K's error
  is systematic. Over N groups the biased error grows ∝ N and the unbiased noise ∝ √N.
  [derivation §7b]

**Scale factors.** At equal direction, C0 with a group-mean baseline is scaled by 7/8 and
random-6 with a kept-mean baseline by 5/6 (or 5/8 with a constant-G denominator). Relative
errors must be scale-matched or reported alongside cosine. [derivation §9]

## 4. Experimental setup

* **Model and data:** Qwen2.5-1.5B-Instruct (pinned revision), GSM8K, P2 prompt with one
  worked example, T = 1.0, top-p = 0.95, binary correctness reward.
* **Training:** Dr. GRPO (constant G = 8 denominator; dropped rows kept with zero
  advantage), 150 optimizer steps with one prompt each, lr 1e-6, seed 42, 2048-token cap, one
  H100 [EXP.md]. Conditions: C0 full group; C1 shortest-6; C2 random-6; C5 ε-wait with
  ε = 0.5 and group-conditional weights. Two baseline variants: group/kept mean
  (exploratory) and constant b = 0.5 (confirmatory).
* **Offline diagnostics:** 40 pilot groups, frozen model, LM-head gradients. C3/C4 HT use q
  estimated from 20 calibration groups.
* **Gradient panel (this report):** 64 GSM8K train prompts × 32 responses (2,048 responses;
  T = 1.0, top-p = 0.95, 1,024-token cap, 1.3% truncated), frozen model, generated locally on
  an Apple M1. The LM-head score of the exact sampled token ids is sketched to 8,192 dims with
  a Kronecker Gaussian projection, checked against CPU float32 autograd (two longest responses in each of 9 prompts, from
  early, late and post-crash parts of the run: worst relative error 0.73%). Groups of 8
  are resampled with replacement (20,000 per prompt) from each prompt's responses, so the
  population is known exactly and an exact-q (oracle) HT is available. Its measured bias is
  the Monte Carlo floor (0.039; 0.034 with an independent seed).
  [`analysis/panel/PANEL_RESULTS_qwen1.5b_p64_s32.md`]
* **Evaluation:** 1,191 held-out GSM8K test questions, greedy decoding, paired bootstrap.

**Deviations from the proposal:** 1.5B model instead of 0.5B; 2048 cap; 1 prompt per step ×
150 steps instead of 32 × 300; one seed instead of three; C5 with ε = 0.5 and
group-conditional weights; C3/C4 offline only.

## 5. Results

**5.1 What is dropped.**
* Pilot (40 prompts): Long2 − Short6 = −14.6 pp [−24.2, −4.6].
* Training rollouts (300 groups): −0.1 pp [−3.9, +3.8]. The lowest reward rate is at
  length rank 1 or 2.
* All conditions drift by +8 to +16 tokens over 150 steps.
* [`analysis/real/ROLLOUT_DIAGNOSTICS.md`; fig1]

**5.2 Matched-rollout discrepancy.**
* Cosine with the full-group gradient (kept-mean baseline, 40 groups): shortest-6 0.56;
  random-6 0.88–0.95 over 11 masks.
* With b = 0.5 (20 groups): 0.84 vs 0.92.
* Mean reward shift −0.03 pp, but 17 of 106 informative groups lose their signal.
* [EXP.md; fig2]

**5.3 Estimated-q corrections.**
* Pooled and KM HT produce near-uniform weights (max 3.8 and 2.4; ESS 5.75 and 5.86 of 6),
  and barely change shortest-6 (cosine 0.82 and 0.85 vs 0.84). [fig3]
* On real training lengths, KM is calibrated in aggregate (E[kept·w] = 1.01, 0.98) but
  over-predicts mid-range q. The uncensored pooled ECDF assigns q = 0 to new extremes.
  [fig7]

**5.4 Gradient panel.** Relative bias ‖E[est] − g‖/‖g‖ with 95% CI over prompts; per-group
variance tr Var/‖g‖²; RMSE_N = √(bias² + var/N). [`analysis/panel/PANEL_RESULTS_qwen1.5b_p64_s32.md`;
fig8, fig10]

| rule | rel. bias [95% CI] | cosine | per-group var | RMSE N=150 | RMSE N=4800 |
|---|---|---:|---:|---:|---:|
| C0 full, b = 0.5 | 0.008 [0.007, 0.013] | 1.000 | 59.9 | 0.632 | 0.112 |
| C1 shortest-6, kept mean | 0.664 [0.614, 0.707] | 0.923 | 13.2 | 0.727 | 0.666 |
| C1 shortest-6, b = 0.5 | 1.007 [0.796, 1.233] | 0.149 | 30.9 | 1.105 | 1.011 |
| C2 random-6, b = 0.5 | 0.254 [0.251, 0.256] | 1.000 | 43.5 | 0.595 | 0.271 |
| C3* exact q, b = 0.5 | 0.039 (MC floor) | 0.999 | 1,580 | 3.246 | 0.575 |
| C3* exact q, weighted LOO | 0.132 [0.098, 0.168] | 0.998 | 849 | 2.383 | 0.441 |
| C4* exact q, cap 10 | 0.514 [0.404, 0.667] | 0.913 | 149 | 1.120 | 0.543 |
| C4 KM (window 20), cap 10 | 0.607 [0.486, 0.957] | 0.806 | 224 | 1.364 | 0.644 |
| C5 ε = 0.5, group-conditional | 0.010 [0.009, 0.016] | 1.000 | 91.5 | 0.781 | 0.138 |
| C5 ε = 0.2, group-conditional | 0.013 [0.012, 0.023] | 1.000 | 187 | 1.116 | 0.198 |

* **Known scale factors are recovered.** C0 with a group-mean baseline: 0.127 (theory 1/8);
  random-6: 0.377 with a kept-mean baseline (theory 3/8) and 0.254 with b = 0.5 (theory 1/4).
  Their scale-matched errors are ≤ 0.007, so these rules change only the step size.
* **Shortest-6 changes the direction.** Its scale-matched error is 0.38 (kept mean) and 0.99
  (b = 0.5). With b = 0.5, Eq. 2 in closed form (exact q, no resampling) gives a reward–length
  term of 0.50 [0.40, 0.67]‖g‖ and a baseline term of 1.46 [1.17, 1.77]‖g‖ with cosine −0.93
  to g: the "be kept" direction E[q·s] is aligned with g, so −b·E[q·s] points against it.
  This is consistent with long responses being less often correct (−9.2 pp, longest quarter
  vs the rest). The
  closed form (1.005, cosine 0.157) matches the resampled estimate (1.007, 0.149). [fig10]
* **The failure modes appear on real gradients.**
  * Weighted LOO is biased even with exact q: 0.132, more than 3× the Monte Carlo floor.
  * Exact 1/q is very noisy: per-group variance 1,580 vs 31 for shortest-6.
  * Capping at 10 costs 0.51 of bias with exact q. KM estimation adds only a little on top
    (0.61), so the cap, not the q estimate, dominates C4's error.
  * HT-LOO: 0.333 [0.198, 0.604] with per-group variance 18,937, so its bias is only loosely
    resolved at 20,000 resamples.
* **ε-wait is unbiased and moderately noisy.** Both ε-wait variants are at the Monte Carlo
  floor. Setting RMSE equal, group-conditional ε = 0.5 beats shortest-6 (b = 0.5) once more
  than ~60 groups are averaged (~180 against the kept-mean variant); ε = 0.2 needs ~150 (~390).
  Exact-q HT needs ~1,500 (~3,600). ε-wait has lower bias and lower variance than C4 KM at
  every N. [crossovers computed from `summary.json`]
* **Power.** At N = 150 groups (one of our training runs) every rule has relative RMSE
  ≥ 0.45 (full-group with b = 0.5: 0.63), i.e. noise of the order of the gradient itself.
  This is consistent with the absence of accuracy differences in 5.5.

**5.5 Downstream accuracy.**
* Paired differences vs full-group (pp, 95% CI): shortest-6 −0.42 [−2.02, +1.26];
  random-6 −0.76 [−2.35, +0.84]; ε-wait −0.50 [−2.18, +1.09].
* Full-group vs pretrained: +1.76 [+0.17, +3.36].
* [`results/metrics/gsm8k_confirmatory_paired_comparison_*.json`; fig5]

**5.6 Simulated time savings (not measured).** Decode-iteration proxy on real lengths
[`analysis/real/SIMULATED_WAIT.md`; fig9].
* Training lengths: 23% [21, 26] at B = 1 rising to 44% [29, 53] at B = 128 prompts per step.
* i.i.d.-exponential model: 55–59%.
* Pilot lengths with a 512 cap: 36% → 0%.
* The proposal's H4 (smaller savings at batch level) holds only when the length cap binds.

## 6. Discussion

* Finite-sample discrepancy on one batch is not bias. The panel separates the two. On
  matched rollouts with b = 0.5, shortest-6 had cosine 0.84 with the full-group gradient
  (5.2), but its *expected* update has cosine 0.15 with the true gradient (5.4). The two
  estimates share the same responses, so their noise is shared and inflates the matched
  cosine.
* At 150 training groups even full-group GRPO improves accuracy by only ~1.8 pp. Differences
  between selection rules are expected to be far below what 1,191 questions can resolve.
  "No detectable difference" is a statement about power, not about the absence of bias.
* Practical correction: ε-wait with group-conditional weights is unbiased without modelling
  q. Its cost is waiting for all responses in a fraction ε of steps.

## 7. Limitations

* One model and seed; 150 training groups; LM-head gradients only.
* The panel uses a frozen model and empirical populations of S = 32 responses per prompt, so
  the smallest keep probabilities (and the largest 1/q weights) are those of a 32-point
  distribution. It used a 1,024-token cap (training used 2,048). On Apple MPS, 224 of the 2,048
  responses (14 chunks, 12 prompts) came from a chunk re-drawn after a NaN sampling error, and
  one prompt's scores were computed on CPU in fp32 after fp16 overflow.
  [`docs/gradient_panel.md`]
* The q estimates use pooled normalised lengths.
* **No measured time savings.** All responses were generated in every condition, and the
  model-based ≈45% figure from the proposal is not a measurement.

## Reproducibility

`pytest -q` (fast), `pytest -m slow`, `analysis/toy/run_findings.py`,
`analysis/real/rollout_diagnostics.py`, `analysis/panel/{generate,verify_sketch,analyze}_panel.py`,
`analysis/poster/make_figures.py`, and Deepanshu's `scripts/` (EXP.md).

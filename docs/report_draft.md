# Don't Wait for the Slowest, Don't Trust the Fastest: Straggler-Dropping Bias in GRPO

*Final-report draft (CMSC 35428). Aniket Agrawal, Tipireddy Shiva Rama Krishna Reddy,
Deepanshu Raj. Every number is copied from a committed result file, cited in brackets.
⟨PANEL⟩ marks the slots to fill from `analysis/panel/PANEL_RESULTS_*.md` once the gradient
panel finishes.*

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
training groups is indistinguishable across rules. ⟨PANEL: one sentence on measured bias vs
variance.⟩ No wall-clock savings are measured: all responses are generated before selection.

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
* **Gradient panel (this report):** ⟨PANEL: N prompts × S responses⟩. Exact sampled token ids;
  LM-head score sketched to 8,192 dims with a Kronecker Gaussian projection, verified against
  autograd. Groups of 8 are resampled with replacement from each prompt's responses, so the
  population is known exactly and an exact-q (oracle) HT is available.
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

**5.4 Gradient panel.** ⟨PANEL: table of relative bias [CI], cosine, per-group variance, and
RMSE at N = 1, 20, 150, 4800 for each rule; fig8; the crossover between shortest-6 and the
unbiased rules.⟩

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

* Finite-sample discrepancy on one batch is not bias. The panel separates the two.
* At 150 training groups even full-group GRPO improves accuracy by only ~1.8 pp. Differences
  between selection rules are expected to be far below what 1,191 questions can resolve.
  "No detectable difference" is a statement about power, not about the absence of bias.
* Practical correction: ε-wait with group-conditional weights is unbiased without modelling
  q. Its cost is waiting for all responses in a fraction ε of steps.

## 7. Limitations

* One model and seed; 150 training groups; LM-head gradients only.
* The panel uses a frozen model and empirical populations of size S.
* The q estimates use pooled normalised lengths.
* **No measured time savings.** All responses were generated in every condition, and the
  model-based ≈45% figure from the proposal is not a measurement.

## Reproducibility

`pytest -q` (fast), `pytest -m slow`, `analysis/toy/run_findings.py`,
`analysis/real/rollout_diagnostics.py`, `analysis/panel/{generate,verify_sketch,analyze}_panel.py`,
`analysis/poster/make_figures.py`, and Deepanshu's `scripts/` (EXP.md).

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
training groups is indistinguishable across rules. A gradient panel (128 prompts × 64
responses; a smaller 64 × 32 run agrees) measures bias and variance separately. Shortest-6
with the constant baseline b = 0.5 has relative bias 1.00, and its expected update is nearly
orthogonal to the true gradient (cosine 0.16), mostly because of the baseline term of the
bias. ε-wait is unbiased within Monte Carlo error, and its extra noise falls below
shortest-6's bias after about 80 groups. No wall-clock savings are measured: all responses are generated before selection.

## 1. Introduction

Group Relative Policy Optimization (GRPO; Shao et al., 2024) samples a group of G responses
for each prompt and computes advantages relative to the group. The step cannot finish until
the last response has finished decoding. Response lengths are long-tailed, so a few long
responses decide how long each step takes. An obvious shortcut is the K-sync idea from
distributed SGD (Chen et al., 2016; Dutta et al., 2018): keep the first K responses that
finish and drop the rest.

The analysis behind K-sync SGD assumes that how fast a worker finishes is independent of what
it computed. That assumption fails for rollouts. A slow response is a long response, and
length is related both to whether the answer is correct and to the direction of the
response's score ∇log π. Dropping the slowest responses therefore selects on the quantity
being estimated. The resulting bias is easy to miss: the kept responses look like a normal,
slightly smaller batch. On our matched GSM8K rollouts, shortest-6 changes the mean reward of
the kept set by only −0.03 pp, yet its gradient has cosine 0.56 with the full-group gradient,
against 0.88–0.95 for keeping a random 6 (section 5.2).

We study this shortcut by generating all G responses and applying each dropping rule inside
the loss. We therefore always know what the full-group update would have been, and can
measure the bias directly rather than infer it from final accuracy. Our contributions are:

1. **Exact keep probabilities and a bias decomposition.** Under shortest-K, a response's keep
   probability q is a binomial tail in its length quantile, with an exact multinomial version
   for token-count ties. The bias splits into a reward–length term and a baseline term. The
   baseline term is not harmless: with a positive constant baseline it pushes probability
   toward responses that are rarely kept (section 3).
2. **When reweighting works, and three ways it fails.** Horvitz–Thompson (HT) weighting by
   1/q is unbiased only with a constant baseline, the true marginal q, positive keep
   probabilities and a constant denominator. A weighted leave-one-out baseline reintroduces
   bias. Exact 1/q weights have infinite variance. Keep probabilities estimated from
   censored, pooled lengths are miscalibrated, and capping the weights adds bias (section 3).
3. **A group-conditional ε-wait estimator.** In a random fraction ε of steps, the step waits
   for every response, and the would-be-dropped responses of those steps are weighted by 1/ε.
   This estimator is unbiased given the group and needs no model of q.
4. **Measurements on GSM8K with Qwen2.5-1.5B-Instruct:**
   * matched-rollout comparisons;
   * a gradient panel that measures each rule's bias and variance separately, against a known
     population;
   * training runs with paired evaluation;
   * a simulation of the possible time savings, reported separately from any measurement.

## 2. Related work

**Stragglers in distributed SGD.** Synchronous SGD with backup workers drops the slowest
gradients at every step (Chen et al., 2016). Dutta et al. (2018) analyse the error–runtime
trade-off of K-sync and K-async SGD. Both assume runtimes independent of the gradients, which
is the assumption that fails here.

**Response length in RL for reasoning.** With GRPO, response length tends to grow as
reasoning improves (DeepSeek-AI, 2025). Dr. GRPO (Liu et al., 2025) identifies a different
length bias, coming from per-response length and standard-deviation normalisation; we train
with its loss to keep that bias out. DAPO (Yu et al., 2025) masks truncated over-long samples,
which is itself a length-dependent filter.

**Systems for long-tail rollouts.** Several systems avoid discarding stragglers:
* Kimi k1.5 continues unfinished rollouts in later iterations (Kimi Team, 2025).
* APRIL over-provisions requests, stops once enough responses are done, and recycles the rest
  (Zhou et al., 2025).
* RollPacker moves long-tail prompts into separate rounds (Gao et al., 2025).
* TailSieve routes likely tails using partial rollouts (Xu et al., 2026).
* Straggler-aware group sizing adapts G online (Khan et al., 2026).

DARTS goes the other way and selects by length on purpose. It keeps trajectories that push
the model toward concise answers, and reports that the length–correctness relation varies
across prompts (Wang et al., 2026). Fully asynchronous systems such as AReaL (Fu et al., 2025)
and SAO (Hou et al., 2026) stop waiting and train on stale rollouts instead. There,
heavy-tailed importance weights become the main problem (Huang et al., 2026), and GMC-GRPO
analyses the trade-off between second moment and clipping bias (He et al., 2026). A recent
survey notes that truncation, filtering and trajectory selection can change the objective
being optimised. It recommends comparing against random controls that remove the same amount
of work (Gholipour et al., 2026), which is the role of our random-6 condition.

**Correcting selection bias.** Inverse-probability weighting is unbiased when inclusion
probabilities are known (Horvitz and Thompson, 1952). Truncated importance sampling trades
bias for variance (Ionides, 2008). Dropped responses are right-censored lengths, which makes
Kaplan–Meier estimation a natural way to estimate keep probabilities (Kaplan and Meier, 1958).

**Gap.** Existing systems either avoid dropping stragglers, by recycling or deferring them, or
select by length deliberately. We are not aware of work that measures the gradient bias of
simply keeping the first K of G, explains its direction, or corrects it at the estimator
level.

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

* **Model and data:** Qwen2.5-1.5B-Instruct (Qwen Team, 2024; pinned revision), GSM8K (Cobbe et al., 2021), P2 prompt with one
  worked example, T = 1.0, top-p = 0.95, binary correctness reward.
* **Training:** Dr. GRPO (constant G = 8 denominator; dropped rows kept with zero
  advantage), 150 optimizer steps with one prompt each, lr 1e-6, seed 42, 2048-token cap, one
  H100 [EXP.md]. Conditions: C0 full group; C1 shortest-6; C2 random-6; C5 ε-wait with
  ε = 0.5 and group-conditional weights. Two baseline variants: group/kept mean
  (exploratory) and constant b = 0.5 (confirmatory).
* **Offline diagnostics:** 40 pilot groups, frozen model, LM-head gradients. C3/C4 HT use q
  estimated from 20 calibration groups.
* **Gradient panel (this report):** 128 GSM8K train prompts × 64 responses (8,192 responses;
  T = 1.0, top-p = 0.95, 2,048-token cap as in training, 0.3% truncated), frozen model,
  generated in fp32 on one Quadro RTX 6000 (RCC Midway3; 5.5 h). The LM-head score of the
  exact sampled token ids is sketched to 8,192 dims with a Kronecker Gaussian projection,
  checked against CPU float32 autograd (two responses in each of prompts 0, 1, 63, 64, 126,
  127: worst relative error 8.9 × 10⁻⁶). Groups of 8 are resampled with replacement (20,000
  per prompt) from each prompt's responses, so the population is known exactly and an
  exact-q (oracle) HT is available. Its measured bias is the Monte Carlo floor (0.052; 0.044
  with an independent seed). [`analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64.md`]
* **Replication panel:** an earlier 64 × 32 run (1,024-token cap, Apple M1; the first 64
  prompts of the same draw) gives the same conclusions; numbers in brackets below marked
  "64×32". Sketch check: worst error 0.73% (18 responses). MC floor 0.039.
  [`analysis/panel/PANEL_RESULTS_qwen1.5b_p64_s32.md`]
* **Evaluation:** 1,191 held-out GSM8K test questions, greedy decoding, paired bootstrap.

**Sampler caveat (open, 2026-11-21).** Both panels and the 40-group pilot were sampled with
repetition penalty 1.1, inherited from the checkpoint's `generation_config.json`. Training
(TRL) samples with 1.0. Greedy evaluation of the pretrained model also uses 1.1; the fine-tuned
checkpoints use their saved config, which has not been checked.
The panel numbers below therefore describe a penalised population. A 128 × 64 re-run at 1.0 is
pending, and section 5.4 will be replaced by it. [`docs/review_findings.md` §8]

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
variance tr Var/‖g‖²; RMSE_N = √(bias² + var/N). 128 × 64 panel; last column: 64 × 32
replication. [`analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64.md`,
`analysis/panel/PANEL_RESULTS_qwen1.5b_p64_s32.md`; fig8, fig10]

| rule | rel. bias [95% CI] | cosine | per-group var | RMSE N=150 | RMSE N=4800 | bias, 64×32 |
|---|---|---:|---:|---:|---:|---:|
| C0 full, b = 0.5 | 0.005 (MC noise) | 1.000 | 72.5 | 0.695 | 0.123 | 0.008 |
| C1 shortest-6, kept mean | 0.725 [0.694, 0.751] | 0.941 | 14.9 | 0.791 | 0.727 | 0.664 |
| C1 shortest-6, b = 0.5 | 1.004 [0.838, 1.197] | 0.155 | 33.7 | 1.110 | 1.007 | 1.007 |
| C2 random-6, b = 0.5 | 0.251 [0.249, 0.253] | 1.000 | 53.3 | 0.647 | 0.272 | 0.254 |
| C3* exact q, b = 0.5 | 0.052 (MC noise) | 0.999 | 6,432 | 6.549 | 1.159 | 0.039 |
| C3* exact q, weighted LOO | 0.159 [0.129, 0.195] | 0.997 | 3,153 | 4.588 | 0.826 | 0.132 |
| C4* exact q, cap 10 | 0.550 [0.470, 0.656] | 0.890 | 165 | 1.184 | 0.580 | 0.514 |
| C4 KM (window 20), cap 10 | 0.524 [0.461, 0.643] | 0.874 | 236 | 1.359 | 0.569 | 0.607 |
| C5 ε = 0.5, group-conditional | 0.006 (MC noise) | 1.000 | 114 | 0.873 | 0.154 | 0.010 |
| C5 ε = 0.2, group-conditional | 0.010 (MC noise) | 1.000 | 240 | 1.266 | 0.224 | 0.013 |

* **Unbiased rules sit at their own Monte Carlo noise.** For C0 (b = 0.5 and RLOO), exact-q
  HT and both ε-wait variants, the measured bias is within 15% of √(var/(20,000 · prompts)),
  the norm expected from resampling noise alone, in both panels. (A bootstrap CI of a norm
  cannot reach 0, so these rows show the point value only.)
* **Known scale factors are recovered.** C0 with a group-mean baseline: 0.127 (theory 1/8);
  random-6: 0.376 with a kept-mean baseline (theory 3/8) and 0.251 with b = 0.5 (theory 1/4).
  Their scale-matched errors are ≤ 0.005, so these rules change only the step size.
* **Shortest-6 changes the direction.** Its scale-matched error is 0.34 (kept mean) and 0.99
  (b = 0.5). With b = 0.5, Eq. 2 in closed form (exact q, no resampling) gives a reward–length
  term of 0.57 [0.49, 0.69]‖g‖ and a baseline term of 1.52 [1.30, 1.77]‖g‖ with cosine −0.96
  to g: the "be kept" direction E[q·s] is aligned with g, so −b·E[q·s] points against it.
  This is consistent with long responses being less often correct (−13.0 pp, longest quarter
  vs the rest; 64×32: −9.2 pp). The closed form (1.004, cosine 0.156) matches the resampled
  estimate (1.004, 0.155); 64×32: 1.005 vs 1.007. [fig10]
* **The failure modes appear on real gradients.**
  * Weighted LOO is biased even with exact q: 0.159 [0.129, 0.195], about 4.5× its own Monte
    Carlo noise (0.035).
  * Exact 1/q is very noisy: per-group variance 6,432 vs 34 for shortest-6. It grew about 4×
    from the 32-response panel (1,580), as expected for weights with infinite population
    variance: a larger sample reaches smaller q. The figure is a property of a 64-point
    population, not a population constant.
  * Capping at 10 costs 0.55 of bias with exact q. Estimating q with KM adds no detectable
    bias on top here (0.52; window 160: 0.51; 64×32: 0.61 vs 0.51), so the cap dominates C4's
    error.
  * HT-LOO: 0.642 [0.399, 1.328] with per-group variance 303,595, so its bias is only
    loosely resolved at 20,000 resamples.
* **ε-wait is unbiased and moderately noisy.** Setting RMSE equal, group-conditional ε = 0.5
  beats shortest-6 (b = 0.5) once more than ~80 groups are averaged (~190 against the
  kept-mean variant); ε = 0.2 needs ~200 (~430). Exact-q HT needs ~6,400 (~12,000).
  64×32: ~60, ~150 and ~1,500. ε = 0.5 has lower bias and lower variance than C4 KM, so lower
  RMSE at every N; ε = 0.2 has slightly higher per-group variance (240 vs 236) and overtakes
  C4 KM from ~17 groups (64×32: at every N). [crossovers N* = (var_a − var_b)/(bias_b² − bias_a²) from `summary.json`]
* **Power.** At N = 150 groups (one of our training runs) every rule has relative RMSE
  ≥ 0.48 (full-group with b = 0.5: 0.70), i.e. noise of the order of the gradient itself.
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
  (5.2), but its *expected* update has cosine 0.16 with the true gradient (5.4). The two
  estimates share the same responses, so their noise is shared and inflates the matched
  cosine.
* At 150 training groups even full-group GRPO improves accuracy by only ~1.8 pp. Differences
  between selection rules are expected to be far below what 1,191 questions can resolve.
  "No detectable difference" is a statement about power, not about the absence of bias.
* Practical correction: ε-wait with group-conditional weights is unbiased without modelling
  q. Its cost is waiting for all responses in a fraction ε of steps.

## 7. Limitations

* One model and seed; 150 training groups; LM-head gradients only.
* The panel uses a frozen model and empirical populations of S = 64 responses per prompt, so
  the smallest keep probabilities (and the largest 1/q weights) are those of a 64-point
  distribution; exact-q HT variance depends on S (5.4). Bias is measured against each
  prompt's own 64 responses, not the model's true response distribution.
* The 64 × 32 replication used a 1,024-token cap and Apple MPS: 224 of its 2,048 responses
  (14 chunks, 12 prompts) came from a chunk re-drawn after a NaN sampling error, and one
  prompt's scores were computed on CPU in fp32 after fp16 overflow. On the same 64 prompts its
  reward rate was 0.39 vs 0.43 in the 128 × 64 panel, which differs in cap, precision (bf16
  on MPS vs fp32 on CUDA) and responses per prompt; we have not attributed the gap. The
  128 × 64 run needed no re-draws. [`docs/gradient_panel.md`]
* Repetition penalty: the pilot and both panels used 1.1, training 1.0 (see the sampler
  caveat in section 4). The pilot's length–reward gap may partly be an artefact of the penalty.
* The q estimates use pooled normalised lengths.
* **No measured time savings.** All responses were generated in every condition, and the
  model-based ≈45% figure from the proposal is not a measurement.

## Reproducibility

`pytest -q` (fast), `pytest -m slow`, `analysis/toy/run_findings.py`,
`analysis/real/rollout_diagnostics.py`, `analysis/panel/{generate,verify_sketch,analyze}_panel.py`,
`analysis/poster/make_figures.py`, and Deepanshu's `scripts/` (EXP.md).

## References

* J. Chen, X. Pan, R. Monga, S. Bengio, R. Jozefowicz. Revisiting distributed synchronous SGD. arXiv:1604.00981, 2016.
* K. Cobbe et al. Training verifiers to solve math word problems. arXiv:2110.14168, 2021.
* DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv:2501.12948, 2025.
* S. Dutta, G. Joshi, S. Ghosh, P. Dube, P. Nagpurkar. Slow and stale gradients can win the race: Error-runtime trade-offs in distributed SGD. AISTATS, 2018. arXiv:1803.01113.
* W. Fu et al. AReaL: A large-scale asynchronous reinforcement learning system for language reasoning. arXiv:2505.24298, 2025.
* W. Gao et al. RollPacker: Mitigating long-tail rollouts for fast, synchronous RL post-training. arXiv:2509.21009, 2025.
* N. Gholipour et al. Rollout efficiency in reinforcement learning for reasoning large language models: A taxonomy and future directions. arXiv:2609.25463, 2026.
* Q. He, R. Jin, J. Luo, S. Zou, Y. Liang. Asynchronous LLM post-training: Group-mass capping and convergence analysis. arXiv:2610.01896, 2026.
* D. G. Horvitz, D. J. Thompson. A generalization of sampling without replacement from a finite universe. JASA, 47(260):663–685, 1952.
* Z. Hou, Y. Li, J. Tang, Y. Dong. Single-rollout asynchronous optimization for agentic reinforcement learning. arXiv:2607.07508, 2026.
* L. J. Huang, Z. Zhang, Q. Hu, S. Yang, S. Han. Stable asynchrony: Variance-controlled off-policy RL for LLMs. arXiv:2602.17616, 2026.
* E. L. Ionides. Truncated importance sampling. J. Comput. Graph. Stat., 17(2):295–311, 2008.
* E. L. Kaplan, P. Meier. Nonparametric estimation from incomplete observations. JASA, 53(282):457–481, 1958.
* A. A. Khan et al. Faster synchronous on-policy RL via straggler-aware group sizing. arXiv:2606.02218, 2026.
* Kimi Team. Kimi k1.5: Scaling reinforcement learning with LLMs. arXiv:2501.12599, 2025.
* Z. Liu et al. Understanding R1-Zero-like training: A critical perspective. arXiv:2503.20783, 2025.
* Qwen Team. Qwen2.5 technical report. arXiv:2412.15115, 2024.
* Z. Shao et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.
* Y. Wang et al. DARTS: Distribution-aware active rollout trajectory shaping for accelerating LLM reinforcement learning. arXiv:2605.30859, 2026.
* T. Xu et al. TailSieve: Partial-rollout-guided tail routing for LLM rollouts. arXiv:2608.22788, 2026.
* Q. Yu et al. DAPO: An open-source LLM reinforcement learning system at scale. arXiv:2503.14476, 2025.
* Y. Zhou et al. APRIL: Active partial rollouts in reinforcement learning to tame long-tail generation. arXiv:2509.18521, 2025.

References copied verbatim from the proposal (`proposal.pdf`); not re-checked against the sources.

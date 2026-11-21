# Poster draft: text per panel

*Draft for Tipireddy's layout. Figures are in `results/figures/` (captions and sources in
`FIGURES.md`). Numbers are copied from the cited result files; re-check them if any analysis
is regenerated. Each panel is written to stand on its own.*

---

## Title

**Don't Wait for the Slowest, Don't Trust the Fastest: Straggler-Dropping Bias in GRPO**
Aniket Agrawal · Tipireddy Shiva Rama Krishna Reddy · Deepanshu Raj — CMSC 35428, UChicago

## 1. The shortcut

GRPO samples G = 8 responses per prompt and waits for all of them. A few long responses
decide how long each step takes. K-sync SGD suggests keeping the first K = 6 to finish and
dropping the rest. That analysis assumes finishing time is independent of the gradient. In
LLM RL, finishing time ≈ response length, and length is related to correctness.

**Question:** does keeping the shortest K bias the policy gradient, and can reweighting fix
it while keeping the speedup?

## 2. Theory

* **Keep probability:** a response of length L is kept with q(L) = P[Bin(G−1, F(L)) ≤ K−1].
  With token-count ties and random tie-breaking, q has an exact multinomial form.
* **Bias (Eq. 2), constant baseline b:**
  Bias = Cov(q, r·s)/E[q] − b·E[q·s]/E[q]. The first term is the reward–length term; the
  second is the baseline term.
* **Horvitz–Thompson fix:** weight kept responses by 1/q and divide by G. This is exactly
  unbiased if q is the true marginal keep probability and b is constant.
* **But (new):**
  * the proposal's weighted leave-one-out baseline is biased: bias = −Cov(b₋ᵢ, g(T));
  * exact 1/q has infinite variance, because q ≈ 21(1−F)² in the tail;
  * a hard deadline makes q = 0 for long responses, and no reweighting can recover them.
* **ε-wait:** with probability ε, wait for all 8 and give the would-be-dropped responses
  weight 1/ε. This is unbiased *for each group* and needs no q. Its error is zero-mean noise
  ∝ √((1−ε)/ε), while shortest-K's error is systematic.

**Figure:** fig6 (SYNTHETIC: exact bias of each estimator).

## 3. What gets dropped in practice

In a 40-prompt pilot, the two longest responses were 14.6 pp less often correct
[CI −24.2, −4.6]. In 300 training groups the gap vanishes: −0.1 pp [−3.9, +3.8]. The least
accurate responses are the very *shortest*.

**Figure:** fig1.

## 4. Same rollouts, different rule

On identical rollouts, shortest-6's gradient has cosine 0.56 with the full-group gradient,
against 0.88–0.95 for 11 random-6 masks. Mean reward barely moves (−0.03 pp), but 17 of 106
informative groups lose all their learning signal.

**Figures:** fig2; fig3 (estimated-q reweighting produces near-uniform weights and barely
moves the estimate).

## 5. Bias vs noise

On 20 groups, ε = 0.2 waiting looks *worse* than shortest-6: 0.96 vs 0.61 relative error.
But ε-wait's error is zero-mean and averages out over groups and steps, while shortest-6's
error is systematic.

**Figure:** fig4.

## 5b. Gradient panel: bias measured directly

128 prompts × 64 responses from the frozen model (a 64 × 32 run agrees). Groups of 8 are
resampled from each prompt's responses, so the true expected gradient g and the exact q are
known.
* **Shortest-6 with b = 0.5 is biased by 1.00‖g‖**, and its expected update is nearly
  orthogonal to g (cosine 0.16).
* **Most of that is the baseline term (1.52‖g‖).** It points against g (cosine −0.96). The
  reward–length term alone is 0.57‖g‖.
* **ε-wait is unbiased** within Monte Carlo error (≤ 0.010). From about 80 groups on, its
  RMSE is below shortest-6's.
* **Exact 1/q weights are unbiased but very noisy.** Their variance is 190× shortest-6's (and
  grows with responses per prompt), so they win only after about 6,400 groups.
* **Capping at 10 adds 0.55 of bias**; estimating q with KM adds none detectable on top.

**Figures:** fig8 (RMSE vs number of groups); fig10 (the two terms of the bias).

## 6. Estimating q without seeing the dropped responses

Kaplan–Meier with dropped responses right-censored at the 6th-shortest length is calibrated
in aggregate on real lengths (E[kept·w] = 1.01) but under-weights mid-range responses. An
uncensored pooled ECDF assigns q = 0 to new extremes.

**Figure:** fig7.

## 7. Does it matter for accuracy?

After 150 training groups, held-out GSM8K accuracy (1,191 questions) cannot distinguish any
rule from full-group: all paired 95% CIs contain 0. Only full-group vs pretrained is
distinguishable (+1.8 pp).

**Figure:** fig5.

## 7b. How much time could dropping save? (SIMULATED)

Proxy: decode iterations per step = slowest prompt's 6th (vs 8th) shortest response.
* With real training lengths, the simulated saving is 23% at 1 prompt per step and 44% at
  128 prompts per step, below the exponential model's 55%.
* With the pilot lengths and a 512 cap, the saving vanishes at batch scale (36% → 0%): a
  binding cap removes the tail that dropping saves.
* Nothing here is a measured speedup.

**Figure:** fig9.

## 8. Takeaways

1. A near-zero shift in mean reward can hide a large change in gradient direction.
2. Exact reweighting is unbiased only with a constant baseline and the true marginal q;
   group baselines and plug-in q estimates reintroduce bias.
3. Practical q estimates under-correct. ε-wait is a simple unbiased alternative that needs
   no q.
4. Measure bias with many samples per prompt (gradient panel), not with one realized batch:
   on matched rollouts shortest-6 looked close to full-group (cosine 0.84), but its expected
   update is nearly orthogonal to the true gradient (0.16).

## Limitations

* One model (Qwen2.5-1.5B-Instruct), one training seed, 150 groups per run.
* LM-head gradients only; the panel uses a frozen model and 64 responses per prompt.
* The panel shown was sampled with repetition penalty 1.1 (the checkpoint default); training
  uses 1.0. A re-run at 1.0 is pending and will replace it.
* All 8 responses were generated in every condition, so **no time savings are measured or
  claimed**.

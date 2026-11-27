# Review of the GSM8K experiments, and a narrative for the poster

**For:** Deepanshu, Tipireddy, Aniket. **From:** Aniket (theory / weighting workstream).
**Scope:** I reviewed EXP.md (through commit `3c30172`), the committed results under
`results/metrics/`, and how the experiments use the weighting library. I re-ran nothing on GPU.
New CPU analyses of the committed logs are in `analysis/real/ROLLOUT_DIAGNOSTICS.md`. Figures
are in `results/figures/FIGURES.md`. Derivation updates are in `docs/derivation.md` §7b and §10.

## 1. What the results support

1. **Shortest-6 changes the realized gradient direction much more than random-6, on the
   same rollouts.** Cosine with the full-group gradient is 0.56 for shortest-6 vs 0.88–0.95
   for 11 random masks (40 pilot groups, kept-mean baseline). With a constant baseline 0.5
   the gap is smaller (0.84 vs 0.92 on 20 groups). Part of the 0.56 therefore comes from the
   baseline being recomputed on the kept set, not only from which responses are dropped.
2. **Mean-reward shift is the wrong yardstick.** Shortest-6 moves the mean selected reward by
   −0.03 pp, yet it removes the signal of 17 of 106 informative groups.
3. **No detectable accuracy difference between rules after 150 training groups.** Every
   paired CI vs full-group contains 0. Only full-group vs pretrained is distinguishable
   (+1.76 pp [+0.17, +3.36]).
4. **The ε-wait weighting in `online_wait.py` is correct.** I checked it against exact
   enumeration. It is unbiased *conditionally on the realized group* and needs no q
   (derivation §7b).

## 2. Claims to reword before they go on the poster

| Current wording | Issue | Suggested wording |
|---|---|---|
| "Correcting those differences hasn't shown a clear improvement in final accuracy" | No correction (C3/C4) was trained online, and shortest-6 itself shows no detectable accuracy gap, so there was no gap to close. | "At this training scale no rule, corrected or not, is distinguishable from full-group in accuracy." |
| "Pooled importance weighting did not reliably restore gradient alignment" | The estimated weights were nearly uniform (max 2.4–3.8, mean ESS 5.75–5.86 of 6), so HT barely changed shortest-6. The cosine metric compares against the *realized* full-group gradient on 20 groups, while HT targets the *population* gradient. | "The practical q estimates produce near-uniform weights, so reweighting barely moves the estimate; the realized-group metric cannot separate bias from variance." |
| ε-wait "introduces finite-sample variance" | Correct, but incomplete. Its error is zero-mean and shrinks like √N over groups and steps, while shortest-6's error is systematic and grows like N (derivation §7b). A 20-group snapshot favours the biased rule. | Add: "Over many steps the systematic error accumulates and the noise averages out." |
| (motivation) "long answers are less often correct" | True for the 40-prompt pilot (Long2 − Short6 = −14.6 pp [−24.2, −4.6]). In the training rollouts it is −0.1 pp [−3.9, +3.8] over 300 groups. The very *shortest* responses are the least often correct. | Report both. In the training regime the reward–length term of Eq. (2) is near zero, so the gradient discrepancy comes from lost information and score–length correlation, not from a mean-reward shift. |

## 3. Deviations from the proposal that the report must state

* **C5:** ε = 0.5 online (proposal: 0.2). Group-conditional weights instead of marginal
  π = ε + (1−ε)q (both unbiased; derivation §7b). One coin per group, which equals one coin per
  step here because each step has one prompt.
* **Scale:** one prompt per optimizer step × 150 steps = 150 training groups per run. The
  proposal had 32 prompts × 300 steps, which is 64× more. One training seed (proposal: 3).
  With one prompt per step, the batch-level time analysis (max over prompts of the K-th
  finishing time) cannot be done.
* **Model and cap:** Qwen2.5-1.5B-Instruct with a 2048 cap (proposal: 0.5B, 1024). In
  training, the longest response was 1,047 tokens, so the cap never binds.
* **Two C0/C1/C2 series:** group-mean/kept-mean baseline (exploratory) and constant b = 0.5
  (confirmatory). Every figure and table must say which one it uses.
* **C3/C4 offline only:** q estimated from 20 calibration groups of *other* prompts, on
  retokenized text (11/160 length mismatches).

## 4. New evidence from the committed logs (CPU only)

* **Length drift is equal across conditions** (+8 to +16 tokens over 150 steps). The
  baseline-term prediction of Eq. (2) (drift toward rarely-kept responses under b = 0.5) is not
  visible at this scale.
* **q̂ on real lengths:** C4 censored KM is calibrated in aggregate (E[kept·w] = 1.01, 0.98)
  but over-predicts q mid-range, so it under-weights those responses. The uncensored pooled
  ECDF gives q̂ = 0 to new extremes (weights hit the floor). Group ECDF is conditional, not
  marginal. See fig7 and ROLLOUT_DIAGNOSTICS §3.
* **Ties:** 27–37% of training groups contain tied lengths, and 3–8% are tied exactly at the
  6th/7th boundary, where the tie-break rule matters.

## 5. Larger model? No. Measure bias directly instead

The bottleneck is the estimand and statistical power, not model size.

1. **Highest value: the proposal's gradient panel (§2.4).** Use the current 1.5B model:
   128 prompts × 64 samples, per-response LM-head gradients compressed by a random
   projection or count-sketch, then resample many groups of 8 per prompt. This gives, per rule:
   * **true bias:** E[estimate] vs the 64-sample gradient;
   * **variance:** separately from the bias;
   * **a per-prompt "oracle" q:** from 64 lengths, which allows the first real-data test of
     C3 HT unbiasedness;
   * **any K or ε:** at no extra generation cost.

   Rough cost, extrapolated from the pilot's logged throughput with the same scripts:
   ~80 min of generation on an L40S (320 completions took 187 s) plus ~6 min of gradients.
   vLLM would be faster. Full LM-head gradients (1536 × 151936 floats per response) cannot be
   stored, so they must be projected or sketched.
2. **Only if training comparisons remain a headline:** more prompts per step (8–32) and
   ≥ 3 seeds, before any larger model.

## 6. Proposed poster narrative (figures in `results/figures/`)

1. **Question and setup.** K-sync dropping assumes finish time is independent of the
   gradient. In LLM RL, finish time ≈ length.
2. **Theory (SYNTHETIC).** Eq. (1)–(2); HT with exact π and a constant baseline is exactly
   unbiased; group baselines, plug-in q and caps are not (**fig6**). Exact 1/q has infinite
   variance.
3. **What gets dropped in practice.** Pilot vs training rollouts (**fig1**).
4. **Gradient discrepancy on matched rollouts** (**fig2**, **fig3**).
5. **Unbiased vs systematic error.** ε-wait trade-off (**fig4**); √N vs N argument.
6. **Practical q estimates on real lengths** (**fig7**).
7. **Downstream accuracy** (**fig5**): no detectable differences at this scale.
8. **Takeaways and limitations.** Finite-sample discrepancy ≠ population bias; one seed;
   150 groups; no measured time savings.

**Suggested split (to agree on):** Aniket handles the theory panel, the figures and this
review. Tipireddy handles poster layout and the methods/setup text. Deepanshu handles the
experiments panel text, and the gradient panel run if we do it.

## 7. Gradient panel results (2026-11-19, 128 × 64 added 2026-11-20)

> **Superseded (2026-11-27).** These panels were sampled with repetition penalty 1.1 (section 8)
> and use ratios to the mean gradient. The training-matched results, on a stable per-prompt
> scale, are in `analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64_rp1.md` and the report
> (`paper/report.pdf`, section 5.4). Kept for the record.

Full panel on RCC (128 prompts × 64 responses, 2,048-token cap, frozen model, RTX 6000):
`analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64.md`. The earlier local run (64 × 32, 1,024
cap, the first 64 of the same prompts) is `analysis/panel/PANEL_RESULTS_qwen1.5b_p64_s32.md`;
its numbers are in brackets. Figures fig8 and fig10 use the 128 × 64 panel.

1. **Shortest-6 with Deepanshu's confirmatory baseline (b = 0.5) is strongly biased.**
   * Relative bias 1.00 [0.84, 1.20] (1.01); cosine with the true expected gradient 0.16 (0.15).
   * The closed form of Eq. 2 with exact q gives the same number (1.004).
   * The baseline term (1.52‖g‖, cosine −0.96 with g) dominates the reward–length term
     (0.57‖g‖).
   * So the matched-rollout cosine of 0.84 (EXP.md) understates the problem: it compares two
     estimates that share the same responses.
2. **With the group/kept-mean baseline**, shortest-6's bias is 0.73 (0.66), cosine 0.94, and
   most of it is direction (scale-matched error 0.34).
3. **Random-6 and full-group only rescale the gradient**, by exactly the predicted factors (5/8
   or 3/4 for random-6, 7/8 for full-group with a group-mean baseline). Scale-matched errors
   are ≤ 0.005.
4. **Corrections on real gradients:**
   * exact-q HT is unbiased but has per-group variance 190× shortest-6's (51× at 32
     responses per prompt: it grows with the sample, as infinite-variance 1/q predicts);
   * weighted LOO adds bias (0.16; 0.13);
   * cap 10 adds 0.55 (0.51); KM q adds nothing detectable on top at 128 × 64 (0.52), a
     little at 64 × 32 (0.61).
5. **ε-wait (both variants) is unbiased within Monte Carlo error.** With ε = 0.5 it beats
   shortest-6 (b = 0.5) in RMSE after about 80 (60) averaged groups, and C4 KM at every N.
6. **Power.** At 150 groups every rule's relative RMSE is ≥ 0.48 (0.45), which explains why
   the training comparison cannot separate rules (5.5 of the report).

**Cost vs the §5 estimate.** The 8 GB M1 took about 9.6 min per prompt (32 responses) under
memory pressure, about 10 h in total. MPS issues (NaN sampling, fp16 overflow while scoring,
wrong large matmuls) are documented in `docs/gradient_panel.md`. The 128 × 64 panel took
329 min of generation on one RTX 6000 in fp32, about 4× the §5 estimate (~80 min, which
assumed a faster GPU); an L40S or A100 is untested.


## 8. Sampling defaults: repetition penalty 1.1 outside training (2026-11-21)

**Interface note for Deepanshu (your scripts; I have not edited them).** Qwen2.5-1.5B-Instruct
ships a `generation_config.json` with `repetition_penalty: 1.1` (plus `temperature 0.7`,
`top_p 0.8`, `top_k 20`). In transformers 5.22.2, `model.generate(...)` fills every sampling
field the call does not set from that file (`GenerationMixin._prepare_generation_config`,
`generation/utils.py:2100`). Checked by building the effective config on a weightless model
(`tests/test_panel_sampling.py`):

| code | call sets | effective repetition penalty |
|---|---|---:|
| training, TRL `GRPOTrainer` (`grpo_trainer.py:1218-1236`) | all sampling fields, `repetition_penalty=1.0` (GRPOConfig default) | **1.0** |
| `scripts/pilot_generation.py:147` | temperature, top_p, top_k | **1.1** |
| `scripts/evaluate_gsm8k.py:96` (greedy; the penalty applies in greedy mode too, `utils.py:1466`) | do_sample=False | **1.1** for the pretrained model; fine-tuned checkpoints use their saved `generation_config.json` (not in the repo, so not checked) |
| `analysis/panel/generate_panel.py` before 2026-11-21 (both panels so far) | temperature, top_p, top_k | **1.1** |

Consequences:
* **Evaluation:** if the checkpoints' saved `generation_config.json` still says 1.1 (please
  check one with `cat <checkpoint>/generation_config.json`), every condition and the
  pretrained model are scored with the same penalised greedy decoder, so the paired
  comparisons are internally consistent. The absolute
  accuracies are for that decoder, not plain greedy. Worth one sentence in the report, or a
  re-evaluation with `repetition_penalty=1.0` if you want plain greedy.
* **Pilot:** the −14.6 pp length–reward gap that motivated the study (40 prompts) was measured
  at 1.1, while training samples at 1.0, where the gap is −0.1 pp [−3.9, +3.8]. Under the same
  statistic (Long2 − Short6 in groups of 8), the 64 × 32 panel at 1.1 gives −8.3 pp
  [−12.0, −4.7] with mean length 160 and reward 0.39. The first 25 training steps (policy
  barely moved, lr 1e-6) give −1.3 pp [−14.0, +10.7] and +8.7 pp [−2.0, +21.3] in the two
  full-group runs, with mean length 106–113 and reward 0.59. The prompts differ too, so this
  does not yet show that the penalty causes the gap.
* **Gradient panel:** its estimator comparisons hold for the population it sampled, but that
  population is not the training one. `generate_panel.py` now passes every sampling field
  explicitly (default `--repetition-penalty 1.0`), and `slurm/gradient_panel_rcc.sbatch`
  re-runs the 128 × 64 panel at 1.0 (`qwen1.5b_p128_s64_rp1`). Comparing the two panels on the
  same prompts isolates the penalty's effect on length, reward and bias.

**Result (2026-11-27).** The training-matched re-run (`qwen1.5b_p128_s64_rp1`, job 63642618,
repetition penalty 1.0, same 128 prompts) settles it. Paired per-prompt differences, penalty
1.0 minus 1.1, 95% bootstrap CI over prompts (`analysis/panel/panel_sampler_comparison_p128.md`):

| statistic | penalty 1.1 | penalty 1.0 | difference |
|---|---|---|---|
| mean length (tokens) | 158.7 | 109.6 | −49.1 [−57.5, −41.3] |
| reward rate | 0.486 | 0.641 | +0.155 [+0.132, +0.177] |
| Long2 − Short6 (pp) | −10.8 | +0.3 | +11.2 [+8.5, +13.9] |
| longest quarter − rest (pp) | −13.0 | −0.0 | +13.0 [+9.6, +16.5] |

At penalty 1.0 the frozen model's length (110), reward (0.64) and length–reward gap (≈ 0) match
the training rollouts (≈ 110 tokens, 0.59–0.62, −0.1 pp). **The pilot's −14.6 pp gap, which
motivated the study, is an artefact of the repetition penalty**, not a property of the policy
that training samples from. For the evaluation, the open question is still whether the
fine-tuned checkpoints' `generation_config.json` carries 1.1.

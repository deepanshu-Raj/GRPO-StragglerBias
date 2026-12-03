# Empirical Figures

Generated from committed experimental data.

## reward_length_rank

![reward_length_rank](reward_length_rank.png)

Reward by response-length rank. GSM8K pilot and training rollouts use different repetition penalties (RP). Shaded region marks the ranks excluded by shortest-6. Error bars are 95% group-bootstrap intervals.

## matched_gradient_similarity

![matched_gradient_similarity](matched_gradient_similarity.png)

Matched-rollout gradient similarity across estimators. Twenty held-out pilot groups, constant baseline b=0.5, frozen-model LM-head gradients and retokenized responses. The first twenty pilot groups calibrate the estimated inclusion probabilities. C3 uses pooled uncensored ECDF estimates and C4 uses censored Kaplan-Meier estimates with a cap of 10. C5 uses epsilon=0.5, with ten wait-mask realizations and their mean (diamond). C0 is the reference. The correction summaries come from separate executions on the same evaluation groups and have small numerical differences in reference gradient norms. These results measure finite-sample alignment, not population bias.

## gradient_bias

![gradient_bias](gradient_bias.png)

Directional distortion under response selection. Per-prompt gradient bias is normalized by the RMS per-prompt reference gradient norm. Filled markers show bias with approximate 95% jackknife intervals; open markers show residual bias after optimal scalar rescaling. Connecting segments show the change induced by optimal scalar rescaling; coincident markers indicate that rescaling does not reduce the estimated bias.

## gradient_noise

![gradient_noise](gradient_noise.png)

Noise and shared bias across estimators. Within-prompt noise is the standard deviation of a single group estimate. Shared bias captures the component common across prompts. Both are normalized by the RMS per-prompt gradient norm. Shared-bias intervals use 1.96 jackknife SE.

## bias_decomposition

![bias_decomposition](bias_decomposition.png)

Decomposition of shortest-K bias. Bars show the relative per-prompt norms of reward-length, baseline and resulting bias terms using exact inclusion probabilities. Horizontal ticks denote their shared components. The two vector terms need not add in norm. Error bars use 1.96 jackknife SE.

## inclusion_calibration

![inclusion_calibration](inclusion_calibration.png)

Calibration of estimated inclusion probabilities. Observed inclusion rates are compared against mean estimated probabilities in calibration bins from GSM8K full-group training rollouts.

## accumulated_error

![accumulated_error](accumulated_error.png)

Projected accumulated gradient error. Curves use the frozen-panel decomposition sqrt(W + B^2 + (N-1) B_shared^2), normalized by sqrt(N) times the RMS per-prompt gradient norm. Assumes independent groups with a fixed policy. The vertical line marks the actual training budget of 150 steps. The curves are projections, not observed long-horizon training trajectories. Annotated crossover points compare C1 with C5 under the fitted frozen-panel accumulated-error model; they are point estimates, not observed training outcomes.

## gradient_norm_transfer

![gradient_norm_transfer](gradient_norm_transfer.png)

Transfer of frozen-panel noise predictions to full-parameter training. The dashed line denotes equality. Intervals are obtained by resampling paired training steps within seeds. GSM8K uses A100 runs and ARC uses H100 runs.

## training_gradient_distribution

![training_gradient_distribution](training_gradient_distribution.png)

Distribution of logged full-parameter gradient norms. Each condition pools 450 optimization steps across three training seeds. Thin lines denote the 5th–95th percentile range, thick lines the interquartile range, open circles the median, and diamonds the 99th percentile. These are descriptive quantiles, not confidence intervals. GSM8K uses A100 runs and ARC uses H100 runs.

## downstream_accuracy

![downstream_accuracy](downstream_accuracy.png)

Paired downstream accuracy comparisons. Thin bars denote 95% Student-t intervals over three training seeds; thick bars denote 95% paired question-bootstrap intervals. Small points denote individual seeds. The GSM8K pretrained comparison has no pooled question interval because evaluations span GPU types. Seed intervals govern claims about differences between training rules.

## simulated_decode_savings

![simulated_decode_savings](simulated_decode_savings.png)

Simulated decoding savings under shortest-6. Left: savings based on logged training lengths with 95% bootstrap intervals. Right: sensitivity to generation caps using pilot lengths. These are decode-iteration savings, not measured wall-clock acceleration.

## matched_gradient_similarity_pilot

![matched_gradient_similarity_pilot](matched_gradient_similarity_pilot.png)

Matched-rollout gradient similarity. Cosine similarity with the full-group gradient on identical frozen-model pilot rollouts. Random-K points correspond to different masks. These are finite-sample discrepancies, not estimates of population bias. Exploratory 40-group pilot with group-dependent baselines; intended for the appendix.

## eps_wait_tradeoff

![eps_wait_tradeoff](eps_wait_tradeoff.png)

Bias and accumulated-error trade-off under epsilon-wait. Expected retained fraction is a proxy for generation cost, not measured runtime. Positive waiting probabilities preserve conditional unbiasedness while introducing additional variance. C0 corresponds to epsilon=1. The right panel reports projected accumulated error at N=150 under the frozen-panel decomposition. Connecting lines guide the eye between evaluated estimators; C1 is a separate reference estimator, not epsilon-wait evaluated at epsilon=0.

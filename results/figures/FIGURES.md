# Figures

Historical figures generated from committed experimental results using the original plotting pipeline, now superseded by `artifacts/scripts/`. Every number shown is tabulated in the cited source file.

## fig1_reward_by_length_rank.png

![fig1_reward_by_length_rank.png](fig1_reward_by_length_rank.png)

Reward rate by within-group length rank. In the training rollouts the two responses shortest-6 drops (ranks 7–8) are about as often correct as the kept six; in the 40-prompt pilot they were much less often correct. Source: `analysis/real/ROLLOUT_DIAGNOSTICS.md` §1.

## fig2_matched_gradient_cosine.png

![fig2_matched_gradient_cosine.png](fig2_matched_gradient_cosine.png)

Cosine between each rule's gradient and the full-group gradient on the same 40 pilot groups (lm_head subspace, frozen model). Finite-sample discrepancy, not population bias. Source: `results/metrics/matched_grpo_gradients_*`.

## fig3_offline_correction.png

![fig3_offline_correction.png](fig3_offline_correction.png)

Offline correction on 20 evaluation groups, constant baseline 0.5. Estimated inclusion probabilities give near-uniform weights (max 2.4–3.8), so HT barely changes shortest-6. Source: `results/metrics/censored_length_km_*`.

## fig4_eps_wait_tradeoff.png

![fig4_eps_wait_tradeoff.png](fig4_eps_wait_tradeoff.png)

Occasional full-group waiting (group-conditional weights). Its error is zero-mean and scales as √((1−ε)/ε); shortest-6's error is systematic. On 20 groups ε=0.2 is noisier than shortest-6 is biased; systematic error adds up across groups and steps, noise averages out. Source: `results/metrics/occasional_full_group_eps*`.

## fig5_confirmatory_accuracy.png

![fig5_confirmatory_accuracy.png](fig5_confirmatory_accuracy.png)

Paired bootstrap accuracy differences on 1,191 held-out GSM8K questions. Only full-group vs pretrained is distinguishable. One training seed; CIs cover question sampling only. Source: `results/metrics/gsm8k_confirmatory_paired_comparison_*`.

## fig6_synthetic_exact_bias.png

![fig6_synthetic_exact_bias.png](fig6_synthetic_exact_bias.png)

SYNTHETIC. Exact relative bias of each estimator in a 5-type toy policy (exact enumeration). HT with exact π and a constant baseline is exactly unbiased, as are both ε-wait variants; group baselines, plug-in q and caps are not. Source: `analysis/toy/FINDINGS_SYNTHETIC.md` §1.

## fig7_q_reliability_real.png

![fig7_q_reliability_real.png](fig7_q_reliability_real.png)

Reliability of estimated keep probabilities on real training lengths. Censored KM (C4) is close to calibrated in aggregate; uncensored pooled ECDF produces q̂≈0 for new extremes (weights hit the floor); group ECDF is a conditional 0/1 quantity. Source: `analysis/real/ROLLOUT_DIAGNOSTICS.md` §3.

## fig9_simulated_wait_savings.png

![fig9_simulated_wait_savings.png](fig9_simulated_wait_savings.png)

SIMULATED, not measured. Decode iterations saved per step by keeping the 6 shortest of 8, from real logged lengths. Without a binding cap the saving grows with prompts per step; a binding cap removes it. Band: 95% bootstrap CI (training lengths). Source: `analysis/real/SIMULATED_WAIT.md`.

## fig11_seed_accuracy.png

![fig11_seed_accuracy.png](fig11_seed_accuracy.png)

Accuracy difference to full-group training of the same seed on 1,191 held-out GSM8K questions, three training seeds (42 on Cronus H100 except C4, 43 and 44 on RCC A100). Blue: mean over seeds with a question bootstrap that resamples the same questions in every seed (ignores seed-to-seed variation); grey dots: single seeds; open diamonds: the seed-42 run repeated unchanged on an A100, which draws different rollouts. Differences are taken within a GPU type only, because greedy decoding differs across GPUs. Source: `analysis/real/SEED_ANALYSIS.md`.

## fig8_panel_rmse_vs_groups.png

![fig8_panel_rmse_vs_groups.png](fig8_panel_rmse_vs_groups.png)

Gradient panel (frozen model, many samples per prompt). Error of the update summed over N training steps with one fresh prompt per step, from each rule's within-prompt noise, per-prompt bias and shared (prompt-common) bias, all relative to a typical prompt's own gradient norm. It is in units of √N times that norm, which is the size of the true summed gradient when prompts share no gradient direction (as in the training-matched panel); the dashed line marks error equal to signal. Noise and per-prompt bias grow like √N; the shared bias grows like N. Uses the training-matched panel when committed. Source: `analysis/panel/PANEL_RESULTS_*.md`.

## fig10_panel_eq2_terms.png

![fig10_panel_eq2_terms.png](fig10_panel_eq2_terms.png)

Gradient panel, closed form (no resampling). Eq. 2 for shortest-6 with exact keep probabilities: the reward–length term Cov(q, r·s)/E[q] and the baseline term −b·E[q·s]/E[q], and the resulting kept-set bias at b = 0 and b = 0.5 (G-normalised, as in training). Bars: per-prompt norm relative to a typical prompt's own gradient; ticks: the part shared across prompts. The two terms partly cancel, so the bias is not their sum. Frozen model, LM-head score only. Source: `analysis/panel/PANEL_RESULTS_*.md`.

## fig12_cross_dataset_panel.png

![fig12_cross_dataset_panel.png](fig12_cross_dataset_panel.png)

Training-matched gradient panels (128 prompts × 64 responses, repetition penalty 1) on GSM8K and ARC-Challenge. Left: per-prompt bias relative to the RMS per-prompt gradient, 95% jackknife CI over prompts; open circles: bias left after the best single rescaling (shown where it differs). Right: within-prompt noise (SD) of one group's estimate, log scale. Sources: `analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64_rp1.md`, `analysis/panel/PANEL_RESULTS_arc_qwen1.5b_p128_s64_rp1.md`.

## fig13_cross_dataset_accuracy.png

![fig13_cross_dataset_accuracy.png](fig13_cross_dataset_accuracy.png)

Held-out accuracy difference to full-group training of the same seed (top row: full group vs pretrained). Thick bar: 95% question-bootstrap CI for the mean over seeds (treats the trained models as fixed); thin bar: 95% t-interval over the three seeds; grey dots: single seeds; diamonds: GSM8K seed-42 runs repeated unchanged on another GPU (not in the mean). GSM8K full vs pretrained has no question CI because seed 42 and seeds 43-44 were evaluated on different GPUs. Sources: `analysis/real/SEED_ANALYSIS.md`, `analysis/real/ARC_SEED_ANALYSIS.md`.

## fig14_norm_transfer.png

![fig14_norm_transfer.png](fig14_norm_transfer.png)

RMS full-parameter gradient norm of each rule relative to full group in training (paired by step, 3 seeds, 95% CI over steps) vs the frozen-model LM-head panel's prediction. Source: `analysis/real/NORM_TRANSFER.md`.

## fig15_eq2_cross_dataset.png

![fig15_eq2_cross_dataset.png](fig15_eq2_cross_dataset.png)

Terms of Eq. 2 for shortest-6 in closed form with exact q on the training-matched GSM8K and ARC panels: per prompt (bars, 95% jackknife CI) and shared across prompts (ticks). On both datasets the reward–length term exceeds the baseline term, so b = 0.5 lowers the bias.

# Interface note: weighting library ↔ training hooks ↔ evaluation

**For:** Tipireddy (TRL/vLLM training hooks) and Deepanshu (evaluation, logging, plots).
**From:** Aniket (keep probabilities, weights, censored estimation).
**Status:** the library and its tests exist on `aniket/keep-prob-weights`. No hook exists yet,
and nothing here has been run inside TRL. TRL facts below come from reading the installed
`trl==1.17.1` source (`trl/trainer/grpo_trainer.py`, `grpo_config.py`). Line numbers are for
that version.

## 1. What TRL 1.17.1 actually does (verified by reading source)

| Topic | Location | Behaviour |
|---|---|---|
| Rewards | `_calculate_rewards` (1648–1751) | Returns `rewards_per_func` [N_global, n_funcs], **gathered across processes** (1750). |
| Advantages | `_generate_and_score_completions` (2429), lines 2872–2929 | `advantages = rewards - mean over view(-1, num_generations)` (2884, 2904), divided by std unless `scale_rewards="none"` (2905). **No public hook.** |
| Process slice | 2933–2937 | Advantages are sliced to the local process **after** grouping. A group of G may span processes. |
| Output dict | 3017–3024 | `advantages` (local), `completion_mask`, ids, `num_items_in_batch`. **Raw rewards and lengths are not returned.** |
| Shuffle / split | `_prepare_inputs` 1610–1613 | The generation batch is shuffled, then split into `steps_per_generation` micro-batches after advantages are computed. |
| dr_grpo loss | 3285–3289 | `(per_token_loss * mask).sum() / (per_token_loss.size(0) * max_completion_length)`, divided by grad-accum steps. **Denominator = rows, not tokens or weights.** |
| other losses | 3274–3295 | `grpo`, `bnpo`, `dapo`, `cispo`: denominators depend on mask sums, which **breaks** the constant-G requirement. |
| truncation mask | 2604–2611 | `mask_truncated_completions=True` zeroes `completion_mask` of truncated rows (rows kept). |
| vLLM IS correction | 3268–3269 | Multiplies `per_token_loss` by the train/inference IS ratio. This is token-level, separate from our selection weights. |
| Defaults that must be overridden | `grpo_config.py` | `loss_type="dapo"`, `scale_rewards="group"`, `max_completion_length=512`, `vllm_importance_sampling_correction=True`, `beta=0.0`, `multi_objective_aggregation="sum_then_normalize"`. |

Consequence: applying the weights needs a `GRPOTrainer` subclass that overrides private
methods. That is the training hook (Tipireddy). No change to TRL itself is needed.

## 2. Required config for every condition C0–C5

```python
GRPOConfig(
    loss_type="dr_grpo",          # constant row denominator (§1)
    scale_rewards="none",         # no std scaling; our weights replace normalisation
    num_generations=8,            # G
    max_completion_length=...,    # team decision: README says 1024, EXP.md pilots used 2048
    beta=0.0,                     # if > 0, zero the loss mask of dropped rows (§4)
    mask_truncated_completions=False,  # otherwise completion_mask no longer gives lengths
    vllm_importance_sampling_correction=...,  # same value in ALL conditions
)
```

## 3. The hook (recommended shape, for Tipireddy)

Weights must be computed **before** TRL's advantages are used. They must be computed on the
**gathered** batch, so groups are complete, and **before** the process slice. Lowest-touch
version: stash the gathered rewards, call `super()`, then overwrite `advantages`.

```python
from grpo_straggler_bias.keep_prob import binom_keep_prob, eps_wait_incl_prob, shortest_k_mask
from grpo_straggler_bias.censored import PooledLengthEstimator, c3_keep_prob
from grpo_straggler_bias.weights import weighted_advantages

class StragglerGRPOTrainer(GRPOTrainer):
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        rpf = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._last_rewards_per_func = rpf            # [N_global, n_funcs], gathered
        return rpf

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        if not self.model.training or self.condition == "C0_trl":
            return out
        G = self.num_generations
        w = self.reward_weights.to(self._last_rewards_per_func.device)
        rewards = (self._last_rewards_per_func * w).nansum(1).view(-1, G)        # [B, G]
        local_len = out["completion_mask"].sum(1)                               # [N_local]
        lengths = self.accelerator.gather(local_len).view(-1, G).double()       # [B, G]
        mask, incl_prob, cap = self.select(lengths)    # condition-specific, see table below
        wa = weighted_advantages(rewards, mask, incl_prob,
                                 baseline=self.baseline_kind, cap=cap)          # all [B, G]
        n_local = out["completion_mask"].shape[0]
        sl = slice(self.accelerator.process_index * n_local,
                   (self.accelerator.process_index + 1) * n_local)
        out["advantages"] = wa.weighted_advantage.reshape(-1)[sl].to(out["advantages"])
        self._log_weights(wa, lengths, ...)            # §5
        return out
```

Notes:
* Gathered rows are ordered process by process, with each prompt's G completions contiguous.
  TRL itself relies on this at 2884. `gather(completion_mask.sum(1))` uses the same order as
  the gathered rewards.
* NaN rewards (unscorable) are mapped to 0 by `nansum` here. TRL instead excludes them from
  the group mean (2878–2929). If unscorable completions occur, decide how to treat them.
* `out["advantages"]` is overwritten before `_prepare_inputs` shuffles and splits (1611–1613),
  so per-row values travel with their rows.
* Copying the whole of `_generate_and_score_completions` would also work, but it is ~600
  lines. The override above touches only two private methods. Pin `trl==1.17.1` either way.

Per-condition `select(lengths)` (definitions unchanged from the proposal):

| ID | mask | incl_prob | cap | baseline |
|---|---|---|---|---|
| C0 | all True | `None` | – | team choice (TRL default = group mean = `kept_mean`; RLOO = `weighted_loo`) |
| C1 | shortest-K | `None` | – | `kept_mean` (standard GRPO on kept set) |
| C2 | random-K | `None` | – | `kept_mean` |
| C3 | shortest-K | `c3_keep_prob(lengths, mask, K, f_source=...)` | – | **open** |
| C4 | shortest-K | `PooledLengthEstimator(G, K, censored=True).step(lengths, mask)` | 10 | **open** |
| C5 | all True w.p. ε else shortest-K | `eps_wait_incl_prob(q, 0.2)`, q from C3/C4 source | – | **open** |

* `baseline=` and `f_source=` are required arguments with no default. Those choices belong
  to the team.
* Shortest-K: `estimators.select_completions(..., "shortest")` (index tie-break) or
  `keep_prob.shortest_k_mask` (seeded random tie-break). Both are fine in expectation (see
  derivation.md §1). The random version matches the logged q exactly per response.
* C5 coin: it must be identical on all ranks and shared by all prompts in the step. For
  example, `torch.Generator().manual_seed(seed * 1_000_003 + self.state.global_step)`.
* C4 estimator state: update it with *gathered* lengths, so every rank holds identical state.
  The buffer (last 20 steps) is not saved in TRL checkpoints. Persist it if runs are resumed.
* C4 uses only kept lengths and the K-th shortest. The library never reads dropped lengths,
  and this is tested.

## 4. Invariants the hook must preserve

1. **Weights before advantages.** `weighted_advantage = mask · w · (r − b)` replaces TRL's
   advantages. Dropped responses never enter any baseline (tested, NaN-safe).
2. **Loss denominator = constant G per prompt.** Keep dropped rows in the batch with
   advantage 0. Do not remove them (removal changes `per_token_loss.size(0)` to B·K) and do
   not renormalise by K or Σw. With `dr_grpo` the denominator is then
   rows × `max_completion_length`, identical across conditions.
3. If `beta > 0` (KL), dropped rows would still contribute KL gradient. Also zero their
   `completion_mask`; the dr_grpo denominator counts rows, so it does not change.
4. Keep `scale_rewards="none"`. Std scaling would multiply every response by a
   group-dependent factor and break HT unbiasedness.
5. Apply weighting in train mode only, not in eval.

## 5. Per-response fields to log (for Deepanshu)

One row per completion per step: `step`, `condition`, `seed`, `prompt_id`, `completion_idx`,
`length` (generated tokens), `stop_reason` (`eos` / `truncated`: last token not in
eos/pad, as TRL computes at 2395–2397), `reward`, `mask` (kept), `q`, `pi` (= q, K/G, 1, or
ε+(1−ε)q), `w` (after cap), `w_raw` (= 1/pi), `baseline_kind`, `baseline`, `advantage`
(r − b), `weighted_advantage`, plus `c5_wait` (bool) and the C4 estimator's
`last_used_current` / buffer size.

Per step: `weight_diagnostics(wa.weight, wa.mask, raw_weights=1/pi, cap=cap)` returns ESS
(pooled and per group), max, p50/p90/p99, and fraction capped. Caveat: uncapped exact-q
weights have infinite variance (derivation.md §4), so their max, p99 and ESS do not settle
as the number of steps grows.

## 6. Gradient-bias measurement and the relative-error metric

* Use the same estimator definition as training: (1/G) Σ_i weighted_advantage_i · s_i
  (`weights.gradient_estimate`), with s_i the (sketched) per-response gradient.
* Scale factors differ by condition even without selection bias: C0 with group mean = 7/8,
  C2 kept-mean /K = 5/6, and /G = 5/8 (derivation.md §9). Relative error
  ‖ĝ − ∇J‖/‖∇J‖ mixes scale and direction. Report cosine as well, and either a
  scale-matched error (min_c ‖c ĝ − ∇J‖/‖∇J‖) or state the factor per condition.
* Do not quote standard errors of uncapped HT/LOO estimators computed as std/√N (infinite
  variance). Use the capped conditions, or bootstrap over prompts with care.
* Simulated wait-time savings, such as the exponential-model 45%, must be reported
  separately from any measured speedup.

## 7. Requests and open items

* **Tipireddy:** implement §3 as a subclass, pin TRL, and confirm §2. Also decide the
  tie-break and the C5 coin seeding, and whether `beta > 0` is used.
* **Deepanshu:** log §5. EXP.md:305 ("zero selection probability ⇒ IPW cannot recover") holds
  *given the group* but not for the marginal q under shortest-K. Only a hard deadline breaks
  positivity (derivation.md §5, §8). The README and EXP.md disagree on the completion cap
  (1024 vs 2048).
* **Team decisions (not made in code):** baseline for C3–C5; definition of F for C3
  (`group_ecdf` / `pooled_uncensored` / `oracle`); q source for C5; whether the current step
  is included in the C4 KM pool (`include_current`, default False).

# Project state

Short, dated entries. Mark only what was actually verified, and how.

- **2026-11-16 (Aniket; branch `aniket/keep-prob-weights`)**: Keep-prob (Eq. 1 + tie-aware), HT weights/baselines, C5 pi and C4 KM/pooled estimators added under `src/grpo_straggler_bias/`. Verified by `pytest` (fast: exact-enumeration tests; `-m slow`: MC) on SYNTHETIC models only: Eq. 1/2, HT unbiased with exact q and constant b, weighted-LOO and HT-LOO biased under shortest-K, C5 needs pi, cap bias, KM vs known S. Exact 1/q has infinite variance (continuous F). Nothing has been run inside TRL or on GSM8K. Interface for the hook: `docs/interface_weights.md`.
  Open team decisions: baseline for C3–C5; F definition for C3; q source for C5; C4 `include_current`; completion cap (README 1024 vs EXP.md 2048).
- **2026-11-18 (Aniket; branch `aniket/analysis-review`)**: Reviewed Deepanshu's GSM8K experiments (`docs/review_findings.md`). Verified on CPU from committed logs: training rollouts show no length–reward gap (Long2 − Short6 −0.1 pp [−3.9, +3.8], 300 groups) unlike the pilot (−14.6 pp); C4 KM q̂ is calibrated in aggregate on real lengths, while the uncensored pooled ECDF fails positivity; `online_wait` ε-wait is exactly unbiased (enumeration). Poster figures are in `results/figures/`. Recommendation: run the proposal's 128×64 gradient panel before trying a larger model.
  Open: deviations to state in the report (C5 ε=0.5 with group-conditional weights; 1 prompt/step × 150 steps; one seed).

# Gradient panel: measuring bias directly

**For:** the team (whoever runs it next). **Owner:** Aniket.

## What it measures

The offline diagnostics in EXP.md compare one realized estimate with one realized
full-group gradient. That mixes bias with sampling noise. The panel (proposal §2.4) samples
many responses per prompt and then resamples groups of 8. This gives each rule's *expected*
update, so bias and variance can be reported separately.

* **Population.** Each prompt's S sampled responses are treated as its population, and groups
  are drawn *with replacement*. The population is then known exactly, and the tie-aware keep
  probability from the S lengths is exact. That gives an exact-q HT ("C3*") whose bias is 0
  by construction; its measured value is the Monte Carlo floor.
* **Scores.** The LM-head (output-projection) component of ∇log π(y), computed from forward
  passes only and compressed to 8,192 dims by a Kronecker Gaussian sketch, which preserves
  inner products in expectation. Scores are centred within each prompt (E[s] = 0).
* **Rules.** C0 (group mean, RLOO, b = 0.5); C1 and C2 (kept mean, b = 0.5); C3* exact-q HT
  (b = 0.5, weighted LOO, HT-LOO); C3 group ECDF; C4* exact q with cap 10; C4 online censored
  KM (windows of 20 and 160 groups); C5 with ε ∈ {0.2, 0.5}, both marginal-π and
  group-conditional.

## Run

Local (Apple MPS). On an 8 GB M1 under memory pressure the first 16 prompts took 153 min
(about 9.6 min per prompt, 4–21 tok/s), so 64 × 32 takes roughly 10 h:

```bash
.venv/bin/python analysis/panel/generate_panel.py --prompts 64 --samples 32 --chunk 16 \
    --max-new-tokens 1024 --out data/panel/qwen1.5b_p64_s32
```

Cronus (L40S, full 128 × 64, 2048-token cap; same `.venv` as EXP.md):
`mkdir -p logs/sbatch && sbatch slurm/gradient_panel.sbatch`. The L40S runtime has not been
measured; the job is resumable, so resubmit if it hits the 6 h limit. On CUDA the score is
computed in fp32 by default.

Both runs are resumable. The sketches go to `data/` (gitignored, about 33 KB per response),
so commit only the summary.

## Verify, then analyse

```bash
.venv/bin/python analysis/panel/verify_sketch.py data/panel/<name>      # vs CPU autograd
.venv/bin/python analysis/panel/analyze_panel.py data/panel/<name>      # ~minutes on CPU
.venv/bin/python analysis/poster/make_figures.py                        # adds fig8
```

Outputs: `analysis/panel/PANEL_RESULTS_<name>.md` and
`results/metrics/gradient_panel_<name>/summary.json`.

## Pitfalls found while building it (Apple MPS, torch 2.9)

* Matmuls against a large transposed matrix, or with operands larger than ~2e7 elements, or
  simply with the model resident in memory, silently returned wrong values. The sketch
  projections therefore run on CPU in float32. `verify_sketch.py` catches any regression;
  observed error is 0.3–0.6%, from the fp16 forward pass.
* The allocator cache grew past physical memory during long generations. The script sets
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6` and `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0` on macOS.
* fp16 generation overflows in Qwen2.5 (NaN sampling probabilities), so generation runs in
  bf16. bf16 scoring is too imprecise (30–40% sketch error), so scoring converts the same
  weights to fp16 in place (an exact round trip for these checkpoints).
* Even in bf16, `torch.multinomial` sporadically sees inf/nan probabilities. The script
  re-draws that chunk with a new, logged seed (`generation_attempt` in each response row), up
  to 10 times per chunk. In the local run (before re-drawing existed) one NaN crashed the
  process at prompt 5; after it was added, 8 re-draws occurred in prompts 5–16, and prompt 13
  failed three times in a row, exhausting the original 3-try limit (the run resumes cleanly).
  Re-drawing conditions on "no NaN occurred", which is a slight deviation from pure sampling;
  the analysis treats the saved responses as the population, so the estimand is unaffected.

## Caveats

* Frozen pretrained policy.
* Only the LM-head score.
* The population is the S sampled responses per prompt.
* A 1,024-token cap in the local run (the longest training response was 1,047 tokens).
* One panel.

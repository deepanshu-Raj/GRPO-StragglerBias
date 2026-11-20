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

Local (Apple MPS). On an 8 GB M1 under memory pressure the full 64 × 32 run took about 10 h
(about 9.6 min per prompt, 4–25 tok/s):

```bash
.venv/bin/python analysis/panel/generate_panel.py --prompts 64 --samples 32 --chunk 16 \
    --max-new-tokens 1024 --out data/panel/qwen1.5b_p64_s32
```

Cronus (L40S, full 128 × 64, 2048-token cap; same `.venv` as EXP.md):
`mkdir -p logs/sbatch && sbatch slurm/gradient_panel.sbatch`. The L40S runtime has not been
measured; the job is resumable, so resubmit if it hits the 6 h limit. On CUDA the score is
computed in fp32 by default.

RCC Midway3 (`--account=cmsc35428`, partition `gpu`, RTX 6000; the account's access to `gpu` was checked with `sbatch --test-only`). Compute nodes have
no internet, so set up once on a login node, with the repo cloned on scratch:

```bash
ssh <CNetID>@midway3.rcc.uchicago.edu
cd /scratch/midway3/$USER
git clone https://github.com/deepanshu-Raj/GRPO-StragglerBias.git && cd GRPO-StragglerBias
git checkout aniket/gradient-panel
bash slurm/rcc_setup.sh               # Python 3.12 env on scratch + offline model/GSM8K cache
sbatch slurm/gradient_panel_rcc.sbatch
squeue -u $USER                       # monitor; logs in logs/sbatch/
```

The job generates, verifies the sketches and runs the analysis. Then copy the two small result
files back (from the laptop):

```bash
scp -r <CNetID>@midway3.rcc.uchicago.edu:/scratch/midway3/<CNetID>/GRPO-StragglerBias/results/metrics/gradient_panel_qwen1.5b_p128_s64 results/metrics/
scp <CNetID>@midway3.rcc.uchicago.edu:/scratch/midway3/<CNetID>/GRPO-StragglerBias/analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64.md analysis/panel/
```

On A100 the job generates in bf16; on RTX 6000 (no native bf16) in fp32. Scoring is fp32 on
CUDA. The sbatch fails fast if the GPU architecture is missing from the PyTorch build. The
account and partition follow the RCC docs; whether `cmsc35428` may use `gpu` was not checked
(`rcchelp sinfo` or `sacctmgr list assoc account=cmsc35428 format=Partition` on a login node
tells you). Runtime is unmeasured; the 12 h limit is below the partition's 36 h maximum, and
the job resumes if resubmitted.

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
  projections therefore run on CPU in float32. `verify_sketch.py` catches any regression.
  Local 64 × 32 run, prompts 0–3, 31, 32, 47, 52 and 63 (two longest responses each), checked
  with `--prompt-ids`: relative error 0.25–0.73% from the fp16 forward pass, and 7e-6 for the
  fp32-rescored prompt 31.
* The allocator cache grew past physical memory during long generations. The script sets
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6` and `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0` on macOS.
* fp16 generation overflows in Qwen2.5 (NaN sampling probabilities), so generation runs in
  bf16. bf16 scoring is too imprecise (30–40% sketch error), so scoring converts the same
  weights to fp16 in place (an exact round trip for these checkpoints).
* Even in bf16, `torch.multinomial` sporadically sees inf/nan probabilities. The script
  re-draws that chunk with a new, logged seed (`generation_attempt` in each response row), up
  to 10 times per chunk. Final tally for the local 64 × 32 run:
  * 14 chunks (224 of 2,048 responses, in 12 prompts) were saved from their second attempt.
  * The process crashed four times: once at prompt 5 (before re-drawing existed), at prompts 13
    and 32 (3-try limit), and at prompt 52 (all 10 tries). Each prompt succeeded on the first
    try after a restart, so the failures depend on process state, not on the prompt. A
    restart loop is enough.
* fp16 scoring overflowed (non-finite hidden states) on every response of prompt 31. Its
  responses were re-scored on CPU in fp32 with `--device cpu --score-dtype fp32
  --rescore-nonfinite --no-generate`, which is recorded under `rescored` in meta.json.
  Re-drawing conditions on "no NaN occurred", which is a slight deviation from pure sampling;
  the analysis treats the saved responses as the population, so the estimand is unaffected.

## Caveats

* Frozen pretrained policy.
* Only the LM-head score.
* The population is the S sampled responses per prompt.
* A 1,024-token cap in the local run (the longest training response was 1,047 tokens).
* One panel.

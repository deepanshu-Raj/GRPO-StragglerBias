#!/bin/bash
# Full gradient panel (proposal §2.4) on RCC Midway3: 128 GSM8K train prompts x 64 responses,
# Qwen2.5-1.5B, 2048-token cap; then sketch verification and the analysis, in the same job.
# First run `bash slurm/rcc_setup.sh` once on a login node (compute nodes are offline).
# Submit from the repo root:  sbatch slurm/gradient_panel_rcc.sbatch
# Resumable: if it hits the time limit, resubmit and it continues where it stopped.
#
# GPU: RTX 6000 (no native bf16, so fp32 generation; fits in 24 GB). RCC rejects OR'd
# constraints ("a100|rtx6000": Access/permission denied), so one type is pinned; on 2026-11-20
# the RTX 6000 nodes had the earliest start. For the single A100 node use --constraint=a100
# (bf16 generation). V100 is avoided only because the cu128 wheel's V100 support was not
# checked; the check below fails fast if the GPU is unsupported.
#SBATCH --job-name=grad-panel
#SBATCH --account=cmsc35428
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sbatch/%x-%j.out
#SBATCH --error=logs/sbatch/%x-%j.err

set -eo pipefail
export USE_CONDA_CACHE=0
module load python/miniforge-25.3.0
source activate /scratch/midway3/$USER/envs/grpo312
set -u
source env/cluster.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# rp1 = repetition penalty 1.0, as in training (TRL). The first run (qwen1.5b_p128_s64, job
# 63626885) inherited 1.1 from Qwen's generation_config.json; it is re-analysed below so its
# summary records that.
OUT=data/panel/qwen1.5b_p128_s64_rp1
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date -u); commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available"
cap = torch.cuda.get_device_capability()
arch = f"sm_{cap[0]}{cap[1]}"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), arch)
assert arch in torch.cuda.get_arch_list(), f"{arch} not in {torch.cuda.get_arch_list()}"
x = torch.randn(256, 256, device="cuda")
assert torch.allclose((x @ x).cpu(), x.cpu() @ x.cpu(), atol=1e-3)
EOF

python -u analysis/panel/generate_panel.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompts 128 --samples 64 --chunk 64 \
  --max-new-tokens 2048 --repetition-penalty 1.0 \
  --out "$OUT"

python -u analysis/panel/verify_sketch.py "$OUT" --prompt-ids 0 1 63 64 126 127
python -u analysis/panel/analyze_panel.py "$OUT"
[ -d data/panel/qwen1.5b_p128_s64 ] && python -u analysis/panel/analyze_panel.py data/panel/qwen1.5b_p128_s64
echo "Done at $(date -u). Copy back results/metrics/gradient_panel_qwen1.5b_p128_s64{,_rp1}/ and"
echo "analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64{,_rp1}.md"

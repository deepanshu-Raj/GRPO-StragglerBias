#!/bin/bash
# Full gradient panel (proposal §2.4) on Cronus: 128 GSM8K train prompts x 64 responses,
# Qwen2.5-1.5B, 2048-token cap. Uses the same .venv and partition as the project environment.
# Resumable: if it hits the time limit, resubmit and it continues where it stopped.
# Afterwards, on any machine (CPU is fine):
#   python analysis/panel/verify_sketch.py data/panel/qwen1.5b_p128_s64
#   python analysis/panel/analyze_panel.py data/panel/qwen1.5b_p128_s64
#
# Submit from the repo root:  sbatch slurm/gradient_panel.sbatch
# (Interactive alternative, example: srun --partition=l40s --qos=gpu --gres=gpu:l40s:1
#  --cpus-per-task=8 --mem=32G --time=06:00:00 --pty bash, then run the python command below.)
#SBATCH --job-name=grad-panel
#SBATCH --partition=l40s
#SBATCH --qos=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/sbatch/%x-%j.out
#SBATCH --error=logs/sbatch/%x-%j.err

set -euo pipefail

module load python/3.12.12
source env/cluster.sh
source .venv/bin/activate

echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date -u); commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u analysis/panel/generate_panel.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompts 128 --samples 64 --chunk 64 \
  --max-new-tokens 2048 \
  --out data/panel/qwen1.5b_p128_s64

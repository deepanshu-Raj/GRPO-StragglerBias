#!/bin/bash
# Online training runs left in the project, on RCC Midway3 (A100, native bf16).  [Aniket]
#   task 0      greedy eval of the pretrained model (calibration: must reproduce 715/1191)
#   tasks 1-15  {full, shortest, random, occasional-full, c4} x seeds {42, 43, 44}:
#               150-step training (scripts/train_grpo_online_correction.py), then greedy eval
#               on the same 1,191 held-out GSM8K questions as the confirmatory runs.
#   Order = priority (the only A100 node is shared): 1 = C4 seed 42; 2-6 = seed 43;
#   7-11 = seed 44; 12-15 = RCC replicas of the four seed-42 Cronus runs (optional).
# Prerequisites (login node, once): bash slurm/rcc_setup.sh, and data/gsm8k_main saved with
#   python -c "from datasets import load_dataset as l; l('openai/gsm8k','main').save_to_disk('data/gsm8k_main')"
# Submit from the repo root:  sbatch slurm/train_online_correction_rcc.sbatch
# Each task is idempotent: finished training or eval outputs are skipped on resubmission.
#SBATCH --job-name=grpo-online
#SBATCH --account=cmsc35428
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/sbatch/%x-%A_%a.out
#SBATCH --error=logs/sbatch/%x-%A_%a.err

set -eo pipefail
export USE_CONDA_CACHE=0
module load python/miniforge-25.3.0
source activate /scratch/midway3/$USER/envs/grpo312
set -u
source env/cluster.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src

TASKS=("" "c4 42"
  "full 43" "shortest 43" "random 43" "occasional-full 43" "c4 43"
  "full 44" "shortest 44" "random 44" "occasional-full 44" "c4 44"
  "full 42" "shortest 42" "random 42" "occasional-full 42")
T=$SLURM_ARRAY_TASK_ID
echo "Job ${SLURM_ARRAY_JOB_ID}_${T} on $(hostname) at $(date -u); commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

EVAL_ARGS=(--examples 1191 --skip 128 --seed 42 --max-new-tokens 2048 --batch-size 4)
if [ "$T" -eq 0 ]; then
  PREFIX=results/metrics/gsm8k_confirmatory_pretrained_constant_baseline_qwen2.5-1.5b_t1.0_seed42_rcc
  [ -f "${PREFIX}_summary.json" ] || python -u scripts/evaluate_gsm8k.py --output-prefix "$PREFIX" "${EVAL_ARGS[@]}"
  exit 0
fi

read -r M S <<< "${TASKS[$T]}"
RUN=$(python -c "import sys; sys.path.insert(0,'scripts'); from train_grpo_online_correction import run_name; print(run_name('$M', $S, 0.5))")
echo "task $T: method=$M seed=$S run=$RUN"

if [ ! -f "results/metrics/$RUN/train_summary.json" ]; then
  rm -rf "results/metrics/$RUN" "checkpoints/$RUN"  # partial run from an earlier attempt
  python -u scripts/train_grpo_online_correction.py --method "$M" --seed "$S"
fi
PREFIX=results/metrics/gsm8k_confirmatory_${RUN}
[ -f "${PREFIX}_summary.json" ] || python -u scripts/evaluate_gsm8k.py \
  --model-path "checkpoints/$RUN/final" --output-prefix "$PREFIX" "${EVAL_ARGS[@]}"
echo "Done at $(date -u)"

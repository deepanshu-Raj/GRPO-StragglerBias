#!/bin/bash
#SBATCH --job-name=grpo-smoke
#SBATCH --time=00:05:00
#SBATCH --output=logs/sbatch/%x-%j.out
#SBATCH --error=logs/sbatch/%x-%j.err

set -euo pipefail

module load python/3.12.12

echo "Job: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "UTC: $(date -u)"
echo "Chicago: $(TZ=America/Chicago date)"
echo "Python: $(python --version)"
echo "Python path: $(which python)"

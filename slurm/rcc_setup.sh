#!/bin/bash
# One-time setup on an RCC Midway3 LOGIN node (compute nodes have no internet).  [Aniket]
# Run from the repo root, with the repo cloned on scratch:
#   cd /scratch/midway3/$USER && git clone https://github.com/deepanshu-Raj/GRPO-StragglerBias.git
#   cd GRPO-StragglerBias && git checkout aniket/gradient-panel && bash slurm/rcc_setup.sh
#
# Creates a Python 3.12 environment on scratch (the repo needs >= 3.12; Midway3's standard
# python module is 3.11), installs the same pins as EXP.md, and pre-downloads the pinned model
# and GSM8K into the repo's HF cache (env/cluster.sh) so the GPU job can run offline.
set -eo pipefail

SCR=/scratch/midway3/$USER
ENV=$SCR/envs/grpo312
export PIP_CACHE_DIR=$SCR/.cache/pip
export CONDA_PKGS_DIRS=$SCR/.cache/conda-pkgs
export USE_CONDA_CACHE=0 # RCC docs: set before loading miniforge
module load python/miniforge-25.3.0

[ -d "$ENV" ] || mamba create -y -p "$ENV" python=3.12
source activate "$ENV" # RCC docs: never `conda init` on Midway
set -u

python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r env/requirements-lock.txt
python -m pip install -e . --no-deps # makes `grpo_straggler_bias` importable
python -m pip check

source env/cluster.sh # HF_HOME=<repo>/.cache/huggingface
python - <<'EOF'
import sys
sys.path.insert(0, "analysis/panel")
from datasets import load_dataset
from huggingface_hub import snapshot_download
from generate_panel import REVISIONS

m = "Qwen/Qwen2.5-1.5B-Instruct"
print(snapshot_download(m, revision=REVISIONS[m]))
print(load_dataset("openai/gsm8k", "main"))
EOF
mkdir -p logs/sbatch
echo "Setup done. Submit with: sbatch slurm/gradient_panel_rcc.sbatch"

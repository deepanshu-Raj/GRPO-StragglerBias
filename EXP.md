# GRPO-StragglerBias — Experimental Setup & Log

This document tracks the computational environment, reproducibility settings, experimental milestones, and execution instructions.

## 1. Environment

Validated on November 15, 2026.

| Component | Configuration |
|---|---|
| Cluster | UChicago Cronus |
| GPU | NVIDIA L40S / H100 |
| Python | 3.12.12 |
| PyTorch | 2.9.1 + CUDA 12.8 |
| TRL | 1.17.1 |
| Transformers | 5.22.2 |
| Dependencies | `env/requirements-lock.txt` |

### Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r env/requirements-lock.txt
python -m pip check
```

### Persistent artifact storage

All Hugging Face artifacts are cached within this repository.

```bash
source env/cluster.sh
```

The script sets `HF_HOME` to `<repo>/.cache/huggingface`.

| Artifact | Identifier / Location |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Dataset | `openai/gsm8k`, `main` |
| Dataset location | `data/gsm8k_main/` |
| Dataset size | 7,473 train / 1,319 test |

Model and dataset files are excluded from version control.

## 2. Cluster Execution

Interactive L40S allocation:

```bash
srun --partition=l40s --qos=gpu \
  --gres=gpu:l40s:1 \
  --cpus-per-task=8 \
  --mem=32G \
  --time=02:00:00 \
  --pty bash
```

GPU experiments use interactive Slurm sessions managed through `tmux`, with persistent logs under `logs/srun/`.

## 3. Experimental Configuration

Initial research configuration:

| Parameter | Value |
|---|---|
| Training objective | Dr. GRPO |
| Group size (G) | 8 |
| Retained completions (K) | 6 |
| Completion cap | 1,024 tokens |
| Reward scaling | None |
| Initial training | 100–150 steps, one seed |

Experimental conditions: C0 (full group), C1 (shortest-K), C2 (random-K), and C3 (oracle correction, definition pending).

## 4. Milestone Log

**S1 — Environment and estimator validation: PASS**

- CUDA/PyTorch environment validated on L40S.
- TRL advantage and loss implementations inspected.
- Completion-selection and advantage-estimation primitives implemented.
- Dr. GRPO loss and autograd tests completed.
- Verification: **10/10 unit tests passed**.

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

**S2.1 — Model and dataset smoke test: PASS**

- Qwen2.5-0.5B-Instruct loaded successfully.
- Model parameters: 494,032,768.
- GPU peak allocated memory: 1.01 GB.
- Inference successful with 128-token smoke-test cap.
- Model and GSM8K dataset stored on persistent storage.

```bash
python scripts/smoke_model_data.py
```

## S2.3 — Generation Pilot (2026-11-15)

- Model: Qwen2.5-0.5B-Instruct (pinned revision).
- Dataset: GSM8K train, 40 prompts × 8 completions.
- Decoding: temperature=1.0, top_p=1.0, top_k=0.
- Maximum completion length: 2048 tokens.
- Reward: numeric exact match using final #### or boxed answer.
- Tests: 18/18 passing.

### Results
- Correctness: 33/320 (10.31%).
- Parseable answers: 47.81%.
- Informative groups: 20/40 (50%).
- Median length: 275.5 tokens.
- P90 length: 1372.7 tokens.
- Truncation at 2048: 7.19%.

### Findings
- Strict #### parsing substantially undercounted correct answers.
- The expanded reward parser improved coverage, but remains heuristic.
- Some generations were incoherent or excessively long.
- The earlier P0/P1 pilot comparison was not paired due to
  sampling differences.

### Next
Compare Qwen2.5-0.5B and 1.5B under matched prompts and
sampling settings (temperature=0.8), then benchmark training
memory and throughput before choosing the C0 model.


---

*Expand this log as experiments are implemented and validated.*
# Reproducibility

The committed results are the reference experimental snapshot.
The configuration manifest is provided for documentation;
training scripts retain their original validated defaults.

## Environment

Use Python 3.12. The original CUDA environment is specified
in `env/requirements-lock.txt`.

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r env/requirements-lock.txt
python -m pip install -e . --no-deps
python -m pip install matplotlib

source env/cluster.sh
```

Full-parameter training requires a CUDA GPU with native BF16
support. Publication artifact generation does not require a GPU.

## Model and Dataset Preparation

Run once on a machine with internet access:

```python
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
)

load_dataset(
    "openai/gsm8k",
    "main",
).save_to_disk("data/gsm8k_main")

revision = "210d026faf9955653af8916fad021475a3f00453"

load_dataset(
    "allenai/ai2_arc",
    "ARC-Challenge",
    revision=revision,
).save_to_disk("data/arc_challenge")

Path("data/arc_challenge/revision.txt").write_text(
    revision + "\n"
)
```

Subsequent execution can use the local model and dataset cache.

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
```

## Tests

```bash
python -m pytest -q
```

Run the longer Monte Carlo verification tests separately:

```bash
python -m pytest -q -m slow
```

The fast suite includes exact inclusion-probability checks,
estimator identities, correction implementations, reward
parsing and gradient-panel analysis.

## Gradient Panels

See [gradient_panel.md](gradient_panel.md) for generation,
verification and analysis commands.

## Training

The primary training conditions are:

| Condition | Method argument |
|---|---|
| C0 | full |
| C1 | shortest |
| C2 | random |
| C4 | c4 |
| C5 | occasional-full |

C3 is evaluated in frozen-policy gradient experiments,
not in the primary downstream training comparison.

Example GSM8K reproduction:

```bash
python scripts/train_grpo_online_correction.py \
    --method full \
    --seed 42 \
    --steps 150 \
    --run-name reproduction_gsm8k_full_seed42
```

Example ARC-Challenge reproduction:

```bash
python scripts/train_grpo_arc.py \
    --method full \
    --seed 42 \
    --steps 150 \
    --run-name reproduction_arc_full_seed42
```

Repeat with the five method arguments and seeds 42, 43
and 44 to reproduce the primary experimental grid.

Use distinct run names to avoid overwriting committed
experimental results.

## Evaluation

GSM8K:

```bash
python scripts/evaluate_gsm8k.py \
    --model-path checkpoints/reproduction_gsm8k_full_seed42/final \
    --output-prefix results/metrics/reproduction_gsm8k_full_seed42 \
    --examples 1191 \
    --skip 128 \
    --seed 42 \
    --batch-size 4 \
    --max-new-tokens 2048
```

ARC-Challenge:

```bash
python scripts/evaluate_arc.py \
    --model-path checkpoints/reproduction_arc_full_seed42/final \
    --output-prefix results/metrics/reproduction_arc_full_seed42 \
    --examples 1172 \
    --seed 42 \
    --batch-size 4 \
    --max-new-tokens 2048
```

Omit `--model-path` to evaluate the pretrained reference.

## Statistical Analysis

The following scripts analyze the original committed
experimental records:

```bash
python analysis/real/seed_analysis.py
python analysis/real/arc_seed_analysis.py
python analysis/real/norm_transfer.py
python analysis/real/rollout_diagnostics.py
python analysis/real/simulated_wait.py
```

ARC accuracy analysis requires the local ARC dataset.
Run these commands in a separate working copy to preserve
the reference numerical summaries.

## Publication Artifacts

From the repository root:

```bash
python artifacts/scripts/plot_concepts.py
python artifacts/scripts/plot_empirical.py
python artifacts/scripts/generate_tables.py --no-render
python artifacts/scripts/make_numbers.py
```

To render tables as PDF, PNG and SVG, install LaTeX and
Poppler, then omit `--no-render`.

The generated files are stored under `artifacts/`.

## Experimental Scope

All selection and correction conditions generate the complete
response group before masking or weighting contributions.

The repository includes structured rollout records, evaluation
predictions, training metrics, and numerical summaries.

Raw gradient sketches, model checkpoints and downloaded
datasets are excluded from version control.

Exact numerical reproduction of GPU training is not
guaranteed across hardware and software configurations.

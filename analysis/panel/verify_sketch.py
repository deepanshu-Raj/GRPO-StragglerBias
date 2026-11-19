"""Spot-check panel sketches against an independent CPU float32 autograd computation.

For a few saved responses, recompute d/dW sum_t log softmax(W h_t)[y_t] with autograd on CPU
(W = a detached copy of the LM-head weight, so only the output-projection role is
differentiated), apply the same Kronecker sketch, and compare with the saved sketch.

    .venv/bin/python analysis/panel/verify_sketch.py data/panel/<name> [--per-prompt 2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
from generate_panel import load_gsm8k_train  # noqa: E402
from train_grpo_full_finetune import make_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", type=Path)
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--max-prompts", type=int, default=4)
    ap.add_argument(
        "--prompt-ids", type=int, nargs="*", help="check these prompts instead of the first ones"
    )
    args = ap.parse_args()
    meta = json.loads((args.panel / "meta.json").read_text())
    tok = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        meta["model"], revision=meta["revision"], dtype=torch.float32
    ).eval()
    g = torch.Generator().manual_seed(meta["sketch_seed"])
    R1 = torch.randn(meta["d1"], meta["hidden"], generator=g) / meta["d1"] ** 0.5
    R2 = torch.randn(meta["d2"], meta["vocab"], generator=g) / meta["d2"] ** 0.5
    ds = load_gsm8k_train()
    errs = []
    done = sorted(
        int(p.stem.split("_")[1]) for p in args.panel.glob("sketch_*.npy") if ".tmp" not in p.name
    )
    for i in args.prompt_ids if args.prompt_ids else done[: args.max_prompts]:
        rows = [
            json.loads(x) for x in (args.panel / f"responses_{i}.jsonl").read_text().splitlines()
        ]
        sk = np.load(args.panel / f"sketch_{i}.npy")
        enc = tok.apply_chat_template(
            make_prompt(ds[rows[0]["dataset_idx"]]["question"]),
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = enc if isinstance(enc, torch.Tensor) else enc["input_ids"]
        P = ids.shape[1]
        # check the longest responses: they are where size-dependent backend bugs show up
        for j in np.argsort([-r["length"] for r in rows])[: args.per_prompt]:
            r = rows[j]
            comp = r["completion_ids"] + ([r["eos_id"]] if r["finished_eos"] else [])
            seq = torch.cat([ids[0], torch.tensor(comp)])
            with torch.no_grad():
                h = model.model(input_ids=seq[None]).last_hidden_state[0, P - 1 : P + len(comp) - 1]
            W = model.lm_head.weight.detach().clone().requires_grad_(True)
            torch.log_softmax(h @ W.T, -1)[
                torch.arange(len(comp)), torch.tensor(comp)
            ].sum().backward()
            ref = (R2 @ W.grad @ R1.T).reshape(-1).numpy()
            e = float(np.linalg.norm(sk[j] - ref) / np.linalg.norm(ref))
            errs.append(e)
            print(f"prompt {i} response {j} (len {r['length']}): rel err {e:.2e}")
    worst = max(errs)
    print(f"worst rel err {worst:.2e} over {len(errs)} responses")
    if worst > 0.05:
        raise SystemExit("sketch verification FAILED")


if __name__ == "__main__":
    main()

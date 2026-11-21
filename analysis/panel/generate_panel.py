"""Gradient panel: N prompts x S sampled responses with sketched LM-head scores.

[Aniket; implements the measurement design of proposal §2.4.] Runs on CUDA, Apple MPS or CPU.

For each prompt, S responses are sampled with the TRAINING prompt and decoding (P2 prompt from
scripts/train_grpo_full_finetune.py, T=1.0, top-p=0.95, top-k=0). The exact sampled token ids
are kept, so there is no retokenization. For each response the output-projection (LM-head)
component of the score

    s = d/dW log pi(y | x) = sum_t (e_{y_t} - p_t) h_t^T          (V x H, at temperature 1)

is compressed with a Kronecker Gaussian sketch, sketch(s) = R2 s R1^T in R^{d2 x d1}, with
R1 ~ N(0, 1/d1)^{d1 x H} and R2 ~ N(0, 1/d2)^{d2 x V}. This preserves inner products in
expectation and needs only forward passes:

    sketch(s) = sum_t (R2[:, y_t] - R2 p_t) (R1 h_t)^T.

Outputs (resumable; existing prompts are skipped):
    <out>/meta.json                 config, model revision, sketch seed, device
    <out>/responses_<i>.jsonl       one row per response: prompt, lengths, reward, token ids
    <out>/sketch_<i>.npy            [S, d2*d1] float32 (NOT committed: large)

Example (local smoke test):
    .venv/bin/python analysis/panel/generate_panel.py --model Qwen/Qwen2.5-0.5B-Instruct \\
        --prompts 2 --samples 8 --out data/panel/smoke
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

if sys.platform == "darwin":
    # Apple MPS on small-memory Macs: without these, the allocator cache grew past physical
    # memory during long generations (13 GB on an 8 GB M1) and the run thrashed swap. They must
    # be set before torch initialises MPS.
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from train_grpo_full_finetune import make_prompt  # noqa: E402  (Deepanshu's prompt, unchanged)

from grpo_straggler_bias.rewards import correctness_reward  # noqa: E402

REVISIONS = {  # pinned, as in scripts/pilot_generation.py
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--prompts", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--chunk", type=int, default=16, help="sequences generated per call")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="1.0 = TRL GRPOConfig default, i.e. what training samples with. Must be passed\n"
        "explicitly: generate() otherwise takes 1.1 from Qwen's generation_config.json.",
    )
    p.add_argument("--d1", type=int, default=64, help="sketch dim on the hidden side")
    p.add_argument("--d2", type=int, default=128, help="sketch dim on the vocab side")
    p.add_argument("--prompt-seed", type=int, default=2026)
    p.add_argument("--sample-seed", type=int, default=7)
    p.add_argument("--sketch-seed", type=int, default=11)
    p.add_argument("--token-chunk", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--gen-dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    p.add_argument("--score-dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--rescore-nonfinite",
        action="store_true",
        help="re-score prompts whose saved sketch is non-finite (e.g. fp16 overflow on MPS); use\n"
        "with --device cpu --score-dtype fp32. Recorded under meta.json 'rescored'.",
    )
    p.add_argument("--no-generate", action="store_true", help="skip prompts without responses")
    return p.parse_args(argv)


# Panels written before --repetition-penalty existed did not record it; generate() then used
# the model's generation_config.json value (1.1 for Qwen2.5-Instruct; checked with
# transformers 5.22.2, GenerationMixin._prepare_generation_config).
LEGACY_META = {"repetition_penalty": 1.1, "min_p": None}


def sampling_kwargs(args: argparse.Namespace) -> dict:
    """Every sampling parameter TRL 1.17.1 sets for training (grpo_trainer.py:1218-1230).

    All are explicit, so nothing is inherited from the checkpoint's generation_config.json.
    """
    return {
        "do_sample": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": args.repetition_penalty,
    }


MAX_GEN_ATTEMPTS = 10  # per chunk; MPS NaN sampling recurs more often on long prompts


def set_dtype(model, dtype: torch.dtype) -> None:
    """Convert parameters in place, one tensor at a time (no second full copy in memory)."""
    for prm in model.parameters():
        if prm.dtype != dtype:
            prm.data = prm.data.to(dtype)
    # buffers (e.g. RoPE inv_freq, kept in float32 by transformers) are left untouched


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_gsm8k_train():
    local = ROOT / "data" / "gsm8k_main"
    if local.exists():
        from datasets import load_from_disk

        return load_from_disk(str(local))["train"]
    from datasets import load_dataset

    return load_dataset("openai/gsm8k", "main", split="train")


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.inference_mode()
def sketch_scores(
    model, seq: torch.Tensor, prompt_len: int, n_tok: int, R1T, R2T, token_chunk: int
):
    """Sketch of the LM-head score for one sequence; scores the first n_tok completion tokens.

    The model forward and logits run on the model's device; the sketch projections run on
    CPU in float32 (R1T [H, d1], R2T [V, d2] are CPU tensors). Reason: on Apple MPS
    (torch 2.9) the large-K matmul p @ R2T silently returned wrong values depending on memory
    state (transposed operands, > ~2e7-element operands, or simply with the model resident),
    while the model forward and logits matched CPU float32 to fp16 precision.
    """
    out = model.model(input_ids=seq[None, : prompt_len + n_tok])
    h = out.last_hidden_state[0, prompt_len - 1 : prompt_len + n_tok - 1]  # predicts y_t
    if not torch.isfinite(h).all():
        raise FloatingPointError("non-finite hidden states while scoring")
    y = seq[prompt_len : prompt_len + n_tok].cpu()
    acc = torch.zeros(R2T.shape[1], R1T.shape[1], dtype=torch.float32)
    for a in range(0, n_tok, token_chunk):
        hb = h[a : a + token_chunk]
        logits = torch.nn.functional.linear(hb, model.lm_head.weight).float().cpu()
        p = torch.softmax(logits, dim=-1)
        u = R2T[y[a : a + token_chunk]] - p @ R2T  # [t, d2]
        v = hb.float().cpu() @ R1T  # [t, d1]
        acc += u.T @ v
    return acc.reshape(-1)


def main() -> None:
    args = parse_args()
    revision = REVISIONS.get(args.model)
    if revision is None:
        raise SystemExit(f"no pinned revision for {args.model}")
    device = pick_device(args.device)
    # Generation in bf16 (Qwen2.5 overflows in fp16: inf/nan sampling probabilities on MPS).
    # Scoring in fp16 on MPS: bf16 hidden states were 11% off fp32 and the sketch 30-40% off,
    # while fp16 scoring matched CPU fp32 autograd to <1%. The checkpoint is bf16, so the
    # in-place bf16 <-> fp16 round trip is exact. On CUDA, score in fp32 (bf16 scoring precision
    # was only measured on MPS, and fp32 fits easily on an L40S); on CPU everything is fp32.
    # On CUDA, bf16 generation only where it is native (compute capability >= 8, e.g. A100);
    # older GPUs (V100, RTX 6000) generate in fp32 rather than risk fp16 overflow.
    if args.gen_dtype != "auto":
        gen_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
            args.gen_dtype
        ]
    elif device.type == "cpu":
        gen_dtype = torch.float32
    elif device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        gen_dtype = torch.float32
    else:
        gen_dtype = torch.bfloat16
    score_dtype = {
        "auto": {"mps": torch.float16, "cuda": torch.float32}.get(device.type, gen_dtype),
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.score_dtype]
    dtype = gen_dtype
    args.out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=dtype)
    model.to(device).eval()
    H, V = model.lm_head.weight.shape[1], model.lm_head.weight.shape[0]
    gen_sk = torch.Generator().manual_seed(args.sketch_seed)
    R1 = torch.randn(args.d1, H, generator=gen_sk) / args.d1**0.5
    R2 = torch.randn(args.d2, V, generator=gen_sk) / args.d2**0.5
    R1T = R1.T.contiguous()  # CPU float32 (see sketch_scores)
    R2T = R2.T.contiguous()
    eos_ids = set(
        model.generation_config.eos_token_id
        if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id]
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    ds = load_gsm8k_train()
    order = np.random.default_rng(args.prompt_seed).permutation(len(ds))[: args.prompts]

    meta_path = args.out / "meta.json"
    meta = {
        "model": args.model,
        "revision": revision,
        "device": str(device),
        "prompts": args.prompts,
        "samples": args.samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": args.repetition_penalty,
        "max_new_tokens": args.max_new_tokens,
        "d1": args.d1,
        "d2": args.d2,
        "hidden": H,
        "vocab": V,
        "prompt_seed": args.prompt_seed,
        "sample_seed": args.sample_seed,
        "sketch_seed": args.sketch_seed,
        "prompt": "make_prompt from scripts/train_grpo_full_finetune.py (P2, one worked example)",
        "score": "LM-head (output projection) component of grad log pi at temperature 1, summed "
        "over completion tokens incl. EOS if generated; Kronecker Gaussian sketch",
        "git_commit": git_sha(),
        "platform": platform.platform(),
        "dataset_indices": order.tolist(),
        "sketch_projection_device": "cpu float32",
        "generation_dtype": str(gen_dtype),
        "score_dtype": str(score_dtype),
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        keys = (
            "model",
            "revision",
            "samples",
            "temperature",
            "top_p",
            "repetition_penalty",
            "min_p",
            "max_new_tokens",
            "d1",
            "d2",
            "prompt_seed",
            "sample_seed",
            "sketch_seed",
        )
        if any(old.get(k, LEGACY_META.get(k)) != meta[k] for k in keys):
            raise SystemExit("existing panel has a different configuration; use a new --out")
    else:
        meta_path.write_text(json.dumps(meta, indent=1))

    t_start = time.perf_counter()
    for pi_, ds_idx in enumerate(order):
        sk_path = args.out / f"sketch_{pi_}.npy"
        rescoring = False
        if sk_path.exists():
            if not (args.rescore_nonfinite and not np.isfinite(np.load(sk_path)).all()):
                continue
            rescoring = True
        if args.no_generate and not (args.out / f"responses_{pi_}.jsonl").exists():
            continue
        ex = ds[int(ds_idx)]
        enc = tok.apply_chat_template(
            make_prompt(ex["question"]),
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = (enc if isinstance(enc, torch.Tensor) else enc["input_ids"]).to(device)
        P = ids.shape[1]
        rp = args.out / f"responses_{pi_}.jsonl"
        t0 = time.perf_counter()
        if rp.exists():  # generated earlier; only (re)score
            rows = [json.loads(x) for x in rp.read_text().splitlines()]
        else:
            set_dtype(model, gen_dtype)
            torch.manual_seed(args.sample_seed * 100_003 + pi_)
            rows = []
            for c0 in range(0, args.samples, args.chunk):
                n = min(args.chunk, args.samples - c0)
                for attempt in range(MAX_GEN_ATTEMPTS):
                    try:
                        with torch.inference_mode():
                            seqs = model.generate(
                                ids,
                                **sampling_kwargs(args),
                                num_return_sequences=n,
                                max_new_tokens=args.max_new_tokens,
                                pad_token_id=pad_id,
                            )
                        break
                    except RuntimeError as err:  # MPS: sporadic inf/nan sampling probabilities
                        if "probability tensor" not in str(err) or attempt == MAX_GEN_ATTEMPTS - 1:
                            raise
                        print(f"resampling chunk {c0} of prompt {pi_} ({err})", flush=True)
                        torch.manual_seed(args.sample_seed * 100_003 + pi_ + 7919 * (attempt + 1))
                        if device.type == "mps":
                            torch.mps.empty_cache()
                seqs = seqs.cpu()
                if device.type == "mps":
                    torch.mps.empty_cache()  # 8 GB machines: keep the allocator cache small
                for j, seq in enumerate(seqs):
                    gen = seq[P:].tolist()
                    end = next((k for k, t in enumerate(gen) if t in eos_ids), None)
                    content = gen if end is None else gen[:end]
                    text = tok.decode(content, skip_special_tokens=True)
                    rows.append(
                        {
                            "prompt_idx": pi_,
                            "dataset_idx": int(ds_idx),
                            "completion_idx": c0 + j,
                            "generation_attempt": attempt,
                            "length": len(content),
                            "finished_eos": end is not None,
                            "eos_id": None if end is None else gen[end],
                            "reward": float(correctness_reward(text, ex["answer"])),
                            "completion_ids": content,
                        }
                    )
            rp.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in rows))
            rp.with_suffix(".tmp").rename(rp)
        set_dtype(model, score_dtype)
        sketches = []
        for r in rows:  # score the exact sampled ids (+ EOS if generated, as in TRL)
            comp = r["completion_ids"] + ([r["eos_id"]] if r["finished_eos"] else [])
            seq = torch.cat([ids[0], torch.tensor(comp, device=device, dtype=ids.dtype)])
            try:
                sk = sketch_scores(model, seq, P, len(comp), R1T, R2T, args.token_chunk)
                sketches.append(sk.cpu().numpy())
            except FloatingPointError:  # recorded as NaN; analyze_panel drops such prompts
                print(f"non-finite score: prompt {pi_} response {r['completion_idx']}", flush=True)
                sketches.append(np.full(args.d1 * args.d2, np.nan, dtype=np.float32))
        if device.type == "mps":
            torch.mps.empty_cache()
        tmp = args.out / f"sketch_{pi_}.tmp.npy"
        np.save(tmp, np.stack(sketches).astype(np.float32))
        tmp.rename(sk_path)
        if rescoring:
            m = json.loads(meta_path.read_text())
            m.setdefault("rescored", {})[str(pi_)] = {
                "device": str(device),
                "score_dtype": str(score_dtype),
                "finite": bool(np.isfinite(np.stack(sketches)).all()),
                "git_commit": git_sha(),
            }
            meta_path.write_text(json.dumps(m, indent=1))
        dt = time.perf_counter() - t0
        toks = sum(r["length"] for r in rows)
        done = sum(1 for _ in args.out.glob("sketch_*.npy"))
        print(
            f"prompt {pi_ + 1}/{args.prompts}: {dt:.1f}s, {toks / dt:.0f} tok/s, "
            f"mean len {toks / len(rows):.0f}, reward {np.mean([r['reward'] for r in rows]):.2f}"
            f" | done {done}, elapsed {(time.perf_counter() - t_start) / 60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()

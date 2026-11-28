"""ARC-Challenge gradient panel using the GSM8K scoring implementation."""

import hashlib
import json
import time

import numpy as np
import torch
from datasets import load_from_disk
from generate_panel import (
    REVISIONS,
    ROOT,
    git_sha,
    parse_args,
    sampling_kwargs,
    set_dtype,
    sketch_scores,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_straggler_bias.arc import (
    extract_arc_answer,
    prepare_arc_example,
)


def main():
    args = parse_args()

    if args.rescore_nonfinite or args.no_generate:
        raise ValueError("These modes are not supported by the ARC panel")

    device = torch.device(args.device or "cuda")

    revision = REVISIONS[args.model]

    dataset_path = ROOT / "data" / "arc_challenge"
    ds = load_from_disk(str(dataset_path))["train"]
    dataset_revision = (dataset_path / "revision.txt").read_text().strip()

    assert 0 < args.prompts <= len(ds)
    assert args.samples > 0 and args.chunk > 0

    order = np.random.default_rng(args.prompt_seed).permutation(len(ds))[: args.prompts]

    args.out.mkdir(parents=True, exist_ok=True)

    parser_path = ROOT / "src" / "grpo_straggler_bias" / "arc.py"

    meta = {
        "dataset": "ARC-Challenge",
        "dataset_revision": dataset_revision,
        "split": "train",
        "model": args.model,
        "revision": revision,
        "prompts": args.prompts,
        "samples": args.samples,
        "chunk": args.chunk,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": args.repetition_penalty,
        "max_new_tokens": args.max_new_tokens,
        "d1": args.d1,
        "d2": args.d2,
        "prompt_seed": args.prompt_seed,
        "sample_seed": args.sample_seed,
        "sketch_seed": args.sketch_seed,
        "token_chunk": args.token_chunk,
        "dataset_indices": order.tolist(),
        "prompt": "ARC one-shot, frozen revised parser",
        "arc_interface_sha256": hashlib.sha256(parser_path.read_bytes()).hexdigest(),
        "generation_dtype": "torch.bfloat16",
        "score_dtype": "torch.float32",
        "sketch_projection_device": "cpu float32",
        "score": "LM-head score including generated EOS",
    }

    meta_path = args.out / "meta.json"

    if meta_path.exists():
        old = json.loads(meta_path.read_text())

        if any(old.get(k) != v for k, v in meta.items()):
            raise RuntimeError("Panel configuration mismatch; use a new output directory")

    tok = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        local_files_only=True,
    )

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=revision,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )

    V, H = model.lm_head.weight.shape

    generator = torch.Generator().manual_seed(args.sketch_seed)

    R1T = (torch.randn(args.d1, H, generator=generator) / args.d1**0.5).T.contiguous()

    R2T = (torch.randn(args.d2, V, generator=generator) / args.d2**0.5).T.contiguous()

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    if not meta_path.exists():
        meta_path.write_text(
            json.dumps(
                {
                    **meta,
                    "device": str(device),
                    "hidden": H,
                    "vocab": V,
                    "git_commit": git_sha(),
                },
                indent=2,
            )
            + "\n"
        )

    start = time.perf_counter()

    for pi, ds_idx in enumerate(order):
        rp = args.out / f"responses_{pi}.jsonl"
        sp = args.out / f"sketch_{pi}.npy"

        if sp.exists():
            continue

        t0 = time.perf_counter()

        ex = prepare_arc_example(ds[int(ds_idx)])

        enc = tok.apply_chat_template(
            ex["prompt"],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        ids = (enc if isinstance(enc, torch.Tensor) else enc["input_ids"]).to(device)

        P = ids.shape[1]

        if rp.exists():
            rows = [json.loads(line) for line in rp.read_text().splitlines()]
        else:
            set_dtype(model, torch.bfloat16)

            torch.manual_seed(args.sample_seed * 100_003 + pi)

            rows = []

            for c0 in range(0, args.samples, args.chunk):
                n = min(args.chunk, args.samples - c0)

                with torch.inference_mode():
                    seqs = model.generate(
                        ids,
                        **sampling_kwargs(args),
                        num_return_sequences=n,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=pad_id,
                    ).cpu()

                for j, seq in enumerate(seqs):
                    gen = seq[P:].tolist()

                    end = next(
                        (k for k, t in enumerate(gen) if t in eos_ids),
                        None,
                    )

                    content = gen if end is None else gen[:end]

                    completion = tok.decode(
                        content,
                        skip_special_tokens=True,
                    )

                    predicted = extract_arc_answer(completion, ex["options"])

                    rows.append(
                        {
                            "prompt_idx": pi,
                            "dataset_idx": int(ds_idx),
                            "completion_idx": c0 + j,
                            "generation_attempt": 0,
                            "length": len(content),
                            "finished_eos": end is not None,
                            "eos_id": None if end is None else gen[end],
                            "answer": ex["answer"],
                            "predicted_answer": predicted,
                            "has_answer": predicted is not None,
                            "reward": float(predicted == ex["answer"]),
                            "completion_ids": content,
                        }
                    )

            tmp = rp.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            tmp.rename(rp)

        assert len(rows) == args.samples

        set_dtype(model, torch.float32)

        sketches = []

        for row in rows:
            comp = row["completion_ids"] + ([row["eos_id"]] if row["finished_eos"] else [])

            seq = torch.cat(
                [
                    ids[0],
                    torch.tensor(
                        comp,
                        device=device,
                        dtype=ids.dtype,
                    ),
                ]
            )

            try:
                sk = sketch_scores(
                    model,
                    seq,
                    P,
                    len(comp),
                    R1T,
                    R2T,
                    args.token_chunk,
                )

                sketches.append(sk.cpu().numpy())

            except FloatingPointError:
                sketches.append(
                    np.full(
                        args.d1 * args.d2,
                        np.nan,
                        dtype=np.float32,
                    )
                )

        tmp = args.out / f"sketch_{pi}.tmp.npy"
        np.save(tmp, np.stack(sketches).astype(np.float32))
        tmp.rename(sp)

        print(
            f"[{pi + 1}/{args.prompts}] "
            f"mean_len={np.mean([r['length'] for r in rows]):.1f} "
            f"reward={np.mean([r['reward'] for r in rows]):.3f} "
            f"parsed={np.mean([r['has_answer'] for r in rows]):.3f} "
            f"time={time.perf_counter() - t0:.1f}s "
            f"elapsed={(time.perf_counter() - start) / 60:.1f}min",
            flush=True,
        )


if __name__ == "__main__":
    main()

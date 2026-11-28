"""CPU check of scripts/train_grpo_online_correction.py's C4 dispatch through the unchanged
FixedBaselineRecorder (no model, no GPU)."""

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("trl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_grpo_fixed_baseline as fb  # noqa: E402
import train_grpo_online_correction as toc  # noqa: E402

from grpo_straggler_bias.online_correction import C4OnlineCorrection  # noqa: E402


class _Tok:
    eos_token_id = 99


def _batch(rng, n_steps):
    for _ in range(n_steps):
        lens = rng.integers(5, 60, size=8)
        rewards = rng.random(8) < 0.6
        texts = [("#### 7" if r else "#### 3") for r in rewards]
        ids = [list(range(1, int(n) + 1)) + [99] for n in lens]
        yield texts, ids


def test_c4_dispatch_logs_and_matches_library(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(fb, "fixed_baseline_advantages", fb.fixed_baseline_advantages)
    c4 = C4OnlineCorrection(8, 6, baseline=0.5)
    toc.install_c4(c4, tmp_path / "c4_raw_q.jsonl")
    rec = fb.FixedBaselineRecorder(tmp_path / "r.jsonl", _Tok(), "c4", 6, 0.5, 0.5, 43)
    ref = C4OnlineCorrection(8, 6, baseline=0.5)
    rng = np.random.default_rng(0)
    for texts, ids in _batch(rng, 12):
        rewards = rec.record(texts, ["#### 7"] * 8, [5] * 8, ids, None)
        lengths = torch.tensor([[len(x) - 1 for x in ids]])
        _, adv_ref, _, _, _ = ref(torch.tensor([rewards], dtype=torch.float64), lengths)
        assert torch.allclose(rec.last_applied_advantages.double(), adv_ref.flatten())
    rows = [json.loads(x) for x in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert len(rows) == 96 and {r["selection_policy"] for r in rows} == {"c4"}
    assert sum(r["kept"] for r in rows) == 72
    assert all(r["applied_advantage"] == 0 for r in rows if not r["kept"])
    qlog = [json.loads(x) for x in (tmp_path / "c4_raw_q.jsonl").read_text().splitlines()]
    assert len(qlog) == 12 and qlog[-1]["buffer_steps"] == 12


def test_other_methods_pass_through(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "fixed_baseline_advantages", fb.fixed_baseline_advantages)
    original = fb.fixed_baseline_advantages
    toc.install_c4(C4OnlineCorrection(8, 6, baseline=0.5), tmp_path / "q.jsonl")
    r = torch.tensor([[1.0, 0, 1, 0, 1, 0, 1, 0]], dtype=torch.float64)
    L = torch.arange(8).view(1, 8)
    a = fb.fixed_baseline_advantages(r, L, "shortest", k=6, baseline=0.5)
    b = original(r, L, "shortest", k=6, baseline=0.5)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    assert not (tmp_path / "q.jsonl").exists()


def test_run_names():
    assert (
        toc.run_name("c4", 43, 0.5) == "c4_km_cap10_constant_baseline_qwen2.5-1.5b_t1.0_seed43_rcc"
    )
    assert toc.run_name("occasional-full", 44, 0.5).startswith("occasional_full_group_eps0.5_")

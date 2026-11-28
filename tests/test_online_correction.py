import json
from pathlib import Path

import pytest
import torch

from grpo_straggler_bias.censored import PooledLengthEstimator
from grpo_straggler_bias.online_correction import C4OnlineCorrection
from grpo_straggler_bias.online_wait import fixed_baseline_advantages
from grpo_straggler_bias.weights import weighted_advantages

ROOT = Path(__file__).resolve().parents[1]


def _steps(n, B=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        L = torch.randint(20, 400, (B, 8), generator=g)
        r = (torch.rand(B, 8, generator=g) < 0.6).double()
        yield r, L


def test_contract_matches_fixed_baseline_shortest():
    c4 = C4OnlineCorrection(baseline=0.5)
    for r, L in _steps(30, B=3):
        mask, adv, pi, w, waits = c4(r, L)
        ref_mask = fixed_baseline_advantages(r, L, "shortest", k=6, baseline=0.5)[0]
        assert torch.equal(mask, ref_mask)  # C1 and C4 drop the same responses
        assert mask.sum(1).eq(6).all() and not waits.any()
        assert adv.shape == pi.shape == w.shape == (3, 8)
        assert torch.all(adv[~mask] == 0) and torch.all(w[~mask] == 0)
        assert torch.all(w[mask] >= 1) and torch.all(w[mask] <= 10 + 1e-12)
        assert torch.allclose(adv, w * (r - 0.5) * mask)


def test_same_as_library_pipeline():
    c4 = C4OnlineCorrection(baseline=0.5, cap=10.0)
    est = PooledLengthEstimator(8, 6, censored=True, window=20)
    for r, L in _steps(40, B=2, seed=1):
        mask, adv, _, w, _ = c4(r, L)
        q = est.step(L.double(), mask)
        ref = weighted_advantages(
            r,
            mask,
            torch.where(mask, q.clamp(min=0.1), torch.ones_like(q)),
            baseline="constant",
            constant=0.5,
            cap=10.0,
        )
        assert torch.allclose(adv, ref.weighted_advantage)
        assert torch.allclose(w, ref.weight)


def test_dropped_lengths_never_read():
    a, b = C4OnlineCorrection(baseline=0.5), C4OnlineCorrection(baseline=0.5)
    for r, L in _steps(25, B=2, seed=2):
        out_a = a(r, L)
        L2 = L.clone()
        L2[~out_a[0]] += 10_000  # dropped responses: only "longer than the 6th" is known
        out_b = b(r, L2)
        for x, y in zip(out_a, out_b, strict=True):
            assert torch.equal(x, y)


def test_zero_q_is_capped_not_an_error():
    c4 = C4OnlineCorrection(baseline=0.0, cap=10.0, window=1, include_current=True)
    L = torch.tensor([[1, 2, 3, 4, 5, 6, 100, 100]])
    r = torch.ones(1, 8, dtype=torch.float64)
    _, adv, _, w, _ = c4(r, L)
    assert torch.isfinite(adv).all() and w.max() <= 10.0


def test_baseline_is_required():
    with pytest.raises(TypeError):
        C4OnlineCorrection()  # type: ignore[call-arg]


def test_replay_on_real_shortest6_rollouts():
    """Replays C4 on the logged shortest-6 training run (same masks; weights are finite)."""
    d = ROOT / "results/metrics/shortest6_constant_baseline_qwen2.5-1.5b_t1.0_seed42"
    if not (d / "rollouts.jsonl").exists():
        pytest.skip("training logs not present")
    groups = {}
    for line in (d / "rollouts.jsonl").read_text().splitlines():
        x = json.loads(line)
        groups.setdefault(x["reward_batch_index"], []).append(x)
    c4 = C4OnlineCorrection(baseline=0.5)
    for i in sorted(groups):
        rows = sorted(groups[i], key=lambda x: x["completion_idx"])
        L = torch.tensor([[x["length"] for x in rows]])
        r = torch.tensor([[x["reward"] for x in rows]], dtype=torch.float64)
        mask, adv, _, w, _ = c4(r, L)
        assert mask[0].tolist() == [x["kept"] for x in rows]
        assert torch.isfinite(adv).all() and w.max() <= 10.0

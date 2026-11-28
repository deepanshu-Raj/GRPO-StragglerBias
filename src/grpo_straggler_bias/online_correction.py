"""Online C4 (estimated, capped weighting) as a drop-in for the fixed-baseline training script.

[Aniket's workstream] ``scripts/train_grpo_fixed_baseline.py`` (Deepanshu) computes applied
advantages with ``online_wait.fixed_baseline_advantages``, which returns
``(mask, advantages, pi, weights, waits)``. C4 needs state across steps (the pooled
Kaplan-Meier buffer), so it is a small class with the same return contract:

    c4 = C4OnlineCorrection(G=8, K=6, baseline=0.5)          # one object per run
    mask, adv, pi, weights, waits = c4(rewards, lengths)      # [B, G] each; waits [B]

Definition (proposal C4, unchanged; see censored.py):
  * mask: the K shortest, ties broken by completion index (stable sort), i.e. exactly the
    responses ``fixed_baseline_advantages(..., "shortest")`` keeps, so C1 and C4 drop the
    same responses on the same rollouts;
  * q_hat: tie-aware keep probability from a Kaplan-Meier estimate of group-normalised
    lengths, pooled over the previous ``window`` steps; dropped responses are censored at the
    longest kept length and their lengths are never read;
  * weights: min(1 / q_hat, cap) at kept positions, 0 at dropped ones;
  * advantages: weights * (r - baseline) with a CONSTANT baseline (required argument; the
    baseline for C3-C5 is an open team decision, the confirmatory runs all use 0.5).

``pi`` is q_hat at kept positions and 1 at dropped ones (the fixed-baseline recorder logs it
per response; dropped rows carry weight 0 either way). The estimator state lives in the object
and is not saved in TRL checkpoints: a resumed run restarts with an empty buffer.

Training note (analysis/real/UPDATE_NORMS.md): with TRL's default max_grad_norm = 1.0, C4 is
predicted to be clipped on ~0.6% of steps, exactly those with large weights, which shrinks
them and biases the correction. Run C4 with clipping effectively off: max_grad_norm=1e9 in
GRPOConfig. (transformers 5.22.2 trainer.py:1910 tests ``max_grad_norm > 0``, so None raises;
a large value still logs the pre-clip grad_norm.) Clipping never fired in the four existing
runs, so they are unaffected by that setting and stay comparable.
"""

from __future__ import annotations

import torch

from .censored import PooledLengthEstimator
from .keep_prob import DTYPE
from .weights import weighted_advantages

Tensor = torch.Tensor


def shortest_k_index_mask(lengths: Tensor, K: int) -> Tensor:
    """K shortest per row, ties by index (same rule as online_wait / estimators)."""
    L = torch.as_tensor(lengths)
    order = torch.argsort(L, dim=1, stable=True)
    mask = torch.zeros(L.shape, dtype=torch.bool)
    mask.scatter_(1, order[:, :K].cpu(), True)
    return mask


class C4OnlineCorrection:
    """Stateful C4 advantages; one call per training step (all groups of the step at once)."""

    def __init__(
        self,
        G: int = 8,
        K: int = 6,
        *,
        baseline: float,
        cap: float = 10.0,
        window: int = 20,
        include_current: bool = False,
    ) -> None:
        if not 1 <= K < G:
            raise ValueError("C4 needs 1 <= K < G")
        if cap < 1:
            raise ValueError("cap must be >= 1")
        self.G, self.K, self.baseline, self.cap = G, K, float(baseline), float(cap)
        self.estimator = PooledLengthEstimator(
            G, K, censored=True, window=window, include_current=include_current
        )
        self.last_raw_q: Tensor | None = None  # q_hat before capping, NaN at dropped

    def __call__(
        self, rewards: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r = torch.as_tensor(rewards, dtype=DTYPE)
        L = torch.as_tensor(lengths)
        if r.ndim != 2 or L.shape != r.shape or r.shape[1] != self.G:
            raise ValueError(f"rewards and lengths must be [B, {self.G}]")
        if not torch.all(torch.isfinite(r)):
            raise ValueError("nonfinite rewards")
        mask = shortest_k_index_mask(L, self.K)
        q = self.estimator.step(L.to(DTYPE), mask)  # NaN at dropped positions
        self.last_raw_q = q
        # min(1/q, cap) == 1/max(q, 1/cap); also covers q_hat = 0 (F_hat = 1 at a kept length)
        pi = torch.where(mask, q.clamp(min=1.0 / self.cap), torch.ones_like(r))
        wa = weighted_advantages(
            r, mask, pi, baseline="constant", constant=self.baseline, cap=self.cap
        )
        waits = torch.zeros(r.shape[0], dtype=torch.bool)
        return mask, wa.weighted_advantage, pi, wa.weight, waits

"""Fixed-baseline selection and occasional full-group correction.

All G responses are generated. Dropped rows retain zero advantage,
preserving the constant-G Dr. GRPO denominator.
"""

from __future__ import annotations

import torch


def fixed_baseline_advantages(
    rewards: torch.Tensor,
    lengths: torch.Tensor,
    method: str,
    *,
    k: int = 6,
    baseline: float = 0.5,
    wait_probability: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return mask, weighted advantages, inclusion probabilities,
    weights, and per-group wait decisions. Shapes: [B,G], except
    wait decisions [B].
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float64)
    lengths = torch.as_tensor(lengths)

    if rewards.ndim != 2 or lengths.shape != rewards.shape:
        raise ValueError("rewards and lengths must have matching [B,G] shapes")

    B, G = rewards.shape

    if not 1 <= k <= G:
        raise ValueError("require 1 <= k <= G")
    if method not in ("full", "shortest", "random", "occasional-full"):
        raise ValueError(f"unknown method: {method}")
    if not 0 < wait_probability <= 1:
        raise ValueError("wait_probability must be in (0,1]")
    if not torch.all(torch.isfinite(rewards)):
        raise ValueError("nonfinite rewards")
    if not torch.all(torch.isfinite(lengths)):
        raise ValueError("nonfinite lengths")

    order = torch.argsort(lengths, dim=1, stable=True)
    shortest = torch.zeros((B, G), dtype=torch.bool)
    shortest.scatter_(1, order[:, :k], True)

    if method == "full":
        mask = torch.ones_like(shortest)
        waited = torch.ones(B, dtype=torch.bool)
        pi = torch.ones_like(rewards)

    elif method == "shortest":
        mask = shortest
        waited = torch.zeros(B, dtype=torch.bool)
        pi = mask.to(torch.float64)

    elif method == "random":
        u = torch.rand(
            B, G, generator=generator, dtype=torch.float64
        )
        indices = torch.argsort(u, dim=1)[:, :k]
        mask = torch.zeros_like(shortest)
        mask.scatter_(1, indices, True)
        waited = torch.zeros(B, dtype=torch.bool)
        pi = mask.to(torch.float64)

    else:
        coins = torch.rand(
            B, generator=generator, dtype=torch.float64
        )
        waited = coins < wait_probability
        mask = shortest | waited[:, None]
        pi = torch.where(
            shortest,
            torch.ones_like(rewards),
            wait_probability,
        )

    safe_pi = torch.where(mask, pi, torch.ones_like(pi))
    weights = torch.where(
        mask,
        1.0 / safe_pi,
        torch.zeros_like(rewards),
    )
    advantages = weights * (rewards - baseline)

    return mask, advantages, pi, weights, waited

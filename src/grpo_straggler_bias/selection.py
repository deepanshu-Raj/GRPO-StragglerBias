"""Training-time masking for full / shortest-K / random-K GRPO rollouts.

All G samples remain present; dropped samples have zero advantage so the
Dr. GRPO denominator is identical across conditions.
"""

import torch

from grpo_straggler_bias.estimators import select_completions


def selection_advantages(
    rewards: torch.Tensor,
    lengths: torch.Tensor,
    policy: str,
    keep: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (keep_mask[B,G], applied_advantages[B,G], retained_mean[B,1]).

    The baseline uses the mean of retained rewards, without std scaling.
    Dropped responses have EXACTLY zero applied advantage.
    """
    if rewards.ndim != 2 or rewards.shape != lengths.shape:
        raise ValueError("rewards and lengths must have matching [B,G] shapes")
    if not 1 <= keep <= rewards.shape[1]:
        raise ValueError("keep must satisfy 1 <= keep <= G")
    if policy == "full" and keep != rewards.shape[1]:
        raise ValueError("full requires keep=G")
    if policy not in ("full", "shortest", "random"):
        raise ValueError(f"unknown selection policy: {policy}")

    indices = select_completions(lengths, keep, policy, generator=generator)
    mask = torch.zeros_like(rewards, dtype=torch.bool).scatter_(1, indices, True)
    retained_mean = rewards.gather(1, indices).mean(dim=1, keepdim=True)
    advantages = torch.where(mask, rewards - retained_mean, torch.zeros_like(rewards))
    return mask, advantages, retained_mean

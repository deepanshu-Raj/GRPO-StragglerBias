import torch


def select_completions(
    lengths: torch.Tensor,
    k: int,
    policy: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Args:
        lengths: [B, G] completion lengths.
        k: Number of retained completions per group.
        policy: "full", "shortest", or "random".

    Returns:
        indices: [B, K] selected completion indices.
    """
    if lengths.ndim != 2:
        raise ValueError("lengths must have shape [B, G]")

    B, G = lengths.shape

    if not 1 <= k <= G:
        raise ValueError("k must satisfy 1 <= k <= G")

    if policy == "full":
        if k != G:
            raise ValueError("full selection requires k == G")
        return torch.arange(G, device=lengths.device).expand(B, G)

    if policy == "shortest":
        # Stable sorting resolves length ties by original index.
        return torch.argsort(lengths, dim=1, stable=True)[:, :k]

    if policy == "random":
        # CPU sampling supports a reproducible CPU generator.
        scores = torch.rand(B, G, generator=generator)
        return torch.argsort(scores, dim=1)[:, :k].to(lengths.device)

    raise ValueError(f"Unknown selection policy: {policy}")


def compute_advantages(
    rewards: torch.Tensor,
    indices: torch.Tensor,
    baseline: str = "retained",
) -> torch.Tensor:
    """
    Args:
        rewards: [B, G] rewards.
        indices: [B, K] retained indices.
        baseline: "retained" or "full".

    Returns:
        advantages: [B, K].
    """
    if rewards.ndim != 2 or indices.ndim != 2:
        raise ValueError("Expected rewards [B, G] and indices [B, K]")

    selected = rewards.gather(dim=1, index=indices)

    if baseline == "retained":
        mean = selected.mean(dim=1, keepdim=True)
    elif baseline == "full":
        mean = rewards.mean(dim=1, keepdim=True)
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    return selected - mean

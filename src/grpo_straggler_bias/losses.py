import torch


def dr_grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    max_completion_length: int,
    normalization_rows: int | None = None,
    epsilon: float = 0.2,
) -> torch.Tensor:
    """Single-step Dr. GRPO surrogate, without KL or accumulation.

    logps, old_logps, token_mask: [N, T]
    advantages: [N]
    normalization_rows: explicit denominator row count.
    """
    if logps.ndim != 2:
        raise ValueError("logps must have shape [N, T]")
    if old_logps.shape != logps.shape or token_mask.shape != logps.shape:
        raise ValueError("Token tensor shapes must match")
    if advantages.shape != (logps.shape[0],):
        raise ValueError("advantages must have shape [N]")

    N = logps.shape[0]
    rows = N if normalization_rows is None else normalization_rows

    if rows <= 0 or max_completion_length <= 0:
        raise ValueError("Normalization factors must be positive")

    ratio = torch.exp(logps - old_logps)
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)

    a = advantages.unsqueeze(-1)
    per_token_loss = -torch.minimum(ratio * a, clipped * a)

    return (per_token_loss * token_mask).sum() / (rows * max_completion_length)

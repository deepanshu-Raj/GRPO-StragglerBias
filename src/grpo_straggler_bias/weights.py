"""Horvitz-Thompson weights, baselines and weighted advantages.  [Aniket's workstream]

Spec
----
Inputs (one training step, B prompts, group size G):
    rewards    [B, G] float  (values at dropped positions are ignored, may be NaN)
    mask       [B, G] bool   (True = kept; produced by the selection rule)
    incl_prob  [B, G] float  marginal inclusion probability pi_i (q for shortest-K, K/G for
                             random-K, eps+(1-eps)q for C5, 1 for C0); ``None`` = unit weights.
                             Only values at kept positions are used; they must be > 0.

Output ``WeightedAdvantages`` (all [B, G], dropped positions = 0):
    mask, incl_prob, weight w_i = 1/pi_i (optionally min(w_i, cap)), baseline b_i,
    advantage r_i - b_i, weighted_advantage = mask * w_i * (r_i - b_i); plus baseline_kind, G.

The policy-gradient estimate this defines is (1/G) sum_i weighted_advantage_i * s_i, i.e. the
loss must be normalised by the CONSTANT G per prompt (B*G rows), not K or sum(w). With TRL
``loss_type="dr_grpo"`` that is automatic if dropped rows stay in the batch with zero
weighted advantage (see docs/interface_weights.md).

Baselines (``baseline=`` is REQUIRED; choice for C3-C5 is an open team decision):
    "constant"     b = ``constant`` (0 => no baseline).           Unbiased with exact pi.
    "kept_mean"    b = mean of kept rewards (standard GRPO on the kept set).
    "weighted_loo" b_{-i} = sum_{j in S\\i} w_j r_j / sum_{j in S\\i} w_j  (proposal).
                   With w = 1 and all kept this is RLOO. NOT unbiased under shortest-K.
    "ht_loo"       b_{-i} = sum_{j in S\\i} w_j r_j / (G - 1)  (non-normalised HT LOO).
    "external"     b = ``external`` ([B, G] or [B, 1]); caller guarantees it uses no dropped
                   responses.
If S\\i is empty (only one kept), the LOO baselines fall back to 0 for that response.

Invariants (tests/test_weights.py)
----------------------------------
* Dropped responses never enter any baseline: changing their rewards (even to NaN/inf) leaves
  every output at kept positions unchanged; all outputs are 0 at dropped positions.
* Everything is computed from rewards, mask and pi only, i.e. before/instead of TRL's
  advantage computation.
* With exact pi and a constant baseline, E[(1/G) sum weighted_advantage * s] = grad J.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .keep_prob import DTYPE

Tensor = torch.Tensor
BaselineKind = Literal["constant", "kept_mean", "weighted_loo", "ht_loo", "external"]
BASELINE_KINDS: tuple[str, ...] = ("constant", "kept_mean", "weighted_loo", "ht_loo", "external")


@dataclass(frozen=True)
class WeightedAdvantages:
    mask: Tensor
    incl_prob: Tensor
    weight: Tensor
    baseline: Tensor
    advantage: Tensor
    weighted_advantage: Tensor
    baseline_kind: str
    group_size: int


def _check_2d(name: str, x: Tensor, shape: torch.Size | None = None) -> None:
    if x.ndim != 2:
        raise ValueError(f"{name} must have shape [B, G], got {tuple(x.shape)}")
    if shape is not None and x.shape != shape:
        raise ValueError(f"{name} shape {tuple(x.shape)} != {tuple(shape)}")


def ht_weights(incl_prob: Tensor | None, mask: Tensor, cap: float | None = None) -> Tensor:
    """w_i = 1/pi_i at kept positions (0 elsewhere), optionally truncated at ``cap`` (C4: 10).

    Raises if any kept response has pi <= 0 (positivity violation: HT cannot recover it).
    """
    mask = torch.as_tensor(mask, dtype=torch.bool)
    _check_2d("mask", mask)
    if incl_prob is None:
        w = mask.to(DTYPE)
    else:
        pi = torch.as_tensor(incl_prob, dtype=DTYPE)
        _check_2d("incl_prob", pi, mask.shape)
        pi_kept = torch.where(mask, pi, torch.ones_like(pi))
        if torch.any(~(pi_kept > 0)) or torch.any(pi_kept > 1 + 1e-9):
            raise ValueError("kept responses need inclusion probability in (0, 1]")
        w = torch.where(mask, 1.0 / pi_kept, torch.zeros_like(pi))
    if cap is not None:
        if cap < 1:
            raise ValueError("cap must be >= 1")
        w = w.clamp(max=cap)
    return w


def compute_baseline(
    rewards: Tensor,
    mask: Tensor,
    weights: Tensor,
    kind: BaselineKind,
    *,
    constant: float = 0.0,
    external: Tensor | None = None,
) -> Tensor:
    """Per-response baseline [B, G] from kept responses only (0 at dropped positions)."""
    mask = torch.as_tensor(mask, dtype=torch.bool)
    r = torch.as_tensor(rewards, dtype=DTYPE)
    w = torch.as_tensor(weights, dtype=DTYPE)
    _check_2d("rewards", r, mask.shape)
    _check_2d("weights", w, mask.shape)
    B, G = mask.shape
    zero = torch.zeros_like(r)
    r = torch.where(mask, r, zero)  # dropped rewards never used (NaN-safe)
    w = torch.where(mask, w, zero)

    if kind == "constant":
        b = torch.full_like(r, float(constant))
    elif kind == "kept_mean":
        n = mask.sum(1, keepdim=True).to(DTYPE)
        b = (r.sum(1, keepdim=True) / n.clamp(min=1.0)).expand(B, G)
    elif kind == "weighted_loo":
        num = (w * r).sum(1, keepdim=True) - w * r
        den = w.sum(1, keepdim=True) - w
        # den is 0 when i is the only kept response; den can also be ~0 by cancellation
        ok = den > 1e-12 * w.sum(1, keepdim=True).clamp(min=1.0)
        b = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), zero)
    elif kind == "ht_loo":
        if G < 2:
            raise ValueError("ht_loo needs G >= 2")
        b = ((w * r).sum(1, keepdim=True) - w * r) / (G - 1)
    elif kind == "external":
        if external is None:
            raise ValueError("baseline='external' needs external=")
        ext = torch.as_tensor(external, dtype=DTYPE)
        if ext.ndim != 2 or ext.shape[0] != B or ext.shape[1] not in (1, G):
            raise ValueError("external baseline must have shape [B, G] or [B, 1]")
        b = ext.expand(B, G)
    else:
        raise ValueError(f"unknown baseline {kind!r}; choose from {BASELINE_KINDS}")
    return torch.where(mask, b, zero)


def weighted_advantages(
    rewards: Tensor,
    mask: Tensor,
    incl_prob: Tensor | None,
    *,
    baseline: BaselineKind,
    cap: float | None = None,
    constant: float = 0.0,
    external: Tensor | None = None,
) -> WeightedAdvantages:
    """Full per-response weighting pipeline for one step. See module docstring.

    ``baseline`` has no default on purpose (open team decision for C3-C5).
    """
    mask = torch.as_tensor(mask, dtype=torch.bool)
    _check_2d("mask", mask)
    r = torch.as_tensor(rewards, dtype=DTYPE)
    _check_2d("rewards", r, mask.shape)
    w = ht_weights(incl_prob, mask, cap=cap)
    b = compute_baseline(r, mask, w, baseline, constant=constant, external=external)
    zero = torch.zeros_like(r)
    adv = torch.where(mask, torch.where(mask, r, zero) - b, zero)
    pi = (
        torch.where(mask, torch.ones_like(r), zero)
        if incl_prob is None
        else torch.where(mask, torch.as_tensor(incl_prob, dtype=DTYPE), zero)
    )
    return WeightedAdvantages(
        mask=mask,
        incl_prob=pi,
        weight=w,
        baseline=b,
        advantage=adv,
        weighted_advantage=w * adv,
        baseline_kind=baseline,
        group_size=mask.shape[1],
    )


def gradient_estimate(weighted_advantage: Tensor, scores: Tensor, group_size: int) -> Tensor:
    """Per-prompt estimate (1/G) sum_i weighted_advantage_i * s_i.

    weighted_advantage [B, G], scores [B, G, D] -> [B, D]. Used by tests and the synthetic
    toy; in training, the loss with constant denominator G plays this role.
    """
    wa = torch.as_tensor(weighted_advantage, dtype=DTYPE)
    s = torch.as_tensor(scores, dtype=DTYPE)
    if s.shape[:2] != wa.shape:
        raise ValueError("scores must have shape [B, G, D]")
    return (wa.unsqueeze(-1) * s).sum(1) / group_size

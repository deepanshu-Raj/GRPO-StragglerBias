"""Keep (inclusion) probabilities for straggler dropping.  [Aniket's workstream]

Spec
----
Setting: one prompt, G i.i.d. responses with lengths L_1..L_G ~ F. Shortest-K keeps the K
shortest; ties are broken uniformly at random.

Functions (all torch, computed in float64, any leading shape unless stated):

* ``binom_keep_prob(F, G, K) -> q``
    Eq. (1), continuous lengths: q = P[Bin(G-1, F) <= K-1]. Input F in [0, 1]; same shape out.
* ``tie_keep_prob(p_less, p_eq, G, K) -> q``
    Exact multinomial version for discrete lengths. For a response of length l, let
    p_less = P(L < l), p_eq = P(L = l). With a others shorter and t others tied, it is kept
    w.p. clip((K - a) / (t + 1), 0, 1), so
        q = sum_{a,t} Mult(a, t, G-1-a-t; p_less, p_eq, p_gt) * clip((K-a)/(t+1), 0, 1).
    Reduces to Eq. (1) when p_eq = 0.
* ``keep_prob_from_pmf(lengths, support, pmf, G, K)``: tie-aware q for integer lengths and a
    known pmf on a sorted ``support``.
* ``group_ecdf_keep_prob(lengths, G, K)``: plug-in q using each group's own other G-1 lengths
    (one candidate definition of C3's F; see docs/derivation.md §5).
* ``eps_wait_incl_prob(q, eps) -> pi``: C5 inclusion probability, pi = eps + (1-eps) q.
* Reference masks (TEST/REFERENCE UTILITIES ONLY; the training hooks are Tipireddy's):
  ``shortest_k_mask`` (seeded uniform random tie-break), ``random_k_mask``, ``eps_wait_mask``.
  Shapes: lengths [B, G] -> bool mask [B, G] with exactly K True per row (G for an eps-wait step).

Invariants (tested in tests/test_keep_prob.py)
----------------------------------------------
* 0 <= q <= 1; q non-increasing in F (and in l);  F=0 -> 1;  F=1 -> 0 if K<G;  K=G -> 1.
* E[q(L)] = K/G for any F (continuous or discrete, with random tie-breaking).
* All mass tied (p_eq = 1) -> q = K/G.  At a length cap with positive mass, q(cap) > 0.
* Monte Carlo keep rate of ``shortest_k_mask`` matches ``tie_keep_prob``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

Tensor = torch.Tensor
DTYPE = torch.float64


def _check_gk(G: int, K: int) -> None:
    if not (isinstance(G, int) and isinstance(K, int)) or not 1 <= K <= G:
        raise ValueError(f"need integers 1 <= K <= G, got G={G}, K={K}")


def binom_keep_prob(F: Tensor, G: int, K: int) -> Tensor:
    """Eq. (1): q = P[Bin(G-1, F) <= K-1] for continuous lengths. Shape-preserving."""
    _check_gk(G, K)
    F = torch.as_tensor(F, dtype=DTYPE).clamp(0.0, 1.0)
    if K == G:
        return torch.ones_like(F)
    a = torch.arange(K, dtype=DTYPE, device=F.device)
    coef = torch.tensor([math.comb(G - 1, i) for i in range(K)], dtype=DTYPE, device=F.device)
    # torch.pow(0., 0.) == 1, so the F in {0, 1} edge cases are exact.
    terms = coef * F.unsqueeze(-1) ** a * (1.0 - F).unsqueeze(-1) ** (G - 1 - a)
    return terms.sum(-1).clamp(0.0, 1.0)


@lru_cache(maxsize=64)
def _tie_table(G: int, K: int) -> tuple[tuple[int, int, int, float], ...]:
    """(a, t, g, multinomial_coef * keep_fraction) for all terms with nonzero keep fraction."""
    rows = []
    for a in range(G):
        for t in range(G - a):
            g = G - 1 - a - t
            keep = min(1.0, max(0.0, (K - a) / (t + 1)))
            if keep == 0.0:
                continue
            coef = math.factorial(G - 1) / (
                math.factorial(a) * math.factorial(t) * math.factorial(g)
            )
            rows.append((a, t, g, coef * keep))
    return tuple(rows)


def tie_keep_prob(p_less: Tensor, p_eq: Tensor, G: int, K: int) -> Tensor:
    """Exact tie-aware keep probability (multinomial Eq. 1). Shape = broadcast(p_less, p_eq).

    ``p_less`` = P(L < l), ``p_eq`` = P(L = l) for the response's own length l. Probabilities are
    clamped to [0, 1] and p_gt = max(0, 1 - p_less - p_eq); the triple is renormalised so that
    floating-point drift cannot push q outside [0, 1].
    """
    _check_gk(G, K)
    p_less, p_eq = torch.broadcast_tensors(
        torch.as_tensor(p_less, dtype=DTYPE), torch.as_tensor(p_eq, dtype=DTYPE)
    )
    p_less = p_less.clamp(0.0, 1.0)
    p_eq = p_eq.clamp(0.0, 1.0)
    p_gt = (1.0 - p_less - p_eq).clamp(min=0.0)
    tot = p_less + p_eq + p_gt
    p_less, p_eq, p_gt = p_less / tot, p_eq / tot, p_gt / tot
    q = torch.zeros_like(p_less)
    for a, t, g, c in _tie_table(G, K):
        q = q + c * p_less**a * p_eq**t * p_gt**g
    return q.clamp(0.0, 1.0)


def keep_prob_from_pmf(lengths: Tensor, support: Tensor, pmf: Tensor, G: int, K: int) -> Tensor:
    """Tie-aware q for lengths drawn from a known pmf on a sorted 1-D ``support``.

    ``lengths`` values must lie in ``support``; output has the shape of ``lengths``.
    """
    support = torch.as_tensor(support)
    pmf = torch.as_tensor(pmf, dtype=DTYPE)
    if support.ndim != 1 or pmf.shape != support.shape:
        raise ValueError("support and pmf must be 1-D with equal length")
    if not torch.all(support[1:] > support[:-1]):
        raise ValueError("support must be strictly increasing")
    lengths = torch.as_tensor(lengths)
    idx = torch.searchsorted(support, lengths.to(support.dtype))
    if torch.any(idx >= support.numel()) or torch.any(
        support[idx.clamp(max=support.numel() - 1)] != lengths.to(support.dtype)
    ):
        raise ValueError("every length must be a support point")
    cdf_left = torch.cumsum(pmf, 0) - pmf
    return tie_keep_prob(cdf_left[idx], pmf[idx], G, K)


def group_ecdf_keep_prob(lengths: Tensor, K: int) -> Tensor:
    """Plug-in q using each group's empirical CDF of the *other* G-1 lengths.

    p_less = #{j != i : L_j < L_i} / (G-1),  p_eq = #{j != i : L_j = L_i} / (G-1).
    With distinct lengths this is F_hat = rank / (G-1) (0-based rank), i.e. fixed rank weights
    [1, 1, 1.003, 1.028, 1.142, 1.564] for G=8, K=6. lengths: [B, G] -> q: [B, G].
    """
    lengths = torch.as_tensor(lengths)
    if lengths.ndim != 2:
        raise ValueError("lengths must have shape [B, G]")
    G = lengths.shape[1]
    _check_gk(G, K)
    if G < 2:
        raise ValueError("group ECDF needs G >= 2")
    li = lengths.unsqueeze(-1)
    lj = lengths.unsqueeze(-2)
    less = (lj < li).sum(-1).to(DTYPE)
    eq = (lj == li).sum(-1).to(DTYPE) - 1.0  # exclude self
    return tie_keep_prob(less / (G - 1), eq / (G - 1), G, K)


def eps_wait_incl_prob(q: Tensor, eps: float) -> Tensor:
    """C5 marginal inclusion probability pi = eps + (1 - eps) q  (so 1/pi <= 1/eps)."""
    if not 0.0 < eps <= 1.0:
        raise ValueError("eps must be in (0, 1]")
    q = torch.as_tensor(q, dtype=DTYPE)
    return eps + (1.0 - eps) * q


# --------------------------------------------------------------------------------------------
# Reference masks (test / analysis utilities only; NOT the training hooks)
# --------------------------------------------------------------------------------------------


def _ranks_with_random_ties(lengths: Tensor, generator: torch.Generator | None) -> Tensor:
    """0-based rank of each entry within its row; ties broken uniformly at random."""
    B, G = lengths.shape
    u = torch.rand(B, G, generator=generator, dtype=DTYPE).to(lengths.device)
    perm = torch.argsort(u, dim=1)  # random pre-permutation
    l_perm = lengths.gather(1, perm)
    order_in_perm = torch.argsort(l_perm, dim=1, stable=True)  # stable => random among ties
    order = perm.gather(1, order_in_perm)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(G, device=lengths.device).expand(B, G))
    return ranks


def shortest_k_mask(lengths: Tensor, K: int, generator: torch.Generator | None = None) -> Tensor:
    """Keep the K shortest per row, uniform random tie-breaking. [B, G] -> bool [B, G]."""
    lengths = torch.as_tensor(lengths)
    if lengths.ndim != 2:
        raise ValueError("lengths must have shape [B, G]")
    _check_gk(lengths.shape[1], K)
    return _ranks_with_random_ties(lengths, generator) < K


def random_k_mask(
    B: int, G: int, K: int, generator: torch.Generator | None = None, device: str | None = None
) -> Tensor:
    """Uniformly random K of G per row (C2). Returns bool [B, G]."""
    _check_gk(G, K)
    u = torch.rand(B, G, generator=generator, dtype=DTYPE)
    ranks = torch.argsort(torch.argsort(u, dim=1), dim=1)
    return (ranks < K).to(device) if device is not None else ranks < K


def eps_wait_mask(
    lengths: Tensor, K: int, wait: bool, generator: torch.Generator | None = None
) -> Tensor:
    """C5 step mask: all G kept if this step waits (``wait``), else shortest-K.

    ``wait`` is a single step-level coin shared by every prompt in the step (drawn by the caller
    with P(wait) = eps). Marginal inclusion probability is ``eps_wait_incl_prob(q, eps)``.
    """
    lengths = torch.as_tensor(lengths)
    if wait:
        return torch.ones(lengths.shape, dtype=torch.bool, device=lengths.device)
    return shortest_k_mask(lengths, K, generator)

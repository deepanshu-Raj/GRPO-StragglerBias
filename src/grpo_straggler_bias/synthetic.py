"""SYNTHETIC fixtures and exact enumeration for estimator tests.  [Aniket's workstream]

Spec
----
A ``TypeModel`` is a toy policy over M response "types": type k has probability p_k, a
deterministic integer length l_k, reward r_k, and score vector s_k in R^D (E_p[s] must be 0 for
s to be a valid score). Lengths may coincide across types (ties).

``enumerate_groups(model, G, K, policy)`` lists every distinguishable outcome of drawing a group
of G i.i.d. types and applying a keep rule, with its exact probability:

* ``policy="shortest"``: keep the K shortest, uniform random tie-breaking. Within the boundary
  length class the kept counts per type follow a multivariate hypergeometric law.
* ``policy="random"``: uniformly random K of G (same as shortest with all lengths equal).
* ``policy="full"``: keep all G.

Returns ``GroupEnumeration`` with ``prob`` [N] (sums to 1), ``types`` [N, G] (long),
``mask`` [N, G] (bool). Any estimator f(group) -> R^D has exact expectation
``sum_n prob[n] * f(row n)``; responses of the same type are identical, so which tied copies
are kept does not affect the estimator value. This gives exact (noise-free) tests of
unbiasedness, Eq. (2), LOO bias, cap bias, etc., and finite exact variances (the continuous
toy has infinite-variance HT weights; see docs/derivation.md §4).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from .keep_prob import DTYPE, tie_keep_prob

Tensor = torch.Tensor


@dataclass(frozen=True)
class TypeModel:
    p: Tensor  # [M]
    length: Tensor  # [M] integer-valued
    reward: Tensor  # [M]
    score: Tensor  # [M, D]

    def __post_init__(self) -> None:
        M = self.p.shape[0]
        if self.length.shape != (M,) or self.reward.shape != (M,) or self.score.shape[0] != M:
            raise ValueError("inconsistent TypeModel shapes")
        if not torch.isclose(self.p.sum(), torch.tensor(1.0, dtype=self.p.dtype)):
            raise ValueError("p must sum to 1")

    @property
    def M(self) -> int:
        return self.p.shape[0]

    def grad_true(self) -> Tensor:
        """grad J = E[r s] (= E[(r - b) s] for any constant b when E[s] = 0)."""
        return (self.p * self.reward) @ self.score

    def keep_prob(self, G: int, K: int) -> Tensor:
        """Exact tie-aware marginal keep probability of each type under shortest-K. [M]"""
        li, lj = self.length.unsqueeze(1), self.length.unsqueeze(0)
        p_less = ((lj < li).to(DTYPE) * self.p).sum(1)
        p_eq = ((lj == li).to(DTYPE) * self.p).sum(1)
        return tie_keep_prob(p_less, p_eq, G, K)

    def expect(self, per_type: Tensor) -> Tensor:
        """E over one response of a per-type quantity of shape [M] or [M, D]."""
        return torch.tensordot(self.p, per_type, dims=1)


def softmax_type_model(p, length, reward) -> TypeModel:
    """Softmax policy over types: score s_k = e_k - p (length sampling independent of theta)."""
    p = torch.as_tensor(p, dtype=DTYPE)
    M = p.shape[0]
    return TypeModel(
        p=p,
        length=torch.as_tensor(length, dtype=DTYPE),
        reward=torch.as_tensor(reward, dtype=DTYPE),
        score=torch.eye(M, dtype=DTYPE) - p,
    )


def product_type_model(p_class, reward, p_len, lengths) -> TypeModel:
    """Types = (class c, length l) with P = p_class[c] * p_len[l]; score depends on class only.

    Length is then independent of (reward, score): the control case where selection is harmless
    in expectation and every baseline studied should be unbiased.
    """
    pc = torch.as_tensor(p_class, dtype=DTYPE)
    pl = torch.as_tensor(p_len, dtype=DTYPE)
    C, Lc = pc.shape[0], pl.shape[0]
    s_class = torch.eye(C, dtype=DTYPE) - pc
    p = (pc[:, None] * pl[None, :]).reshape(-1)
    length = torch.as_tensor(lengths, dtype=DTYPE).repeat(C)
    reward = torch.as_tensor(reward, dtype=DTYPE).repeat_interleave(Lc)
    score = s_class.repeat_interleave(Lc, dim=0)
    return TypeModel(p=p, length=length, reward=reward, score=score)


@dataclass(frozen=True)
class GroupEnumeration:
    prob: Tensor  # [N]
    types: Tensor  # [N, G] long
    mask: Tensor  # [N, G] bool

    def gather(self, per_type: Tensor) -> Tensor:
        """Per-response values [N, G, ...] from per-type values [M, ...]."""
        return per_type[self.types]

    def expect(self, values: Tensor) -> Tensor:
        """Exact expectation of per-group values [N, ...]."""
        return torch.tensordot(self.prob, values.to(DTYPE), dims=1)

    def variance_trace(self, values: Tensor) -> Tensor:
        """Exact trace of Cov of per-group vector values [N, D]."""
        mean = self.expect(values)
        return self.expect(((values - mean) ** 2).sum(-1))


def _compositions(n: int, m: int) -> Iterator[tuple[int, ...]]:
    if m == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, m - 1):
            yield (i, *rest)


def _bounded_compositions(total: int, caps: list[int]) -> Iterator[tuple[int, ...]]:
    if not caps:
        if total == 0:
            yield ()
        return
    for i in range(min(total, caps[0]) + 1):
        for rest in _bounded_compositions(total - i, caps[1:]):
            yield (i, *rest)


def enumerate_groups(
    model: TypeModel, G: int, K: int, policy: str = "shortest"
) -> GroupEnumeration:
    if policy not in {"shortest", "random", "full"}:
        raise ValueError(f"unknown policy {policy!r}")
    if not 1 <= K <= G:
        raise ValueError("need 1 <= K <= G")
    M = model.M
    length = model.length if policy == "shortest" else torch.zeros(M, dtype=DTYPE)
    classes = sorted({float(v) for v in length.tolist()})
    class_members = [[k for k in range(M) if float(length[k]) == v] for v in classes]
    p = model.p.tolist()
    probs, types, masks = [], [], []
    for comp in _compositions(G, M):
        base = math.factorial(G)
        for k, c in enumerate(comp):
            base = base / math.factorial(c) * (p[k] ** c if c else 1.0)
        if base == 0.0:
            continue
        # walk length classes, building the list of kept-count options
        options: list[tuple[float, list[int]]] = [(1.0, [0] * M)]
        left = G if policy == "full" else K
        for members in class_members:
            n = sum(comp[k] for k in members)
            if n == 0:
                continue
            if n <= left:
                for _, kept in options:
                    for k in members:
                        kept[k] = comp[k]
                left -= n
            elif left > 0:
                new = []
                denom = math.comb(n, left)
                for split in _bounded_compositions(left, [comp[k] for k in members]):
                    w = math.prod(
                        math.comb(comp[k], s) for k, s in zip(members, split, strict=True)
                    )
                    for pw, kept in options:
                        kk = list(kept)
                        for k, s in zip(members, split, strict=True):
                            kk[k] = s
                        new.append((pw * w / denom, kk))
                options = new
                left = 0
        row_types = [k for k in range(M) for _ in range(comp[k])]
        for pw, kept in options:
            row_mask = []
            for k in range(M):
                row_mask += [True] * kept[k] + [False] * (comp[k] - kept[k])
            probs.append(base * pw)
            types.append(row_types)
            masks.append(row_mask)
    return GroupEnumeration(
        prob=torch.tensor(probs, dtype=DTYPE),
        types=torch.tensor(types, dtype=torch.long),
        mask=torch.tensor(masks, dtype=torch.bool),
    )


def default_type_model() -> TypeModel:
    """SYNTHETIC 4-type model mirroring analysis/toy: short-correct, medium-correct, short-wrong,
    long-wrong (rambling). Integer lengths (in units of 100 tokens) are distinct."""
    return softmax_type_model(
        p=[0.30, 0.25, 0.15, 0.30], length=[2, 3, 1, 7], reward=[1.0, 1.0, 0.0, 0.0]
    )


# --------------------------------------------------------------------------------------------
# Continuous toy (mirrors analysis/toy/toy_bias_check.py): lognormal lengths per type
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ContinuousToy:
    """SYNTHETIC softmax policy over types with lognormal lengths (unbounded support)."""

    p: Tensor
    reward: Tensor
    log_mu: Tensor
    sigma: float

    @staticmethod
    def default() -> ContinuousToy:
        return ContinuousToy(
            p=torch.tensor([0.30, 0.25, 0.15, 0.30], dtype=DTYPE),
            reward=torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=DTYPE),
            log_mu=torch.log(torch.tensor([150.0, 300.0, 120.0, 700.0], dtype=DTYPE)),
            sigma=0.35,
        )

    @property
    def score_table(self) -> Tensor:
        return torch.eye(self.p.shape[0], dtype=DTYPE) - self.p

    def grad_true(self) -> Tensor:
        return (self.p * self.reward) @ self.score_table

    def cdf(self, L: Tensor) -> Tensor:
        z = (torch.log(L).unsqueeze(-1) - self.log_mu) / self.sigma
        return (self.p * 0.5 * (1 + torch.erf(z / math.sqrt(2)))).sum(-1)

    def sample(self, n: int, G: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """types [n, G], lengths [n, G], rewards [n, G]."""
        k = torch.multinomial(self.p, n * G, replacement=True, generator=gen).reshape(n, G)
        L = torch.exp(self.log_mu[k] + self.sigma * torch.randn(n, G, dtype=DTYPE, generator=gen))
        return k, L, self.reward[k]


def toy_condition_estimates(
    toy: ContinuousToy, n: int, G: int, K: int, eps: float, gen: torch.Generator
) -> dict[str, Tensor]:
    """Per-group gradient estimates [n, D] for the conditions in the findings table.

    Uses the library end to end (masks, q, weights, baselines). C3* = exact (oracle) q.
    The C5 coin is drawn per group here (each simulated group stands for one step).
    """
    from .keep_prob import (
        binom_keep_prob,
        eps_wait_incl_prob,
        group_ecdf_keep_prob,
        random_k_mask,
        shortest_k_mask,
    )
    from .weights import gradient_estimate, weighted_advantages

    k, L, r = toy.sample(n, G, gen)
    S = toy.score_table[k]
    short = shortest_k_mask(L, K, gen)
    full = torch.ones_like(short)
    rnd = random_k_mask(n, G, K, gen)
    wait = (torch.rand(n, 1, dtype=DTYPE, generator=gen) < eps).expand(n, G)
    m5 = short | wait
    q = binom_keep_prob(toy.cdf(L), G, K)
    q_grp = group_ecdf_keep_prob(L, K)
    pi5 = eps_wait_incl_prob(q, eps)

    def est(mask, pi, baseline, norm=G, cap=None, constant=0.0):
        out = weighted_advantages(r, mask, pi, baseline=baseline, cap=cap, constant=constant)
        return gradient_estimate(out.weighted_advantage, S, norm)

    return {
        "C0 group-mean /G": est(full, None, "kept_mean"),
        "C0 RLOO /G": est(full, None, "weighted_loo"),
        "C1 shortest-6, kept-mean /K": est(short, None, "kept_mean", norm=K),
        "C2 random-6, kept-mean /K": est(rnd, None, "kept_mean", norm=K),
        "C3* true-q HT, b=0 /G": est(short, q, "constant"),
        "C3* true-q HT, b=0.5 /G": est(short, q, "constant", constant=0.5),
        "C3* true-q, weighted LOO /G": est(short, q, "weighted_loo"),
        "C3* true-q, HT-LOO /G": est(short, q, "ht_loo"),
        "C3 group-ECDF, weighted LOO /G": est(short, q_grp, "weighted_loo"),
        "C3 group-ECDF, b=0 /G": est(short, q_grp, "constant"),
        "C4-oracle-q cap 10, b=0 /G": est(short, q, "constant", cap=10.0),
        "C4-oracle-q cap 10, weighted LOO /G": est(short, q, "weighted_loo", cap=10.0),
        "C5 true-pi, b=0 /G": est(m5, pi5, "constant"),
        "C5 true-pi, weighted LOO /G": est(m5, pi5, "weighted_loo"),
        "C5 true-pi, HT-LOO /G": est(m5, pi5, "ht_loo"),
        "C5 with plain q (WRONG), b=0 /G": est(m5, q, "constant"),
    }

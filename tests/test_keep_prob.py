"""Tests for keep_prob.py (SYNTHETIC inputs, fixed seeds)."""

import itertools
import math

import numpy as np
import pytest
import torch

from grpo_straggler_bias.keep_prob import (
    binom_keep_prob,
    eps_wait_incl_prob,
    eps_wait_mask,
    group_ecdf_keep_prob,
    keep_prob_from_pmf,
    random_k_mask,
    shortest_k_mask,
    tie_keep_prob,
)

D = torch.float64
G, K = 8, 6


# ---------------------------------------------------------------- analytic edge cases
def test_binom_edges_and_monotone():
    F = torch.linspace(0, 1, 101, dtype=D)
    q = binom_keep_prob(F, G, K)
    assert q[0] == 1.0 and q[-1] == 0.0
    assert torch.all(q.diff() <= 1e-15)
    assert torch.all(binom_keep_prob(F, G, G) == 1.0)
    # K = 1: kept iff shortest => (1-F)^(G-1)
    torch.testing.assert_close(binom_keep_prob(F, G, 1), (1 - F) ** (G - 1))


def test_binom_matches_direct_sum():
    F = torch.tensor([0.1, 0.37, 0.8], dtype=D)
    ref = [
        sum(math.comb(G - 1, a) * f**a * (1 - f) ** (G - 1 - a) for a in range(K))
        for f in F.tolist()
    ]
    torch.testing.assert_close(binom_keep_prob(F, G, K), torch.tensor(ref, dtype=D))


def test_binom_tail_is_quadratic():
    # q ~ C(G-1, 2) (1-F)^2 as F -> 1 (for K = G-2); the source of the infinite variance of 1/q
    eps = torch.tensor([1e-3, 1e-4], dtype=D)
    ratio = binom_keep_prob(1 - eps, G, K) / (math.comb(G - 1, 2) * eps**2)
    torch.testing.assert_close(ratio, torch.ones(2, dtype=D), rtol=1e-2, atol=0)


@pytest.mark.parametrize("K_", [1, 3, 6, 8])
def test_expected_q_equals_k_over_g_continuous(K_):
    # E[q(L)] = int_0^1 q(u) du (F(L) ~ U(0,1)); q is a degree-(G-1) polynomial => exact quadrature
    x, w = np.polynomial.legendre.leggauss(16)
    u = torch.tensor((x + 1) / 2, dtype=D)
    val = (torch.tensor(w / 2, dtype=D) * binom_keep_prob(u, G, K_)).sum()
    assert abs(val.item() - K_ / G) < 1e-13


def test_tie_reduces_to_binom_without_ties():
    F = torch.linspace(0, 1, 23, dtype=D)
    torch.testing.assert_close(
        tie_keep_prob(F, torch.zeros_like(F), G, K), binom_keep_prob(F, G, K)
    )


def test_all_tied_gives_k_over_g():
    assert abs(tie_keep_prob(torch.tensor(0.0), torch.tensor(1.0), G, K).item() - K / G) < 1e-14


def test_tie_against_bruteforce_permutations():
    # Small case: enumerate all length configurations AND all tie-break permutations.
    G_, K_ = 4, 2
    support = [0, 1, 2]
    pmf = [0.5, 0.3, 0.2]
    for own in support:
        num = den = 0.0
        for others in itertools.product(range(3), repeat=G_ - 1):
            pr = math.prod(pmf[o] for o in others)
            lens = [own, *others]
            kept = 0
            perms = list(itertools.permutations(range(G_)))
            for perm in perms:  # perm = random priority; sort by (length, priority)
                order = sorted(range(G_), key=lambda i: (lens[i], perm[i]))
                kept += order.index(0) < K_
            num += pr * kept / len(perms)
            den += pr
        p_less = sum(pmf[v] for v in support if v < own)
        q = tie_keep_prob(torch.tensor(p_less, dtype=D), torch.tensor(pmf[own], dtype=D), G_, K_)
        q = q.item()
        assert abs(q - num / den) < 1e-12


def test_discrete_expected_q_and_cap_mass():
    rng = np.random.default_rng(0)
    for _ in range(5):
        pmf = torch.tensor(rng.dirichlet(np.ones(12)), dtype=D)
        support = torch.arange(12)
        q = keep_prob_from_pmf(support, support, pmf, G, K)
        assert abs((pmf * q).sum().item() - K / G) < 1e-12
        assert torch.all(q.diff() <= 1e-12)
    # length cap with a point mass: tie-aware q(cap) > 0, naive Bin(F(cap)=1) gives 0
    pmf = torch.tensor([0.3, 0.3, 0.15, 0.25], dtype=D)  # last = mass at cap
    q_cap = keep_prob_from_pmf(torch.tensor([3]), torch.arange(4), pmf, G, K).item()
    assert q_cap > 0.05
    assert binom_keep_prob(torch.tensor(1.0), G, K).item() == 0.0


def test_keep_prob_from_pmf_rejects_off_support():
    with pytest.raises(ValueError):
        keep_prob_from_pmf(torch.tensor([5]), torch.arange(3), torch.ones(3) / 3, G, K)


def test_group_ecdf_rank_weights():
    lengths = torch.tensor([[40, 10, 60, 20, 80, 30, 70, 50]])
    q = group_ecdf_keep_prob(lengths, K)
    ranks = lengths.argsort(1).argsort(1)
    expected_w = torch.tensor([1.0, 1.0, 1.003, 1.028, 1.142, 1.564, float("inf"), float("inf")])
    w = 1 / q[0][ranks[0].argsort()]
    torch.testing.assert_close(w[:K], expected_w[:K].to(D), atol=1e-3, rtol=0)
    assert torch.all(q[0][ranks[0] >= 7] == 0)  # the longest is "never kept" given the group


def test_eps_wait_bound():
    q = torch.rand(1000, dtype=D, generator=torch.Generator().manual_seed(0))
    pi = eps_wait_incl_prob(q, 0.2)
    assert torch.all(1 / pi <= 5 + 1e-12) and torch.all(pi >= q)
    assert torch.all(1 / eps_wait_incl_prob(torch.zeros(3), 0.2) == 5)


# ---------------------------------------------------------------- reference masks
def test_shortest_mask_basic_and_seeded():
    lengths = torch.tensor([[40, 10, 60, 20, 80, 30, 70, 50]])
    m = shortest_k_mask(lengths, K, torch.Generator().manual_seed(0))
    assert m.tolist() == [[True, True, True, True, False, True, False, True]]
    ties = torch.ones(4, G)
    a = shortest_k_mask(ties, K, torch.Generator().manual_seed(1))
    b = shortest_k_mask(ties, K, torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and torch.all(a.sum(1) == K)


def test_random_and_eps_masks():
    m = random_k_mask(100, G, K, torch.Generator().manual_seed(0))
    assert torch.all(m.sum(1) == K)
    lengths = torch.arange(16.0).reshape(2, G)
    assert torch.all(eps_wait_mask(lengths, K, wait=True))
    assert torch.all(eps_wait_mask(lengths, K, wait=False).sum(1) == K)


def test_mc_keep_rate_matches_tie_q_fast():
    gen = torch.Generator().manual_seed(2)
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.15, 0.25], dtype=D)
    L = torch.multinomial(pmf, 40_000 * G, replacement=True, generator=gen).reshape(-1, G)
    m = shortest_k_mask(L, K, gen)
    q = keep_prob_from_pmf(torch.arange(5), torch.arange(5), pmf, G, K)
    for v in range(5):
        sel = L == v
        rate = m[sel].to(D).mean().item()
        se = math.sqrt(q[v] * (1 - q[v]) / sel.sum().item()) + 1e-9
        assert abs(rate - q[v].item()) < 5 * se + 1e-3


@pytest.mark.slow
def test_mc_keep_rate_matches_binom_continuous_slow():
    gen = torch.Generator().manual_seed(3)
    u = torch.rand(400_000, G, dtype=D, generator=gen)  # F(L) ~ U(0,1)
    m = shortest_k_mask(u, K, gen)
    bins = torch.linspace(0, 1, 21, dtype=D)
    idx = torch.bucketize(u, bins[1:-1])
    q = binom_keep_prob(u, G, K)
    for b in range(20):
        sel = idx == b
        assert abs(m[sel].to(D).mean() - q[sel].mean()) < 4e-3

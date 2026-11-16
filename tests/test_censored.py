"""Tests for censored.py (Kaplan-Meier, normalisation, pooled C4/C3 estimators). SYNTHETIC."""

import math

import pytest
import torch

from grpo_straggler_bias.censored import (
    PooledLengthEstimator,
    c3_keep_prob,
    group_scale,
    kaplan_meier,
    normalize_group,
)
from grpo_straggler_bias.keep_prob import (
    binom_keep_prob,
    group_ecdf_keep_prob,
    shortest_k_mask,
)

D = torch.float64
G, K = 8, 6


def test_km_without_censoring_is_ecdf():
    t = torch.tensor([3.0, 1.0, 2.0, 2.0, 5.0, 3.0, 3.0, 4.0], dtype=D)
    cdf = kaplan_meier(t, torch.ones(8, dtype=torch.bool))
    grid = torch.tensor([0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0], dtype=D)
    ecdf = (t[None, :] <= grid[:, None]).to(D).mean(1)
    torch.testing.assert_close(cdf.at(grid)[1], ecdf, atol=1e-15, rtol=0)
    left = (t[None, :] < grid[:, None]).to(D).mean(1)
    torch.testing.assert_close(cdf.at(grid)[0], left, atol=1e-15, rtol=0)


def test_km_hand_example_with_tied_event_and_censoring():
    # events at 1, 2, 3; a censoring tied with the event at 2 (still at risk at 2)
    cdf = kaplan_meier(torch.tensor([1.0, 2.0, 2.0, 3.0]), torch.tensor([1, 1, 0, 1]).bool())
    s = 1 - cdf.at(torch.tensor([1.0, 2.0, 3.0]))[1]
    torch.testing.assert_close(s, torch.tensor([0.75, 0.5, 0.0], dtype=D))


def test_km_matches_known_survival_under_independent_censoring():
    gen = torch.Generator().manual_seed(0)
    n = 20_000
    T = -torch.log(torch.rand(n, dtype=D, generator=gen))  # Exp(1)
    C = -2.0 * torch.log(torch.rand(n, dtype=D, generator=gen))  # Exp(1/2)
    cdf = kaplan_meier(torch.minimum(T, C), T <= C)
    grid = torch.linspace(0.01, 2.0, 200, dtype=D)  # S(2) = 0.135
    err = (cdf.at(grid)[1] - (1 - torch.exp(-grid))).abs().max().item()
    assert err < 0.02
    naive = kaplan_meier(torch.minimum(T, C), torch.ones(n, dtype=torch.bool))
    assert (naive.at(grid)[1] - (1 - torch.exp(-grid))).abs().max().item() > 0.1


def test_normalize_group_hand_example():
    L = torch.tensor([[40.0, 10, 60, 20, 80, 30, 70, 50]])
    m = shortest_k_mask(L, K, torch.Generator().manual_seed(0))
    assert group_scale(L, m, K).item() == 30.0  # ceil(6/2)=3rd shortest
    t, e = normalize_group(L, m, K)
    torch.testing.assert_close(t, torch.tensor([[4 / 3, 1 / 3, 2, 2 / 3, 2, 1, 2, 5 / 3]], dtype=D))
    assert e.tolist() == [[True, True, True, True, False, True, False, True]]


def test_c4_never_reads_dropped_lengths():
    gen = torch.Generator().manual_seed(1)
    est_a = PooledLengthEstimator(G, K, censored=True)
    est_b = PooledLengthEstimator(G, K, censored=True)
    for _ in range(5):
        L = torch.exp(torch.randn(32, G, dtype=D, generator=gen)) * 100
        m = shortest_k_mask(L, K, gen)
        L_garbage = L.clone()
        L_garbage[~m] = float("nan")
        qa, qb = est_a.step(L, m), est_b.step(L_garbage, m)
        torch.testing.assert_close(qa[m], qb[m])
        assert torch.all(torch.isnan(qb[~m]))
        assert torch.all((qa[m] > 0) & (qa[m] <= 1))


def test_window_and_include_current():
    est = PooledLengthEstimator(G, K, censored=True, window=20)
    L = torch.arange(1.0, 1 + 4 * G).reshape(4, G)
    m = shortest_k_mask(L, K)
    est.step(L, m)
    assert est.last_used_current  # first step: no history
    est.step(L, m)
    assert not est.last_used_current
    for _ in range(30):
        est.update(L, m)
    assert len(est) == 20
    assert (
        PooledLengthEstimator(G, K, censored=True, include_current=True).step(L, m).shape == L.shape
    )


def test_c3_sources():
    gen = torch.Generator().manual_seed(2)
    L = torch.exp(torch.randn(16, G, dtype=D, generator=gen))
    m = shortest_k_mask(L, K, gen)
    torch.testing.assert_close(
        c3_keep_prob(L, m, K, f_source="group_ecdf"), group_ecdf_keep_prob(L, K)
    )

    def oracle(x):
        F = 0.5 * (1 + torch.erf(torch.log(x) / math.sqrt(2)))
        return F, F

    torch.testing.assert_close(
        c3_keep_prob(L, m, K, f_source="oracle", oracle_cdf=oracle),
        binom_keep_prob(oracle(L)[0], G, K),
    )
    q = c3_keep_prob(
        L, m, K, f_source="pooled_uncensored", pooled=PooledLengthEstimator(G, K, censored=False)
    )
    assert torch.all(torch.isfinite(q))  # uncensored variant gives q for dropped ones too
    with pytest.raises(ValueError):
        c3_keep_prob(
            L, m, K, f_source="pooled_uncensored", pooled=PooledLengthEstimator(G, K, censored=True)
        )
    with pytest.raises(TypeError):
        c3_keep_prob(L, m, K)  # f_source is required


def _scale_family_steps(n_steps, B, gen, sigma=0.6):
    for _ in range(n_steps):
        c = torch.exp(math.log(300) + 0.5 * torch.randn(B, 1, dtype=D, generator=gen))
        z = torch.randn(B, G, dtype=D, generator=gen)
        L = c * torch.exp(sigma * z)
        u = 0.5 * (1 + torch.erf(z / math.sqrt(2)))  # true F_x(L)
        yield L, c.reshape(-1), binom_keep_prob(u, G, K)


@pytest.mark.parametrize("censored", [True, False])
def test_oracle_scale_recovers_q_in_scale_family(censored):
    # With the TRUE per-prompt scale, normalised lengths are i.i.d. and censoring at the K-th
    # shortest is independent of the unit's own length => KM (or ECDF) recovers q.
    gen = torch.Generator().manual_seed(3)
    est = PooledLengthEstimator(G, K, censored=censored, window=20)
    errs = []
    for i, (L, c, q) in enumerate(_scale_family_steps(30, 64, gen)):
        m = shortest_k_mask(L, K, gen)
        q_hat = est.step(L, m, scale=c)
        if i >= 20:
            errs.append((q_hat - q)[m].abs().mean())
    assert torch.stack(errs).mean() < 0.02


@pytest.mark.slow
def test_calibration_degrades_outside_scale_family_slow():
    # Documented SYNTHETIC finding (analysis/toy/FINDINGS_SYNTHETIC.md): with the true scale,
    # KM-based q is calibrated in the scale family and degrades when shape varies by prompt.
    from grpo_straggler_bias.synthetic_calibration import run_calibration

    mae = {
        f: run_calibration(f, seed=0)["c4_km_oracle_scale"]["mae"]
        for f in ("scale", "shape_sigma", "shape_mixture")
    }
    assert mae["scale"] < 0.01
    assert mae["shape_sigma"] > 0.02 and mae["shape_mixture"] > 0.02

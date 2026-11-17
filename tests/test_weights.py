"""Tests for weights.py and weight_diagnostics.py.

Expectations are EXACT (enumeration over discrete SYNTHETIC type models, see synthetic.py),
so these tests have no Monte Carlo noise and do not suffer from the infinite variance of 1/q
in continuous models.
"""

import math

import pytest
import torch

from grpo_straggler_bias.keep_prob import eps_wait_incl_prob
from grpo_straggler_bias.synthetic import (
    default_type_model,
    enumerate_groups,
    product_type_model,
    softmax_type_model,
)
from grpo_straggler_bias.weight_diagnostics import weight_diagnostics
from grpo_straggler_bias.weights import (
    BASELINE_KINDS,
    compute_baseline,
    gradient_estimate,
    ht_weights,
    weighted_advantages,
)

D = torch.float64
G, K, EPS = 8, 6, 0.2
ATOL = 1e-12


def estimate(enum, model, incl_type=None, *, baseline, cap=None, constant=0.0, norm=G):
    """Exact expectation of (1/norm) sum_kept w_i (r_i - b_i) s_i over the enumeration."""
    r = enum.gather(model.reward)
    s = enum.gather(model.score)
    pi = None if incl_type is None else enum.gather(incl_type)
    out = weighted_advantages(r, enum.mask, pi, baseline=baseline, cap=cap, constant=constant)
    return enum.expect(gradient_estimate(out.weighted_advantage, s, norm))


def rel(x, ref):
    return (torch.linalg.norm(x - ref) / torch.linalg.norm(ref)).item()


@pytest.fixture(scope="module")
def model():
    return default_type_model()


@pytest.fixture(scope="module")
def short_enum(model):
    return enumerate_groups(model, G, K, "shortest")


@pytest.fixture(scope="module")
def tied_model():
    # lengths coincide across types (ties between different rewards), so tie-breaking matters
    return softmax_type_model([0.3, 0.2, 0.2, 0.3], [1, 2, 2, 3], [1.0, 1.0, 0.0, 0.0])


# ---------------------------------------------------------------- enumeration sanity
def test_enumeration_probabilities_and_keep_rates(model, short_enum, tied_model):
    for m in (model, tied_model):
        e = enumerate_groups(m, G, K, "shortest")
        assert abs(e.prob.sum().item() - 1) < 1e-12
        assert torch.all(e.mask.sum(1) == K)
        q = m.keep_prob(G, K)
        for k in range(m.M):
            kept_k = e.expect(((e.types == k) & e.mask).sum(1).to(D))
            assert abs(kept_k.item() / (G * m.p[k].item()) - q[k].item()) < 1e-12
        assert abs((m.p * q).sum().item() - K / G) < 1e-12  # E[q] = K/G


# ---------------------------------------------------------------- Eq. (2)
@pytest.mark.parametrize("b", [0.0, 0.5])
def test_eq2_constant_baseline_exact(model, short_enum, tied_model, b):
    for m in (model, tied_model):
        e = enumerate_groups(m, G, K, "shortest")
        q = m.keep_prob(G, K)
        got = estimate(e, m, baseline="constant", constant=b, norm=K) - m.grad_true()
        Eq = m.expect(q)
        rs = m.reward[:, None] * m.score
        cov_q_rs = m.expect(q[:, None] * rs) - Eq * m.expect(rs)
        pred = cov_q_rs / Eq - b * m.expect(q[:, None] * m.score) / Eq
        torch.testing.assert_close(got, pred, atol=ATOL, rtol=0)
        assert torch.linalg.norm(pred) > 1e-3  # the bias is real in these models


# ---------------------------------------------------------------- HT unbiasedness
@pytest.mark.parametrize("b", [0.0, 0.5, -1.0])
def test_ht_unbiased_exact_constant_baseline(model, tied_model, b):
    for m in (model, tied_model):
        e = enumerate_groups(m, G, K, "shortest")
        got = estimate(e, m, m.keep_prob(G, K), baseline="constant", constant=b)
        torch.testing.assert_close(got, m.grad_true(), atol=ATOL, rtol=0)


def test_ht_with_naive_q_biased_under_ties(tied_model):
    # Using continuous Eq.(1) with F = P(L <= l) instead of the tie-aware q is wrong with ties.
    from grpo_straggler_bias.keep_prob import binom_keep_prob

    m = tied_model
    F = torch.stack([(m.p * (m.length <= m.length[k])).sum() for k in range(m.M)])
    e = enumerate_groups(m, G, K, "shortest")
    got = estimate(e, m, binom_keep_prob(F, G, K).clamp(min=1e-3), baseline="constant")
    assert rel(got, m.grad_true()) > 1e-2


# ---------------------------------------------------------------- LOO baselines
def test_weighted_loo_biased_under_shortest_k(model, short_enum):
    got = estimate(short_enum, model, model.keep_prob(G, K), baseline="weighted_loo")
    assert rel(got, model.grad_true()) > 0.05  # finding 4 reproduced (exact, discrete model)


def test_ht_loo_biased_under_shortest_k(model, short_enum):
    got = estimate(short_enum, model, model.keep_prob(G, K), baseline="ht_loo")
    assert rel(got, model.grad_true()) > 1e-3


def test_loo_baselines_unbiased_when_length_independent_of_reward():
    # control: length independent of (reward, score) => no selection bias for either LOO
    m = product_type_model([0.4, 0.6], [1.0, 0.0], [0.5, 0.3, 0.2], [1, 2, 3])
    e = enumerate_groups(m, G, K, "shortest")
    q = m.keep_prob(G, K)
    assert q.max() - q.min() > 0.3  # q really varies
    for kind in ("weighted_loo", "ht_loo", "constant"):
        torch.testing.assert_close(
            estimate(e, m, q, baseline=kind), m.grad_true(), atol=ATOL, rtol=0
        )


# ---------------------------------------------------------------- C5
def test_c5_pi_unbiased_q_biased_exact(model, short_enum):
    full = enumerate_groups(model, G, G, "full")
    q = model.keep_prob(G, K)
    pi = eps_wait_incl_prob(q, EPS)
    assert torch.all(1 / pi <= 1 / EPS + 1e-12)

    def c5(incl):
        return EPS * estimate(full, model, incl, baseline="constant") + (1 - EPS) * estimate(
            short_enum, model, incl, baseline="constant"
        )

    torch.testing.assert_close(c5(pi), model.grad_true(), atol=ATOL, rtol=0)
    h = model.reward[:, None] * model.score
    pred_bias = EPS * model.expect((1 / q - 1)[:, None] * h)
    torch.testing.assert_close(c5(q) - model.grad_true(), pred_bias, atol=ATOL, rtol=0)
    assert torch.linalg.norm(pred_bias) > 1e-3


# ---------------------------------------------------------------- cap-induced bias
@pytest.mark.parametrize("cap", [2.0, 10.0, 50.0])
def test_cap_bias_exact(cap):
    m = softmax_type_model([0.4, 0.35, 0.2, 0.05], [1, 2, 3, 9], [1.0, 0.0, 1.0, 1.0])
    e = enumerate_groups(m, G, K, "shortest")
    q = m.keep_prob(G, K)
    got = estimate(e, m, q, baseline="constant", cap=cap)
    pred = m.expect((torch.clamp(cap * q, max=1.0) * m.reward)[:, None] * m.score)
    torch.testing.assert_close(got, pred, atol=ATOL, rtol=0)
    if (q < 1 / cap).any():
        assert rel(got, m.grad_true()) > 1e-3
    else:
        assert rel(got, m.grad_true()) < 1e-10


# ---------------------------------------------------------------- scale factors (finding 8)
def test_scale_factors_c0_c2_rloo(model):
    g = model.grad_true()
    full = enumerate_groups(model, G, G, "full")
    torch.testing.assert_close(
        estimate(full, model, baseline="kept_mean"), (1 - 1 / G) * g, atol=ATOL, rtol=0
    )
    torch.testing.assert_close(
        estimate(full, model, baseline="weighted_loo"), g, atol=ATOL, rtol=0
    )  # RLOO
    rnd = enumerate_groups(model, G, K, "random")
    torch.testing.assert_close(
        estimate(rnd, model, baseline="kept_mean", norm=K), (1 - 1 / K) * g, atol=ATOL, rtol=0
    )
    torch.testing.assert_close(
        estimate(rnd, model, baseline="kept_mean"), (K - 1) / G * g, atol=ATOL, rtol=0
    )  # same estimator, constant denominator G
    torch.testing.assert_close(
        estimate(rnd, model, torch.full((model.M,), K / G, dtype=D), baseline="constant"),
        g,
        atol=ATOL,
        rtol=0,
    )


# ---------------------------------------------------------------- invariants & API
@pytest.mark.parametrize("kind", BASELINE_KINDS)
def test_dropped_responses_never_enter(kind):
    gen = torch.Generator().manual_seed(0)
    B = 16
    r = torch.rand(B, G, dtype=D, generator=gen)
    mask = torch.rand(B, G, generator=gen) < 0.7
    mask[:, 0] = True
    mask[:, 1] = True
    pi = torch.rand(B, G, dtype=D, generator=gen) * 0.9 + 0.1
    ext = torch.rand(B, 1, dtype=D, generator=gen)
    a = weighted_advantages(r, mask, pi, baseline=kind, external=ext, cap=10.0)
    r2 = r.clone()
    r2[~mask] = float("nan")
    r2[~mask & (torch.arange(G) % 2 == 0)] = float("inf")
    pi2 = pi.clone()
    pi2[~mask] = 0.0  # unknown / zero at dropped positions is fine
    b = weighted_advantages(r2, mask, pi2, baseline=kind, external=ext, cap=10.0)
    for field in ("weight", "baseline", "advantage", "weighted_advantage"):
        x, y = getattr(a, field), getattr(b, field)
        assert torch.all(torch.isfinite(y))
        torch.testing.assert_close(x, y)
        assert torch.all(y[~mask] == 0)


def test_positivity_and_input_errors():
    mask = torch.ones(1, 4, dtype=torch.bool)
    with pytest.raises(ValueError):
        ht_weights(torch.tensor([[0.5, 0.0, 0.5, 0.5]]), mask)
    with pytest.raises(ValueError):
        ht_weights(torch.full((1, 4), 0.5), mask, cap=0.5)
    with pytest.raises(ValueError):
        compute_baseline(torch.zeros(1, 4), mask, torch.ones(1, 4), "external")
    with pytest.raises(ValueError):
        compute_baseline(torch.zeros(1, 4), mask, torch.ones(1, 4), "mean")
    with pytest.raises(TypeError):
        weighted_advantages(torch.zeros(1, 4), mask, None)  # baseline is required


def test_loo_with_single_kept_falls_back_to_zero():
    mask = torch.tensor([[True, False, False, False]])
    r = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    b = compute_baseline(r, mask, torch.ones(1, 4), "weighted_loo")
    assert torch.all(b == 0)


def test_weighted_loo_matches_definition():
    r = torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0]], dtype=D)
    mask = torch.tensor([[True, True, True, False, True]])
    w = torch.tensor([[1.0, 2.0, 1.5, 0.0, 3.0]], dtype=D)
    b = compute_baseline(r, mask, w, "weighted_loo")
    for i in [0, 1, 2, 4]:
        others = [j for j in range(5) if j != i and mask[0, j]]
        ref = sum(w[0, j] * r[0, j] for j in others) / sum(w[0, j] for j in others)
        assert abs(b[0, i].item() - float(ref)) < 1e-14
    hb = compute_baseline(r, mask, w, "ht_loo")
    assert abs(hb[0, 0].item() - (2 * 0 + 1.5 * 1 + 3 * 0) / 4) < 1e-14


# ---------------------------------------------------------------- diagnostics
def test_weight_diagnostics():
    mask = torch.tensor([[True, True, False], [True, True, True]])
    w = torch.where(mask, torch.ones(2, 3), torch.zeros(2, 3))
    d = weight_diagnostics(w, mask)
    assert d["ess_pooled"] == pytest.approx(5.0) and d["ess_pooled_frac"] == pytest.approx(1.0)
    assert d["ess_group_mean"] == pytest.approx(2.5) and math.isnan(d["frac_capped"])
    raw = torch.tensor([[1.0, 20.0, 0.0], [1.0, 2.0, 50.0]])
    used = raw.clamp(max=10.0)
    d = weight_diagnostics(used, mask, raw_weights=raw, cap=10.0)
    assert d["frac_capped"] == pytest.approx(2 / 5) and d["w_max"] == 10.0
    assert 1.0 <= d["ess_pooled"] <= 5.0

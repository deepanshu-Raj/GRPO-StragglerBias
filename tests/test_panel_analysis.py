"""Checks of analysis/panel/analyze_panel.py on a SYNTHETIC panel with known structure."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "panel"))
from analyze_panel import analyse, exact_eq2, load_panel  # noqa: E402


def make_panel(tmp: Path, X=8, S=24, D=12, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    for i in range(X):
        L = rng.choice([50, 80, 80, 120, 200, 400], size=S)  # integer lengths with ties
        r = (rng.random(S) < np.where(L >= 200, 0.2, 0.7)).astype(float)  # long -> wrong
        base = rng.normal(size=(1, D))
        # scores correlate with length so selection matters for the gradient
        s = base + rng.normal(size=(S, D)) + 0.8 * (L[:, None] >= 200) * rng.normal(size=(1, D))
        np.save(tmp / f"sketch_{i}.npy", s.astype(np.float32))
        rows = [
            {"length": int(L[j]), "reward": float(r[j]), "finished_eos": True} for j in range(S)
        ]
        (tmp / f"responses_{i}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return tmp


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    return load_panel(make_panel(tmp_path_factory.mktemp("panel")))


@pytest.fixture(scope="module")
def results(panel):
    return analyse(panel, R=3000, seed=1, n_boot=50, r_km=150)


def test_exact_q_ht_is_unbiased(results):
    # zero bias by construction; residual is Monte Carlo error from R resampled groups
    assert results["C3* exact q, b=0.5"]["rel_bias"] < 0.09  # MC floor ~1/sqrt(R)
    assert results["C5 ε=0.2, marginal π (exact q), b=0.5"]["rel_bias"] < 0.08
    assert results["C5 ε=0.2, group-conditional, b=0.5"]["rel_bias"] < 0.08
    assert results["C0 full, b=0.5"]["rel_bias"] < 0.03


def test_known_scale_factors(results):
    gm = results["C0 full, group mean"]
    assert gm["norm_ratio"] == pytest.approx(7 / 8, abs=0.03)
    assert gm["cosine"] > 0.999
    assert results["C0 full, RLOO"]["rel_bias"] < 0.03


def test_shortest_k_is_biased_here(results):
    floor = results["C3* exact q, b=0.5"]["rel_bias"]
    assert results["C1 shortest-6, b=0.5"]["rel_bias"] > 3 * floor
    assert results["C1 shortest-6, b=0.5"]["rel_bias"] > 0.1


def test_rmse_decreases_with_n(results):
    for v in results.values():
        assert (
            v["rmse_1"] >= v["rmse_20"] >= v["rmse_150"] >= v["rmse_4800"] >= v["rel_bias"] - 1e-12
        )


def test_closed_form_eq2_matches_resampling(panel, results):
    """Eq. 2 in closed form (exact q, no resampling) agrees with the resampled C1 b=0.5 row."""
    ex = exact_eq2(panel, b=0.5, n_boot=20)
    res = results["C1 shortest-6, b=0.5"]
    assert ex["mean_q_minus_K_over_G_max"] < 1e-12  # E[q] = K/G under the empirical pmf
    assert ex["rel_bias_G_normalised"] == pytest.approx(res["rel_bias"], abs=0.05)
    assert ex["cosine_G_normalised"] == pytest.approx(res["cosine"], abs=0.03)
    assert exact_eq2(panel, b=0.0, n_boot=5)["baseline_term_rel"] == 0.0


def test_u_norm2_leave_one_out_matches_brute_force():
    from analyze_panel import u_norm2

    rng = np.random.default_rng(3)
    V, W = rng.normal(size=(9, 5)), rng.normal(size=(9, 5))
    full, loo = u_norm2(V, W)

    def brute(A, B):
        return np.mean([A[i] @ B[j] for i in range(len(A)) for j in range(len(A)) if i != j])

    assert np.isclose(full, brute(V, W))
    for x in range(9):
        keep = np.arange(9) != x
        assert np.isclose(loo[x], brute(V[keep], W[keep]))


def test_decompose_separates_shared_and_prompt_specific_parts():
    """SYNTHETIC: per-prompt gradients = small shared part + large prompt-specific part; the
    bias is fully shared and has a known per-prompt Monte Carlo noise."""
    from analyze_panel import decompose

    rng = np.random.default_rng(4)
    n, D = 128, 400
    g_mu, d_mu = np.zeros(D), np.zeros(D)
    g_mu[0], d_mu[1] = 0.3, 0.5
    T = g_mu + rng.normal(scale=0.05, size=(n, D))  # E|g_x|^2 = 0.09 + 400 * 0.0025 = 1.09
    Dv = d_mu + rng.normal(scale=0.01, size=(n, D))  # E|d_x|^2 = 0.25 + 0.04 = 0.29
    res = decompose(Dv, T, mc=np.full(n, 0.04))  # the 0.04 spread treated as MC noise
    scale = np.sqrt(1.09)
    assert abs(res["per_prompt"] - 0.5 / scale) < 0.03
    assert abs(res["common_bias"] - 0.5 / scale) < 3 * res["common_bias_jk_se"] + 0.02
    assert abs(res["common_grad"] - 0.3 / scale) < 3 * res["common_grad_jk_se"] + 0.02


def test_decompose_pure_rescaling_has_no_bias_after_rescaling():
    from analyze_panel import decompose

    rng = np.random.default_rng(5)
    T = rng.normal(size=(64, 50))
    res = decompose(-0.25 * T, T, mc=np.zeros(64), n_draws=np.full(64, 100))
    assert np.isclose(res["per_prompt"], 0.25)
    assert res["per_prompt_scale_matched"] < 1e-6 and np.isclose(res["scale"], 1 / 0.75)
    assert res["within_var"] == 0.0

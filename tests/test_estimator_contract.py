from itertools import combinations

import torch

G, K = 8, 6

# Synthetic rewards, lengths, and scalar gradient contributions
r = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float64)
lengths = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80])
g = torch.tensor([0.2, -0.4, 1.4, -0.9, 0.3, 0.7, -0.1, -0.8], dtype=torch.float64)


def test_shortest_k_changes_baseline():
    idx = torch.argsort(lengths)[:K]

    oracle_adv = r[idx] - r.mean()
    observed_adv = r[idx] - r[idx].mean()

    assert not torch.isclose(oracle_adv.sum(), torch.zeros((), dtype=oracle_adv.dtype))
    torch.testing.assert_close(
        observed_adv.sum(), torch.tensor(0.0, dtype=torch.float64)
    )


def test_random_k_oracle_estimator():
    full_adv = r - r.mean()
    target = (full_adv * g).mean()

    estimates = []
    observed_estimates = []

    for subset in combinations(range(G), K):
        idx = list(subset)

        estimates.append((full_adv[idx] * g[idx]).mean())
        observed_estimates.append(((r[idx] - r[idx].mean()) * g[idx]).mean())

    torch.testing.assert_close(
        torch.stack(estimates).mean(), target, atol=1e-12, rtol=0
    )

    # Re-estimating the baseline changes finite-sample behavior.
    assert not torch.isclose(
        torch.stack(observed_estimates).mean(),
        target,
        atol=1e-12,
        rtol=0,
    )

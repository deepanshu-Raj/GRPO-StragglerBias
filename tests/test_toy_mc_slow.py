"""Slow Monte Carlo reproduction of the SYNTHETIC continuous-toy findings (run: pytest -m slow).

Tolerances are loose on purpose: exact 1/q has infinite variance in this model
(docs/derivation.md §4), so std/sqrt(N) standard errors are not valid for uncapped rows.
Noise-free versions of the same claims are in tests/test_weights.py (exact enumeration).
"""

import pytest
import torch

from grpo_straggler_bias.synthetic import ContinuousToy, toy_condition_estimates

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def table():
    toy = ContinuousToy.default()
    g = toy.grad_true()
    gen = torch.Generator().manual_seed(123)
    acc = {}
    for _ in range(2):
        for k, v in toy_condition_estimates(toy, 250_000, 8, 6, 0.2, gen).items():
            acc.setdefault(k, []).append(v)
    return {
        k: (torch.linalg.norm(torch.cat(v).mean(0) - g) / torch.linalg.norm(g)).item()
        for k, v in acc.items()
    }


@pytest.mark.parametrize(
    "name, expected, tol",
    [
        ("C0 group-mean /G", 1 / 8, 0.01),  # finding 8: scale 1 - 1/G
        ("C2 random-6, kept-mean /K", 1 / 6, 0.01),  # finding 8: scale 1 - 1/K
        ("C0 RLOO /G", 0.0, 0.01),
        ("C1 shortest-6, kept-mean /K", 0.44, 0.02),
        ("C3* true-q HT, b=0 /G", 0.0, 0.01),  # finding 3
        ("C3* true-q, weighted LOO /G", 0.14, 0.03),  # finding 4
        ("C3 group-ECDF, weighted LOO /G", 0.38, 0.02),  # finding 5
        ("C5 true-pi, b=0 /G", 0.0, 0.01),  # finding 6
    ],
)
def test_continuous_toy_table(table, name, expected, tol):
    assert abs(table[name] - expected) < tol


def test_c5_plain_q_is_biased(table):
    assert table["C5 with plain q (WRONG), b=0 /G"] > 0.02

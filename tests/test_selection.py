"""CPU tests for training-time gradient selection; no model required."""

import pytest
import torch

from grpo_straggler_bias.selection import selection_advantages


def test_full_matches_group_centering():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]])
    lengths = torch.tensor([[1, 4, 3, 2, 5, 8, 7, 6]])
    mask, advantage, baseline = selection_advantages(r, lengths, "full", 8)
    assert mask.all()
    torch.testing.assert_close(advantage, r - r.mean(dim=1, keepdim=True))
    torch.testing.assert_close(baseline, r.mean(dim=1, keepdim=True))


def test_shortest_drops_longest_and_centers_only_kept():
    r = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]])
    lengths = torch.tensor([[20, 10, 20, 30, 40, 50, 60, 70]])
    mask, advantage, baseline = selection_advantages(r, lengths, "shortest", 6)
    assert mask.tolist() == [[True, True, True, True, True, True, False, False]]
    assert baseline.item() == 0.5
    assert advantage[0, 6:].tolist() == [0.0, 0.0]
    torch.testing.assert_close(advantage.sum(dim=1), torch.zeros(1))


def test_random_is_reproducible_and_not_length_based():
    r = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]] * 4)
    lengths = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]] * 4)
    a = selection_advantages(r, lengths, "random", 6, torch.Generator().manual_seed(42))
    b = selection_advantages(r, lengths, "random", 6, torch.Generator().manual_seed(42))
    for lhs, rhs in zip(a, b):
        torch.testing.assert_close(lhs, rhs)
    assert (a[0].sum(dim=1) == 6).all()
    assert (a[1][~a[0]] == 0).all()


def test_bad_shapes_fail():
    with pytest.raises(ValueError):
        selection_advantages(torch.ones(8), torch.ones(8), "shortest", 6)

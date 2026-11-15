import torch

from grpo_straggler_bias.estimators import (
    compute_advantages,
    select_completions,
)


def test_shortest_selection():
    lengths = torch.tensor([[40, 10, 60, 20, 80, 30, 70, 50]])
    idx = select_completions(lengths, 6, "shortest")
    assert idx.tolist() == [[1, 3, 5, 0, 7, 2]]


def test_full_selection():
    lengths = torch.arange(8).unsqueeze(0)
    idx = select_completions(lengths, 8, "full")
    assert idx.tolist() == [list(range(8))]


def test_random_selection_reproducible():
    lengths = torch.ones(2, 8)

    a = select_completions(
        lengths,
        6,
        "random",
        generator=torch.Generator().manual_seed(42),
    )
    b = select_completions(
        lengths,
        6,
        "random",
        generator=torch.Generator().manual_seed(42),
    )

    assert torch.equal(a, b)
    assert torch.all(a.sort(dim=1).values.diff(dim=1) > 0)


def test_retained_advantages_centered():
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    lengths = torch.arange(8).unsqueeze(0)

    idx = select_completions(lengths, 6, "shortest")
    adv = compute_advantages(rewards, idx, "retained")

    torch.testing.assert_close(adv.sum(), torch.tensor(0.0))


def test_full_baseline_not_centered_after_selection():
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    lengths = torch.arange(8).unsqueeze(0)

    idx = select_completions(lengths, 6, "shortest")
    adv = compute_advantages(rewards, idx, "full")

    assert adv.sum().item() == 1.0

import pytest
import torch

from grpo_straggler_bias.online_wait import fixed_baseline_advantages


def sample():
    rewards = torch.tensor([[0., 0., 1., 1., 0., 0., 1., 0.]])
    lengths = torch.tensor([[10, 20, 80, 70, 30, 40, 60, 50]])
    return rewards, lengths


def test_conditional_unbiasedness():
    r, l = sample()
    eps = 0.5

    full = fixed_baseline_advantages(
        r, l, "full", baseline=0.5
    )[1]

    short_mask = fixed_baseline_advantages(
        r, l, "shortest"
    )[0]

    no_wait = (r.double() - 0.5) * short_mask
    wait = (r.double() - 0.5) * torch.where(
        short_mask, 1.0, 1.0 / eps
    )

    expected = (1 - eps) * no_wait + eps * wait
    assert torch.allclose(expected, full)


def test_seed_determinism():
    r, l = sample()

    a = fixed_baseline_advantages(
        r, l, "occasional-full",
        generator=torch.Generator().manual_seed(8),
    )
    b = fixed_baseline_advantages(
        r, l, "occasional-full",
        generator=torch.Generator().manual_seed(8),
    )

    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_random_selection():
    r, l = sample()
    mask, adv, pi, weights, waited = fixed_baseline_advantages(
        r, l, "random",
        generator=torch.Generator().manual_seed(42),
    )

    assert mask.sum().item() == 6
    assert torch.all(adv[~mask] == 0)
    assert torch.all(weights[mask] == 1)
    assert not waited.any()


def test_invalid_inputs():
    r, l = sample()

    with pytest.raises(ValueError):
        fixed_baseline_advantages(
            r, l, "occasional-full", wait_probability=0
        )

    with pytest.raises(ValueError):
        fixed_baseline_advantages(r, l, "shortest", k=9)

    with pytest.raises(ValueError):
        fixed_baseline_advantages(r, l, "unknown")

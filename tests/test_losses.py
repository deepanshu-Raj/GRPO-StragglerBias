import torch

from grpo_straggler_bias.losses import dr_grpo_loss


def setup():
    x = torch.linspace(-1, 1, 24, dtype=torch.float64)
    x = x.reshape(8, 3).clone().requires_grad_(True)
    old = x.detach().clone()
    adv = torch.tensor(
        [1.0, -1.0, 0.5, -0.5, 0.8, -0.8, 0.2, -0.2],
        dtype=torch.float64,
    )
    mask = torch.ones_like(x)
    return x, old, adv, mask


def test_matches_reference_formula():
    x, old, adv, mask = setup()

    actual = dr_grpo_loss(x, old, adv, mask, 3)

    ratio = torch.exp(x - old)
    reference = -torch.minimum(
        ratio * adv[:, None],
        ratio.clamp(0.8, 1.2) * adv[:, None],
    ).mul(mask).sum() / (8 * 3)

    torch.testing.assert_close(actual, reference)


def test_selection_equals_masking():
    x, old, adv, mask = setup()
    idx = torch.arange(6)

    selected = dr_grpo_loss(
        x[idx],
        old[idx],
        adv[idx],
        mask[idx],
        3,
        normalization_rows=8,
    )

    retained_mask = mask.clone()
    retained_mask[6:] = 0

    masked = dr_grpo_loss(
        x,
        old,
        adv,
        retained_mask,
        3,
        normalization_rows=8,
    )

    g_selected = torch.autograd.grad(selected, x, retain_graph=True)[0]
    g_masked = torch.autograd.grad(masked, x)[0]

    torch.testing.assert_close(g_selected, g_masked)
    assert torch.count_nonzero(g_selected[6:]) == 0


def test_denominator_scales_gradient():
    x, old, adv, mask = setup()

    loss_k = dr_grpo_loss(
        x[:6],
        old[:6],
        adv[:6],
        mask[:6],
        3,
        normalization_rows=6,
    )

    loss_g = dr_grpo_loss(
        x[:6],
        old[:6],
        adv[:6],
        mask[:6],
        3,
        normalization_rows=8,
    )

    grad_k = torch.autograd.grad(loss_k, x, retain_graph=True)[0]
    grad_g = torch.autograd.grad(loss_g, x)[0]

    torch.testing.assert_close(grad_k * (6 / 8), grad_g)

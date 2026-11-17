"""Importance-weight diagnostics (callable from evaluation/logging).  [Aniket's workstream]

Spec
----
``weight_diagnostics(weights, mask, *, raw_weights=None, cap=None) -> dict[str, float]``
    weights      [B, G]  weights actually used (after any cap), 0 at dropped positions
    mask         [B, G]  bool, kept responses
    raw_weights  [B, G]  optional uncapped 1/pi, used for ``frac_capped``
    cap          float   optional cap, used for ``frac_capped`` when raw_weights is None
Returns plain Python floats:
    n_kept, frac_kept, w_mean, w_max, w_p50, w_p90, w_p99 (over kept responses),
    ess_pooled = (sum w)^2 / sum w^2 over all kept, ess_pooled_frac = ess_pooled / n_kept,
    ess_group_mean = mean over prompts of the per-group ESS, ess_group_min,
    frac_capped = fraction of kept responses whose raw weight exceeds the cap (nan if unknown).
Invariants: ESS in [1, n_kept]; ESS = n_kept iff all kept weights are equal.

Caveat: under shortest-K with continuous, unbounded lengths, exact 1/q has infinite variance
(docs/derivation.md §4), so w_max, p99 and ESS of *uncapped* weights do not converge as the
number of steps grows; report them per step, not as population quantities.
"""

from __future__ import annotations

import torch

from .keep_prob import DTYPE

Tensor = torch.Tensor


def _ess(w: Tensor, dim: int | None = None) -> Tensor:
    s1 = w.sum() if dim is None else w.sum(dim)
    s2 = (w**2).sum() if dim is None else (w**2).sum(dim)
    return torch.where(
        s2 > 0, s1**2 / torch.where(s2 > 0, s2, torch.ones_like(s2)), torch.zeros_like(s2)
    )


def weight_diagnostics(
    weights: Tensor,
    mask: Tensor,
    *,
    raw_weights: Tensor | None = None,
    cap: float | None = None,
) -> dict[str, float]:
    w = torch.as_tensor(weights, dtype=DTYPE)
    m = torch.as_tensor(mask, dtype=torch.bool)
    if w.ndim != 2 or w.shape != m.shape:
        raise ValueError("weights and mask must both have shape [B, G]")
    wk = w[m]
    n = int(m.sum())
    nan = float("nan")
    if n == 0:
        return {
            k: nan
            for k in (
                "w_mean",
                "w_max",
                "w_p50",
                "w_p90",
                "w_p99",
                "ess_pooled",
                "ess_pooled_frac",
                "ess_group_mean",
                "ess_group_min",
                "frac_capped",
            )
        } | {"n_kept": 0.0, "frac_kept": 0.0}
    qs = torch.quantile(wk, torch.tensor([0.5, 0.9, 0.99], dtype=DTYPE))
    ess_pooled = float(_ess(wk))
    ess_g = _ess(torch.where(m, w, torch.zeros_like(w)), dim=1)
    has = m.any(1)
    if raw_weights is not None:
        rw = torch.as_tensor(raw_weights, dtype=DTYPE)[m]
        frac_capped = float((rw > cap).to(DTYPE).mean()) if cap is not None else nan
    elif cap is not None:
        frac_capped = float((wk >= cap).to(DTYPE).mean())
    else:
        frac_capped = nan
    return {
        "n_kept": float(n),
        "frac_kept": n / m.numel(),
        "w_mean": float(wk.mean()),
        "w_max": float(wk.max()),
        "w_p50": float(qs[0]),
        "w_p90": float(qs[1]),
        "w_p99": float(qs[2]),
        "ess_pooled": ess_pooled,
        "ess_pooled_frac": ess_pooled / n,
        "ess_group_mean": float(ess_g[has].mean()),
        "ess_group_min": float(ess_g[has].min()),
        "frac_capped": frac_capped,
    }

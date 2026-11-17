"""SYNTHETIC calibration study of estimated keep probabilities.  [Aniket's workstream]

Spec
----
Simulates training-like steps (B prompts x G responses, a fresh prompt each time) from a
length family with KNOWN per-prompt F_x, runs each q-estimator online, and compares q_hat
with the true q = Eq.(1)(F_x(L)).

Families (all with per-prompt scale c_x ~ LogNormal(log 300, 0.5)):
  "scale"          log L = log c_x + 0.6 z                 (normalisation assumption holds)
  "shape_sigma"    log L = log c_x + s_x z, s_x ~ U(0.2, 1.2)          (shape varies)
  "shape_mixture"  log L = log c_x + 0.4 z + log(4) * Bern(w_x), w_x ~ U(0, 0.6)
                   (per-prompt long mode, e.g. occasional rambling)
Estimators:
  "c4_km"              PooledLengthEstimator(censored=True)  (C4 as specified)
  "pooled_uncensored"  PooledLengthEstimator(censored=False) (C3 candidate)
  "group_ecdf"         group_ecdf_keep_prob                  (C3 candidate, finding 5)
  "c4_km_oracle_scale" C4 KM but normalised by the true c_x (diagnostic only)
  "oracle"             true q (reference; isolates cap bias)
Metrics (evaluation steps after a warm-up of ``window`` steps), over kept responses:
  mae         mean |q_hat - q|
  ratio_u{a,b}  E[1{kept} w | u in bin] where u = F_x(L) and w = min(1/q_hat, cap); should be
              1 for HT (bias of the weights as a function of the response's own quantile)
  bias_tail   relative bias of (1/G) sum_kept w h with h = 1{u > 0.75} (true mean 0.25)
  bias_mean_u relative bias of the same with h = u (true mean 0.5)
"""

from __future__ import annotations

import math

import torch

from .censored import PooledLengthEstimator
from .keep_prob import DTYPE, binom_keep_prob, group_ecdf_keep_prob, shortest_k_mask

Tensor = torch.Tensor
FAMILIES = ("scale", "shape_sigma", "shape_mixture")
ESTIMATORS = ("oracle", "c4_km", "c4_km_oracle_scale", "pooled_uncensored", "group_ecdf")
U_BINS = ((0.0, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.0))


def _phi(x: Tensor) -> Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def sample_step(family: str, B: int, G: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """Returns lengths [B, G], true u = F_x(L) [B, G], true scale c_x [B]."""
    logc = math.log(300) + 0.5 * torch.randn(B, 1, dtype=DTYPE, generator=gen)
    z = torch.randn(B, G, dtype=DTYPE, generator=gen)
    if family == "scale":
        s = torch.full((B, 1), 0.6, dtype=DTYPE)
        x = s * z
        u = _phi(z)
    elif family == "shape_sigma":
        s = 0.2 + torch.rand(B, 1, dtype=DTYPE, generator=gen)
        x = s * z
        u = _phi(z)
    elif family == "shape_mixture":
        s, shift = 0.4, math.log(4)
        w = 0.6 * torch.rand(B, 1, dtype=DTYPE, generator=gen)
        long = torch.rand(B, G, dtype=DTYPE, generator=gen) < w
        x = s * z + shift * long
        u = (1 - w) * _phi(x / s) + w * _phi((x - shift) / s)
    else:
        raise ValueError(family)
    return torch.exp(logc + x), u, torch.exp(logc).reshape(-1)


def run_calibration(
    family: str,
    *,
    G: int = 8,
    K: int = 6,
    B: int = 64,
    window: int = 20,
    eval_steps: int = 60,
    cap: float | None = 10.0,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    gen = torch.Generator().manual_seed(seed)
    ests = {
        "c4_km": PooledLengthEstimator(G, K, censored=True, window=window),
        "c4_km_oracle_scale": PooledLengthEstimator(G, K, censored=True, window=window),
        "pooled_uncensored": PooledLengthEstimator(G, K, censored=False, window=window),
    }
    acc: dict[str, dict[str, list[Tensor]]] = {e: {} for e in ESTIMATORS}
    for step in range(window + eval_steps):
        L, u, c = sample_step(family, B, G, gen)
        m = shortest_k_mask(L, K, gen)
        q_true = binom_keep_prob(u, G, K)
        q_hat = {
            "oracle": q_true,
            "c4_km": ests["c4_km"].step(L, m),
            "c4_km_oracle_scale": ests["c4_km_oracle_scale"].step(L, m, scale=c),
            "pooled_uncensored": ests["pooled_uncensored"].step(L, m),
            "group_ecdf": group_ecdf_keep_prob(L, K),
        }
        if step < window:
            continue
        for name, qh in q_hat.items():
            qh_k = torch.where(m, qh, torch.ones_like(qh))
            w = torch.where(m, 1.0 / qh_k.clamp(min=1e-300), torch.zeros_like(qh))
            if cap is not None:
                w = w.clamp(max=cap)
            a = acc[name]
            a.setdefault("abs_err", []).append((qh - q_true)[m].abs())
            a.setdefault("est_tail", []).append((w * (u > 0.75)).sum(1) / G)
            a.setdefault("est_u", []).append((w * u).sum(1) / G)
            for lo, hi in U_BINS:
                sel = (u >= lo) & (u < hi)
                a.setdefault(f"ratio_{lo}_{hi}", []).append(w[sel])
    out: dict[str, dict[str, float]] = {}
    for name, a in acc.items():
        res = {
            "mae": torch.cat(a["abs_err"]).mean().item(),
            "bias_tail": torch.cat(a["est_tail"]).mean().item() / 0.25 - 1,
            "bias_mean_u": torch.cat(a["est_u"]).mean().item() / 0.5 - 1,
        }
        for lo, hi in U_BINS:
            res[f"ratio_u{lo}-{hi}"] = torch.cat(a[f"ratio_{lo}_{hi}"]).mean().item()
        out[name] = res
    return out

"""Censored length estimation for estimated keep probabilities (C4; C3 candidate).

[Aniket's workstream]

Spec
----
C4, as in the proposal (§2.3): each prompt is seen ~once, so F_x cannot be estimated per
prompt. Instead, per group:
  1. normalise lengths by the group's ceil(K/2)-th shortest length c (always observed);
  2. kept responses are events at L_i / c; dropped responses are right-censored at
     L_(K) / c (the K-th shortest, i.e. the longest kept length); dropped lengths are NEVER
     read;
  3. pool a Kaplan-Meier estimate over the last ``window`` (=20) steps;
  4. plug F_hat(L_i / c) into the tie-aware q (keep_prob.tie_keep_prob), using the KM jump at
     L_i / c as p_eq.
Uncensored pooled variant (candidate C3 definition): same normalisation and pooling but all G
lengths are events (C3 is allowed to see dropped lengths). Pooled ECDF == KM with no censoring.

Why censoring at the K-th shortest is right (raw units, one prompt): response i is kept iff
L_i < T_i := K-th shortest of the OTHER G-1 lengths (up to ties). T_i is independent of L_i,
and for a dropped i, T_i equals the group's K-th shortest. So within a prompt this is
independent right-censoring and KM is consistent. Normalisation by a group statistic and
pooling across prompts with different F_x are where exactness is lost (see calibration study
in analysis/toy/FINDINGS_SYNTHETIC.md).

API (torch; lengths/mask [B, G]):
    kaplan_meier(times [N], events [N] bool) -> StepCDF   (events before censorings at ties)
    StepCDF.at(x) -> (F(x-), F(x))
    group_scale(lengths, mask, K) -> c [B]
    normalize_group(lengths, mask, K, scale=None) -> (times [B,G], events [B,G])
    PooledLengthEstimator(G, K, censored=..., window=20, include_current=False)
        .update(lengths, mask, scale=None) / .fit() / .keep_prob(...) / .step(...)
    c3_keep_prob(lengths, mask, K, f_source=..., ...) -> q [B, G]

``scale`` (optional [B]) replaces the group normaliser with a known per-prompt scale; it is a
TEST/ANALYSIS hook to separate normalisation error from KM error, not part of C4.

Invariants (tests/test_censored.py): KM without censoring == 1 - ECDF exactly; KM matches a
known survival function under independent censoring; C4 outputs at kept positions do not
depend on dropped lengths; the buffer holds at most ``window`` steps.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

from .keep_prob import DTYPE, group_ecdf_keep_prob, tie_keep_prob

Tensor = torch.Tensor


@dataclass(frozen=True)
class StepCDF:
    """Right-continuous step CDF with jumps at sorted ``times`` (F values in ``cdf``)."""

    times: Tensor  # [J] strictly increasing
    cdf: Tensor  # [J] non-decreasing, F(times[j])

    def at(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return (F(x-), F(x)) elementwise."""
        x = torch.as_tensor(x, dtype=DTYPE)
        if self.times.numel() == 0:
            z = torch.zeros_like(x)
            return z, z
        flat = x.reshape(-1).contiguous()
        i_right = torch.searchsorted(self.times, flat, right=True)
        i_left = torch.searchsorted(self.times, flat, right=False)
        pad = torch.cat([torch.zeros(1, dtype=DTYPE), self.cdf])
        return pad[i_left].reshape(x.shape), pad[i_right].reshape(x.shape)


def kaplan_meier(times: Tensor, events: Tensor) -> StepCDF:
    """Kaplan-Meier estimate of F = 1 - S from right-censored data.

    At a tied time, events are counted before censorings (censored units are at risk at their
    censoring time). The estimate is defined only up to the largest observation; beyond the
    last event F_hat stays at its last value (< 1 if the largest observation is censored).
    """
    t = torch.as_tensor(times, dtype=DTYPE).reshape(-1)
    e = torch.as_tensor(events, dtype=torch.bool).reshape(-1)
    if t.shape != e.shape:
        raise ValueError("times and events must have the same number of elements")
    if t.numel() == 0:
        return StepCDF(torch.zeros(0, dtype=DTYPE), torch.zeros(0, dtype=DTYPE))
    if not torch.all(torch.isfinite(t)):
        raise ValueError("times must be finite")
    uniq, inv = torch.unique(t, sorted=True, return_inverse=True)
    n_tot = torch.zeros(uniq.numel(), dtype=DTYPE).scatter_add_(0, inv, torch.ones_like(t))
    d = torch.zeros(uniq.numel(), dtype=DTYPE).scatter_add_(0, inv, e.to(DTYPE))
    at_risk = torch.flip(torch.cumsum(torch.flip(n_tot, [0]), 0), [0])
    surv = torch.cumprod(1.0 - d / at_risk, 0)
    keep = d > 0
    return StepCDF(uniq[keep], (1.0 - surv[keep]).clamp(0.0, 1.0))


def _sorted_kept(lengths: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    L = torch.as_tensor(lengths, dtype=DTYPE)
    m = torch.as_tensor(mask, dtype=torch.bool)
    if L.ndim != 2 or L.shape != m.shape:
        raise ValueError("lengths and mask must have shape [B, G]")
    kept_sorted = torch.where(m, L, torch.full_like(L, math.inf)).sort(1).values
    return kept_sorted, m.sum(1)


def group_scale(lengths: Tensor, mask: Tensor, K: int) -> Tensor:
    """ceil(K/2)-th shortest KEPT length per group ([B]); uses kept lengths only."""
    kept_sorted, n_kept = _sorted_kept(lengths, mask)
    r = math.ceil(K / 2)
    if torch.any(n_kept < r):
        raise ValueError(f"every group needs at least ceil(K/2)={r} kept responses")
    c = kept_sorted[:, r - 1]
    if torch.any(~(c > 0)):
        raise ValueError("normaliser must be positive")
    return c


def normalize_group(
    lengths: Tensor, mask: Tensor, K: int, scale: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """C4 step 1-2: (times, events) [B, G]. Kept -> event at L/c; dropped -> censored at
    L_(K)/c where L_(K) is the longest kept length. Dropped lengths are never read."""
    kept_sorted, n_kept = _sorted_kept(lengths, mask)
    m = torch.as_tensor(mask, dtype=torch.bool)
    c = group_scale(lengths, mask, K) if scale is None else torch.as_tensor(scale, dtype=DTYPE)
    c = c.reshape(-1, 1)
    l_max_kept = kept_sorted.gather(1, (n_kept - 1).clamp(min=0).reshape(-1, 1))
    L = torch.as_tensor(lengths, dtype=DTYPE)
    times = torch.where(m, L, l_max_kept.expand_as(L)) / c
    return times, m.clone()


class PooledLengthEstimator:
    """Pooled (normalised) length distribution over the last ``window`` steps.

    censored=True  -> C4: Kaplan-Meier with dropped responses censored at the K-th shortest.
    censored=False -> uncensored pooled ECDF of all G normalised lengths (C3 candidate; needs
                      dropped lengths, which C3 is allowed to use).
    include_current: whether the current step's own data enter the estimate used for its
                     weights (default False). When the buffer is empty (first step) the current
                     step is used regardless; ``last_used_current`` records this.
    """

    def __init__(
        self,
        G: int,
        K: int,
        *,
        censored: bool,
        window: int = 20,
        include_current: bool = False,
    ) -> None:
        if not 1 <= K <= G or window < 1:
            raise ValueError("need 1 <= K <= G and window >= 1")
        self.G, self.K, self.censored = G, K, censored
        self.window, self.include_current = window, include_current
        self._buf: deque[tuple[Tensor, Tensor]] = deque(maxlen=window)
        self.last_used_current = False

    def __len__(self) -> int:
        return len(self._buf)

    def _obs(self, lengths: Tensor, mask: Tensor, scale: Tensor | None) -> tuple[Tensor, Tensor]:
        m = torch.as_tensor(mask, dtype=torch.bool)
        if self.censored:
            t, e = normalize_group(lengths, m, self.K, scale)
        else:
            c = group_scale(lengths, m, self.K) if scale is None else torch.as_tensor(scale)
            t = torch.as_tensor(lengths, dtype=DTYPE) / c.to(DTYPE).reshape(-1, 1)
            e = torch.ones_like(m)
        return t.reshape(-1), e.reshape(-1)

    def update(self, lengths: Tensor, mask: Tensor, scale: Tensor | None = None) -> None:
        self._buf.append(self._obs(lengths, mask, scale))

    def fit(self, extra: tuple[Tensor, Tensor] | None = None) -> StepCDF:
        parts = list(self._buf) + ([extra] if extra is not None else [])
        if not parts:
            raise ValueError("no data: call update() first")
        t = torch.cat([p[0] for p in parts])
        e = torch.cat([p[1] for p in parts])
        return kaplan_meier(t, e)

    def keep_prob(
        self, lengths: Tensor, mask: Tensor, cdf: StepCDF, scale: Tensor | None = None
    ) -> Tensor:
        """q_hat [B, G] from a fitted CDF. For C4, entries at dropped positions are NaN
        (their lengths are unknown to a real system); for the uncensored variant all are set."""
        m = torch.as_tensor(mask, dtype=torch.bool)
        L = torch.as_tensor(lengths, dtype=DTYPE)
        c = group_scale(L, m, self.K) if scale is None else torch.as_tensor(scale, dtype=DTYPE)
        use = m if self.censored else torch.ones_like(m)
        x = torch.where(use, L, torch.ones_like(L)) / c.reshape(-1, 1)
        x = torch.where(use, x, torch.ones_like(x))
        f_left, f_right = cdf.at(x)
        q = tie_keep_prob(f_left, f_right - f_left, self.G, self.K)
        return torch.where(use, q, torch.full_like(q, math.nan))

    def step(self, lengths: Tensor, mask: Tensor, scale: Tensor | None = None) -> Tensor:
        """q_hat for this step's groups, then add this step to the buffer."""
        cur = self._obs(lengths, mask, scale)
        self.last_used_current = self.include_current or len(self._buf) == 0
        cdf = self.fit(cur if self.last_used_current else None)
        q = self.keep_prob(lengths, mask, cdf, scale)
        self._buf.append(cur)
        return q


FSource = Literal["group_ecdf", "pooled_uncensored", "oracle"]


def c3_keep_prob(
    lengths: Tensor,
    mask: Tensor,
    K: int,
    *,
    f_source: FSource,
    pooled: PooledLengthEstimator | None = None,
    oracle_cdf: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
) -> Tensor:
    """C3 keep probability with an explicit F definition (OPEN TEAM DECISION, no default).

    f_source="group_ecdf":        F from the group's own other G-1 lengths (finding 5: fixed
                                  rank weights, removes little bias).
    f_source="pooled_uncensored": ``pooled`` (censored=False) estimator over recent steps.
    f_source="oracle":            ``oracle_cdf(lengths) -> (F(L-), F(L))`` for the prompt's
                                  true F (synthetic studies only).
    """
    L = torch.as_tensor(lengths)
    if f_source == "group_ecdf":
        return group_ecdf_keep_prob(L, K)
    if f_source == "pooled_uncensored":
        if pooled is None or pooled.censored:
            raise ValueError("pooled_uncensored needs PooledLengthEstimator(censored=False)")
        return pooled.step(L, mask)
    if f_source == "oracle":
        if oracle_cdf is None:
            raise ValueError("oracle needs oracle_cdf")
        f_left, f_right = oracle_cdf(L)
        return tie_keep_prob(f_left, torch.as_tensor(f_right) - f_left, L.shape[1], K)
    raise ValueError(f"unknown f_source {f_source!r}")

"""Regenerate the SYNTHETIC findings table -> analysis/toy/FINDINGS_SYNTHETIC.md.

[Aniket's workstream]  Everything here is synthetic (toy policies, known F). Nothing is a
GSM8K or training result. Runtime: about 2-3 minutes on a laptop CPU.

    .venv/bin/python analysis/toy/run_findings.py [--groups 2000000] [--out PATH]

Sections:
  1. Exact enumeration (discrete type model, ties, finite variance): bias and exact variance.
  2. Continuous toy Monte Carlo (same model as toy_bias_check.py) via the library.
  3. Infinite variance of exact 1/q: sample variance vs N.
  4. Mechanism of the LOO bias: -Cov(b_{-i}, g(T)) vs Monte Carlo bias.
  5. Calibration of estimated q (C4 KM, C3 candidates) vs known F.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import torch

from grpo_straggler_bias.keep_prob import (
    DTYPE,
    binom_keep_prob,
    eps_wait_incl_prob,
    group_ecdf_keep_prob,
)
from grpo_straggler_bias.synthetic import (
    ContinuousToy,
    enumerate_groups,
    softmax_type_model,
    toy_condition_estimates,
)
from grpo_straggler_bias.synthetic_calibration import FAMILIES, run_calibration
from grpo_straggler_bias.weights import gradient_estimate, weighted_advantages

G, K, EPS, CAP = 8, 6, 0.2, 10.0


def rel_bias(m: torch.Tensor, g: torch.Tensor) -> float:
    return (torch.linalg.norm(m - g) / torch.linalg.norm(g)).item()


def cosine(m: torch.Tensor, g: torch.Tensor) -> float:
    return (m @ g / torch.linalg.norm(m) / torch.linalg.norm(g)).item()


# ------------------------------------------------------------------------------ 1. exact
def exact_section() -> tuple[list[str], dict[str, dict[str, float]]]:
    # 5 types; a rare very-long CORRECT type makes the cap bind and keeps b=0 honest.
    model = softmax_type_model(
        p=[0.30, 0.20, 0.15, 0.30, 0.05],
        length=[2, 3, 1, 7, 12],
        reward=[1.0, 1.0, 0.0, 0.0, 1.0],
    )
    g = model.grad_true()
    q = model.keep_prob(G, K)
    pi5 = eps_wait_incl_prob(q, EPS)
    E = {
        "short": enumerate_groups(model, G, K, "shortest"),
        "full": enumerate_groups(model, G, G, "full"),
        "random": enumerate_groups(model, G, K, "random"),
    }

    def moments(enum_name, per_type_pi, baseline, norm=G, cap=None, constant=0.0, grp=False):
        e = E[enum_name]
        r, s = e.gather(model.reward), e.gather(model.score)
        if grp:
            pi = group_ecdf_keep_prob(e.gather(model.length), K)
        else:
            pi = None if per_type_pi is None else e.gather(per_type_pi)
        out = weighted_advantages(r, e.mask, pi, baseline=baseline, cap=cap, constant=constant)
        v = gradient_estimate(out.weighted_advantage, s, norm)
        return e.expect(v), e.expect((v**2).sum(-1))

    def c5(per_type_pi, baseline, constant=0.0):
        m_f, s_f = moments("full", per_type_pi, baseline, constant=constant)
        m_s, s_s = moments("short", per_type_pi, baseline, constant=constant)
        return EPS * m_f + (1 - EPS) * m_s, EPS * s_f + (1 - EPS) * s_s

    def c5_conditional(constant):
        # Group-conditional eps-wait (as in online_wait.py): when the step waits, the realized
        # dropped responses are kept with weight 1/eps; otherwise plain shortest-K. No q needed.
        e = E["short"]
        r, s = e.gather(model.reward), e.gather(model.score)
        pi_c = torch.where(e.mask, torch.ones_like(r), torch.full_like(r, EPS))
        all_kept = torch.ones_like(e.mask)
        kw = {"baseline": "constant", "constant": constant}
        v_w = gradient_estimate(
            weighted_advantages(r, all_kept, pi_c, **kw).weighted_advantage, s, G
        )
        v_n = gradient_estimate(weighted_advantages(r, e.mask, None, **kw).weighted_advantage, s, G)
        m = EPS * e.expect(v_w) + (1 - EPS) * e.expect(v_n)
        m2 = EPS * e.expect((v_w**2).sum(-1)) + (1 - EPS) * e.expect((v_n**2).sum(-1))
        return m, m2

    rows = {
        "C0 group-mean /G": moments("full", None, "kept_mean"),
        "C0 RLOO /G": moments("full", None, "weighted_loo"),
        "C1 shortest-6, kept-mean /K": moments("short", None, "kept_mean", norm=K),
        "C1 shortest-6, kept-mean /G": moments("short", None, "kept_mean"),
        "C2 random-6, kept-mean /K": moments("random", None, "kept_mean", norm=K),
        "C3* exact-q HT, b=0 /G": moments("short", q, "constant"),
        "C3* exact-q HT, b=0.5 /G": moments("short", q, "constant", constant=0.5),
        "C3* exact-q, weighted LOO /G": moments("short", q, "weighted_loo"),
        "C3* exact-q, HT-LOO /G": moments("short", q, "ht_loo"),
        "C3 group-ECDF, weighted LOO /G": moments("short", None, "weighted_loo", grp=True),
        "C3 group-ECDF, b=0 /G": moments("short", None, "constant", grp=True),
        "C4-exact-q cap 10, b=0 /G": moments("short", q, "constant", cap=CAP),
        "C4-exact-q cap 10, weighted LOO /G": moments("short", q, "weighted_loo", cap=CAP),
        "C5 exact-pi, b=0 /G": c5(pi5, "constant"),
        "C5 exact-pi, weighted LOO /G": c5(pi5, "weighted_loo"),
        "C5 exact-pi, HT-LOO /G": c5(pi5, "ht_loo"),
        "C5 with plain q (WRONG), b=0 /G": c5(q, "constant"),
        "C5 exact-pi, b=0.5 /G": c5(pi5, "constant", constant=0.5),
        "C5 group-conditional (online_wait), b=0.5 /G": c5_conditional(0.5),
    }

    gg = (g @ g).item()
    out = [
        "## 1. Exact enumeration (discrete SYNTHETIC model; no Monte Carlo noise)",
        "",
        "Types (p, length, reward): (.30, 2, 1), (.20, 3, 1), (.15, 1, 0), (.30, 7, 0), "
        "(.05, 12, 1). Softmax scores s = e_k - p. Exact tie-aware q per type: "
        + ", ".join(f"{v:.4f}" for v in q.tolist())
        + f". G={G}, K={K}, eps={EPS}, cap={CAP:g}. Expectations are sums over all "
        f"{E['short'].prob.numel()} distinguishable shortest-K outcomes.",
        "",
        "| condition | rel. bias  \\|E[est]-g\\|/\\|g\\| | cosine | exact tr(Var)/\\|g\\|^2 |",
        "|---|---:|---:|---:|",
    ]
    data: dict[str, dict[str, float]] = {}
    for name, (m, m2) in rows.items():
        var = (m2 - (m**2).sum()).item() / gg
        data[name] = {"rel_bias": rel_bias(m, g), "cosine": cosine(m, g), "var": var}
        out.append(f"| {name} | {rel_bias(m, g):.4f} | {cosine(m, g):.5f} | {var:.2f} |")
    out += [
        "",
        "The two C5 rows with b=0.5 compare the proposal's marginal weighting (1/pi with "
        "pi = eps + (1-eps) q, needs q) with the group-conditional weighting used in "
        "`online_wait.py` (weight 1/eps on the realized dropped responses of a waited step, no q "
        "needed). Both are exactly unbiased with a constant baseline; see derivation.md §7.",
        "",
    ]
    return out, data


def eps_wait_variance_section() -> tuple[list[str], dict[str, dict[str, float]]]:
    """Exact variance of the two unbiased eps-wait estimators (b = 0.5) across eps."""
    model = softmax_type_model(
        p=[0.30, 0.20, 0.15, 0.30, 0.05], length=[2, 3, 1, 7, 12], reward=[1.0, 1.0, 0.0, 0.0, 1.0]
    )
    g = model.grad_true()
    gg = (g @ g).item()
    q = model.keep_prob(G, K)
    short = enumerate_groups(model, G, K, "shortest")
    full = enumerate_groups(model, G, G, "full")
    kw = {"baseline": "constant", "constant": 0.5}

    def est(e, mask, pi):
        r, s = e.gather(model.reward), e.gather(model.score)
        return gradient_estimate(weighted_advantages(r, mask, pi, **kw).weighted_advantage, s, G)

    def mix(eps, v_wait, e_wait, v_no, e_no):
        m = eps * e_wait.expect(v_wait) + (1 - eps) * e_no.expect(v_no)
        m2 = eps * e_wait.expect((v_wait**2).sum(-1)) + (1 - eps) * e_no.expect((v_no**2).sum(-1))
        return rel_bias(m, g), (m2 - (m**2).sum()).item() / gg

    r_s = short.gather(model.reward)
    v_full = est(full, full.mask, None)
    data: dict[str, dict[str, float]] = {}
    out = [
        "### 1b. eps-wait: exact variance of the two unbiased weightings (b = 0.5)",
        "",
        f"Same 5-type model. Full-group (C0, b=0.5) exact tr(Var)/\\|g\\|^2 = "
        f"{full.variance_trace(v_full).item() / gg:.3f}.",
        "",
        "| eps | marginal pi: rel. bias | marginal pi: tr(Var)/\\|g\\|^2 "
        "| group-conditional: rel. bias | group-conditional: tr(Var)/\\|g\\|^2 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for eps in (0.2, 0.5, 0.8):
        pi = eps_wait_incl_prob(q, eps)
        b_m, v_m = mix(
            eps,
            est(full, full.mask, full.gather(pi)),
            full,
            est(short, short.mask, short.gather(pi)),
            short,
        )
        pi_c = torch.where(short.mask, torch.ones_like(r_s), torch.full_like(r_s, eps))
        b_c, v_c = mix(
            eps,
            est(short, torch.ones_like(short.mask), pi_c),
            short,
            est(short, short.mask, None),
            short,
        )
        data[f"{eps:g}"] = {
            "marginal_var": v_m,
            "conditional_var": v_c,
            "marginal_bias": b_m,
            "conditional_bias": b_c,
        }
        out.append(f"| {eps:g} | {b_m:.1e} | {v_m:.3f} | {b_c:.1e} | {v_c:.3f} |")
    out.append("")
    return out, data


# ------------------------------------------------------------------------------ 2. MC toy
def mc_section(n_groups: int, chunk: int, seed: int) -> tuple[list[str], dict[str, torch.Tensor]]:
    toy = ContinuousToy.default()
    g = toy.grad_true()
    gen = torch.Generator().manual_seed(seed)
    acc: dict[str, list[torch.Tensor]] = {}
    for _ in range(max(1, n_groups // chunk)):
        for k, v in toy_condition_estimates(toy, chunk, G, K, EPS, gen).items():
            acc.setdefault(k, []).append(v)
    est = {k: torch.cat(v) for k, v in acc.items()}
    n = next(iter(est.values())).shape[0]
    out = [
        f"## 2. Continuous toy, Monte Carlo ({n:,} groups, seed {seed})",
        "",
        "Same model as `toy_bias_check.py` (types p=(.30,.25,.15,.30), r=(1,1,0,0), lognormal "
        "lengths with medians 150/300/120/700, sigma=.35), computed with the library "
        "(`weighted_advantages`). `C3*` = exact (oracle) q. The C5 coin is per simulated group.",
        "",
        "**Caveat:** in this model exact 1/q has infinite variance (Section 3), so for uncapped "
        "HT/LOO rows the sample variance (and any std/sqrt(N) standard error) is not a "
        "population quantity; it grows with N. The bias column still converges (finite mean), "
        "but slowly.",
        "",
        "| condition | rel. bias | cosine | sample tr(Var)/\\|g\\|^2 (N-dependent if uncapped) |",
        "|---|---:|---:|---:|",
    ]
    gg = (g @ g).item()
    for name, v in est.items():
        m = v.mean(0)
        out.append(
            f"| {name} | {rel_bias(m, g):.4f} | {cosine(m, g):.5f} | "
            f"{v.var(0).sum().item() / gg:.2f} |"
        )
    out.append("")
    return out, est


# ------------------------------------------------------------------------------ 3. variance
def variance_section(est: dict[str, torch.Tensor]) -> list[str]:
    toy = ContinuousToy.default()
    g = toy.grad_true()
    gg = (g @ g).item()
    names = ["C3* true-q HT, b=0.5 /G", "C3* true-q, weighted LOO /G", "C4-oracle-q cap 10, b=0 /G"]
    n_tot = est[names[0]].shape[0]
    ns = [n for n in (10_000, 100_000, 1_000_000, 10_000_000) if n <= n_tot]
    out = [
        "## 3. Infinite variance of exact HT weights",
        "",
        "For continuous lengths with unbounded support and K = G-2, q(L) ~ C(G-1,2)(1-F(L))^2 "
        "as F -> 1, so E[1/q] = infinity and P(w > t | kept) ~ t^(-3/2): finite mean, infinite "
        "variance (docs/derivation.md §4). Sample variance on growing prefixes of Section 2:",
        "",
        "| condition | " + " | ".join(f"N={n:,}" for n in ns) + " |",
        "|---|" + "---:|" * len(ns),
    ]
    for name in names:
        v = est[name]
        cells = [f"{v[:n].var(0).sum().item() / gg:.2f}" for n in ns]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", "Capped weights (C4) have bounded variance; the uncapped rows drift upward.", ""]
    return out


# ------------------------------------------------------------------------------ 4. mechanism
def mechanism_section(est: dict[str, torch.Tensor], n: int, seed: int) -> list[str]:
    """LOO bias = -E[b_{-i} g(T)] = -Cov(b_{-i}, g(T)), T = K-th shortest of the other G-1."""
    toy = ContinuousToy.default()
    gvec = toy.grad_true()
    gen = torch.Generator().manual_seed(seed)
    k, L, r = toy.sample(n, G - 1, gen)  # the "others" of a tagged response i
    Ls, order = L.sort(1)
    rs = r.gather(1, order)
    T = Ls[:, K - 1]
    w = 1.0 / binom_keep_prob(toy.cdf(Ls[:, : K - 1]), G, K)
    rr = rs[:, : K - 1]
    b_wloo = (w * rr).sum(1) / w.sum(1)
    b_htloo = (w * rr).sum(1) / (G - 1)
    # g(T) = sum_k p_k s_k int_0^T f_k(l) / q(l) dl  on a log grid
    grid = torch.exp(torch.linspace(0.0, math.log(T.max().item() * 1.01), 400_001, dtype=DTYPE))
    z = (torch.log(grid)[:, None] - toy.log_mu) / toy.sigma
    f = torch.exp(-0.5 * z**2) / (grid[:, None] * toy.sigma * math.sqrt(2 * math.pi))
    qg = binom_keep_prob(toy.cdf(grid), G, K).clamp(min=1e-300)
    dens = (f * toy.p / qg[:, None]) @ toy.score_table  # [grid, D]
    cum = torch.cat(
        [
            torch.zeros(1, dens.shape[1], dtype=DTYPE),
            torch.cumsum(0.5 * (dens[1:] + dens[:-1]) * grid.diff()[:, None], 0),
        ]
    )
    idx = torch.searchsorted(grid, T.contiguous()).clamp(max=grid.numel() - 1)
    gT = cum[idx]
    out = [
        "## 4. Mechanism of the LOO bias (continuous toy)",
        "",
        "Given i is kept, S\\i is the K-1 shortest of the other G-1 and i is kept iff L_i < T "
        "(T = K-th shortest of the others), so b_{-i} depends on the others only and the bias "
        "of the LOO-baselined HT estimator is -E[b_{-i} g(T)] = -Cov(b_{-i}, g(T)) with "
        "g(T) = E[1{L<T} s / q(L)] and E[g(T)] = 0. "
        f"Predicted (numerical integral over {n:,} simulated 'other' sets) vs Monte Carlo "
        "bias from Section 2:",
        "",
        "| baseline | predicted bias vector | MC bias vector | E[g(T)] (should be 0) |",
        "|---|---|---|---|",
    ]
    for name, b, key in [
        ("weighted LOO", b_wloo, "C3* true-q, weighted LOO /G"),
        ("HT-LOO", b_htloo, "C3* true-q, HT-LOO /G"),
    ]:
        pred = -(b[:, None] * gT).mean(0)
        mc = est[key].mean(0) - gvec
        fmt = lambda x: "(" + ", ".join(f"{v:+.4f}" for v in x.tolist()) + ")"  # noqa: E731
        out.append(f"| {name} | {fmt(pred)} | {fmt(mc)} | {fmt(gT.mean(0))} |")
    out.append("")
    return out


# ------------------------------------------------------------------------------ 5. calibration
def calibration_section(seeds=(0, 1, 2)) -> list[str]:
    keys = ["mae", "bias_tail", "bias_mean_u", "ratio_u0.5-0.75", "ratio_u0.9-1.0"]
    out = [
        "## 5. Calibration of estimated q vs known F",
        "",
        "Online simulation: 64 prompts/step, G=8, K=6, KM window 20 steps, 20 warm-up + 60 "
        f"evaluated steps, seeds {list(seeds)}; mean (half-range over seeds). Families and "
        "metrics are defined in `src/grpo_straggler_bias/synthetic_calibration.py`. `ratio_u` = "
        "E[1{kept} w | true quantile u in bin] (1 = calibrated HT weight); `bias_tail` = relative "
        "bias of the HT estimate of P(u > 0.75); `oracle` = exact q (isolates cap bias); "
        "`c4_km_oracle_scale` normalises by the true per-prompt scale (diagnostic only).",
        "",
    ]
    for cap in (CAP, None):
        out += [
            f"### cap = {cap}",
            "",
            "| family | estimator | " + " | ".join(keys) + " |",
            "|---|---|" + "---:|" * len(keys),
        ]
        for fam in FAMILIES:
            res = [run_calibration(fam, seed=s, cap=cap) for s in seeds]
            for est in res[0]:
                cells = []
                for key in keys:
                    vals = torch.tensor([r[est][key] for r in res])
                    half = (vals.max() - vals.min()).item() / 2
                    cells.append(f"{vals.mean().item():+.3f} ({half:.3f})")
                out.append(f"| {fam} | {est} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=2_000_000)
    ap.add_argument("--chunk", type=int, default=250_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("FINDINGS_SYNTHETIC.md"))
    args = ap.parse_args()
    t0 = time.time()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    lines = [
        "# SYNTHETIC findings: straggler-dropping bias and weighting (toy models only)",
        "",
        "**Everything in this file is synthetic** (toy policies with known length "
        "distributions). None of it is a GSM8K, training, or timing result. Regenerate with "
        "`python analysis/toy/run_findings.py`. "
        f"Generated at commit `{commit}` with G={G}, K={K}, eps={EPS}, cap={CAP:g}.",
        "",
    ]
    exact_lines, exact_data = exact_section()
    lines += exact_lines
    eps_lines, eps_data = eps_wait_variance_section()
    lines += eps_lines
    mc_lines, est = mc_section(args.groups, args.chunk, args.seed)
    lines += mc_lines
    lines += variance_section(est)
    lines += mechanism_section(est, n=min(args.groups, 2_000_000), seed=args.seed + 1)
    lines += calibration_section()
    lines += [f"_Runtime: {time.time() - t0:.0f} s._", ""]
    args.out.write_text("\n".join(lines))
    args.out.with_suffix(".json").write_text(
        json.dumps({"exact_enumeration": exact_data, "eps_wait_variance": eps_data}, indent=1)
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

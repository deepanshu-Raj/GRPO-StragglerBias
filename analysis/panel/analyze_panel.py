"""Bias and variance of every selection/weighting rule on a real gradient panel.

[Aniket] Input: a panel from analysis/panel/generate_panel.py (X prompts x S responses with
sketched LM-head scores). Output: results/metrics/gradient_panel_<name>/summary.json and
analysis/panel/PANEL_RESULTS_<name>.md.

Estimand. For prompt x, treat its S sampled responses as the population: groups of G=8 are
drawn WITH replacement from them, so the population is exactly known and the tie-aware keep
probability computed from the S lengths is exact ("oracle q"). Scores are centred within each
prompt (E_x[s] = 0, as for a true score), so the per-prompt target is
g_x = mean_j (r_j - b) s_j = Cov_x(r, s) for any constant b, and g = mean_x g_x.

For every rule, E_x[estimate] is computed in coefficient form,
E_x[(1/G) sum_i wa_i s_i] = sum_j c_j s_j with c_j accumulated over R resampled groups, and the
per-group second moment uses each prompt's Gram matrix. Reported per rule:
  rel_bias    ||mean_x E_x[est] - g|| / ||g||, with a 95% bootstrap CI over prompts
  cosine      cos(mean_x E_x[est], g)
  scale_err   min_c ||c * mean E[est] - g|| / ||g||   (removes pure rescaling)
  var1        per-group tr Var / ||g||^2 (over random prompt and random group)
  rmse_N      sqrt(||bias||^2 + var1 ||g||^2 / N) / ||g||  for N averaged groups
C4 (online KM) rules use the first 1000 resampled rounds (the KM stream is sequential).
Monte Carlo error from finite R is reported for the exact-q HT rule, whose bias is 0 by
construction (a built-in check). All numbers live in the sketch space (Kronecker JL
projection of the LM-head score), which preserves inner products in expectation.

    .venv/bin/python analysis/panel/analyze_panel.py data/panel/qwen1.5b_p64_s32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grpo_straggler_bias.censored import PooledLengthEstimator
from grpo_straggler_bias.keep_prob import (
    eps_wait_incl_prob,
    group_ecdf_keep_prob,
    keep_prob_from_pmf,
    random_k_mask,
    shortest_k_mask,
)
from grpo_straggler_bias.weights import weighted_advantages

ROOT = Path(__file__).resolve().parents[2]
G, K, B_CONST, CAP = 8, 6, 0.5, 10.0
NS = (1, 20, 150, 4800)  # 1 group; 20 groups; one run here (150); proposal scale (32 x 150)


def load_panel(d: Path):
    prompts = []
    for sk in sorted(d.glob("sketch_*.npy"), key=lambda p: int(p.stem.split("_")[1])):
        if ".tmp" in sk.name:
            continue
        i = int(sk.stem.split("_")[1])
        rows = [json.loads(x) for x in (d / f"responses_{i}.jsonl").read_text().splitlines()]
        S = np.load(sk).astype(np.float64)
        if not np.isfinite(S).all():
            print(f"dropping prompt {i}: non-finite score sketch")
            continue
        if len(rows) != S.shape[0]:
            raise ValueError(f"prompt {i}: {len(rows)} rows vs {S.shape[0]} sketches")
        prompts.append(
            {
                "idx": i,
                "L": np.array([r["length"] for r in rows], dtype=float),
                "r": np.array([r["reward"] for r in rows], dtype=float),
                "S": S - S.mean(0, keepdims=True),  # centred scores
                "finished": np.array([r["finished_eos"] for r in rows]),
            }
        )
    return prompts


def rules(eps_list=(0.2, 0.5)):
    """name -> (selection, weighting, baseline kind, constant, cap, extra)."""
    out = {
        "C0 full, group mean": ("full", None, "kept_mean", 0.0, None),
        "C0 full, RLOO": ("full", None, "weighted_loo", 0.0, None),
        "C0 full, b=0.5": ("full", None, "constant", B_CONST, None),
        "C1 shortest-6, kept mean": ("short", None, "kept_mean", 0.0, None),
        "C1 shortest-6, b=0.5": ("short", None, "constant", B_CONST, None),
        "C2 random-6, kept mean": ("random", None, "kept_mean", 0.0, None),
        "C2 random-6, b=0.5": ("random", None, "constant", B_CONST, None),
        "C3* exact q, b=0.5": ("short", "oracle", "constant", B_CONST, None),
        "C3* exact q, weighted LOO": ("short", "oracle", "weighted_loo", 0.0, None),
        "C3* exact q, HT-LOO": ("short", "oracle", "ht_loo", 0.0, None),
        "C3 group ECDF, weighted LOO": ("short", "group_ecdf", "weighted_loo", 0.0, None),
        "C3 group ECDF, b=0.5": ("short", "group_ecdf", "constant", B_CONST, None),
        "C4* exact q, cap 10, b=0.5": ("short", "oracle", "constant", B_CONST, CAP),
        "C4 KM (window 20 groups), cap 10, b=0.5": ("short", "km20", "constant", B_CONST, CAP),
        "C4 KM (window 160 groups), cap 10, b=0.5": ("short", "km160", "constant", B_CONST, CAP),
    }
    for e in eps_list:
        out[f"C5 ε={e:g}, marginal π (exact q), b=0.5"] = (
            "eps",
            f"pi{e}",
            "constant",
            B_CONST,
            None,
        )
        out[f"C5 ε={e:g}, group-conditional, b=0.5"] = (
            "eps",
            f"cond{e}",
            "constant",
            B_CONST,
            None,
        )
    return out


def group_draws(prompts, R, seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, len(p["L"]), size=(R, G)) for p in prompts]


def km_q(prompts, draws, window, seed):
    """Online C4: stream (round, prompt-in-random-order); q_hat from the previous `window`
    groups of OTHER draws, exactly as PooledLengthEstimator does in training."""
    R = draws[0].shape[0]
    rng = np.random.default_rng(seed)
    est = PooledLengthEstimator(G, K, censored=True, window=window)
    gen = torch.Generator().manual_seed(seed)
    q_out = [np.zeros((R, G)) for _ in prompts]
    masks = [np.zeros((R, G), dtype=bool) for _ in prompts]
    for r in range(R):
        for x in rng.permutation(len(prompts)):
            L = torch.tensor(prompts[x]["L"][draws[x][r]][None])
            m = shortest_k_mask(L, K, gen)
            q_out[x][r] = est.step(L, m)[0].nan_to_num(1.0).numpy()
            masks[x][r] = m[0].numpy()
    return q_out, masks


def coefficients(p, idx, rule, rng_t, km=None):
    """Per-sample coefficients c [S] for E_x[est], and per-group weighted advantages [R, G]."""
    sel, wt, base, const, cap = rule
    L = torch.tensor(p["L"][idx])
    r = torch.tensor(p["r"][idx])
    R = L.shape[0]
    if sel == "full":
        mask = torch.ones(R, G, dtype=torch.bool)
    elif sel == "random":
        mask = random_k_mask(R, G, K, rng_t)
    elif sel == "short" and wt in ("km20", "km160"):
        mask = torch.tensor(km[wt][1])
    else:
        mask = shortest_k_mask(L, K, rng_t)
    support, counts = np.unique(p["L"], return_counts=True)
    q_exact = keep_prob_from_pmf(
        L, torch.tensor(support), torch.tensor(counts / counts.sum()), G, K
    )
    pi = None
    if wt == "oracle":
        pi = q_exact
    elif wt == "group_ecdf":
        pi = group_ecdf_keep_prob(L, K)
    elif wt in ("km20", "km160"):
        pi = torch.tensor(km[wt][0]).clamp(min=1e-3)
    elif sel == "eps":
        eps = float(wt[4:] if wt.startswith("cond") else wt[2:])
        short = shortest_k_mask(L, K, rng_t)
        wait = (torch.rand(R, 1, generator=rng_t, dtype=torch.float64) < eps).expand(R, G)
        mask = short | wait
        if wt.startswith("pi"):
            pi = eps_wait_incl_prob(q_exact, eps)
        else:  # group-conditional: realized dropped responses get 1/eps when the step waited
            pi = torch.where(short, torch.ones_like(L), torch.full_like(L, eps))
    out = weighted_advantages(r, mask, pi, baseline=base, cap=cap, constant=const)
    wa = out.weighted_advantage.numpy() / G  # per-group estimate = sum_i wa_i s_i
    c = np.zeros(len(p["L"]))
    np.add.at(c, idx, wa)
    return c / R, wa


def u_norm2(V: np.ndarray, W: np.ndarray | None = None):
    """Unbiased estimate of <E v, E w> over prompts from per-prompt rows V, W ([n, D]):
    the mean inner product between DIFFERENT prompts, (|sum v|^2 - sum |v_x|^2) / (n(n-1)).
    Noise that is independent across prompts (between-prompt spread, Monte Carlo error of
    each prompt's resampled mean) cancels in expectation, unlike in |mean v|^2. Also returns
    the n leave-one-prompt-out values (for a jackknife)."""
    W = V if W is None else W
    n = len(V)
    sv, sw = V.sum(0), W.sum(0)
    diag = np.einsum("ij,ij->i", V, W)
    full = (sv @ sw - diag.sum()) / (n * (n - 1))
    loo = ((sv @ sw - V @ sw - W @ sv + diag) - (diag.sum() - diag)) / ((n - 1) * (n - 2))
    return float(full), loo


def decompose(
    D: np.ndarray, T: np.ndarray, mc: np.ndarray | None = None, n_draws: np.ndarray | None = None
) -> dict:
    """Bias measured against a stable scale, the mean per-prompt |g_x|^2 (jackknife SEs).

    D: per-prompt bias vectors E_x[est] - g_x; T: per-prompt targets g_x (exact for the
    panel's population); mc: per-prompt Monte Carlo variance of E_x[est] (0 if closed form).
      per_prompt   sqrt(sum_x (|d_x|^2 - mc_x) / sum_x |g_x|^2): each prompt's expected update
                   vs that prompt's own gradient (one prompt per step, as in our training)
      common_bias  sqrt(U(d) / mean |g_x|^2): the part of the bias shared across prompts,
                   which adds up over steps (U = mean inner product between different prompts)
      common_grad  sqrt(U(g) / mean |g_x|^2): the shared part of the true gradient
      per_prompt_scale_matched  per-prompt bias left after the best single rescaling c
      within_var   mean within-prompt per-group tr Var / mean |g_x|^2 (needs mc and n_draws)
    For one fresh prompt per step, the relative error of the update summed over N steps is
    err^2(N) = (within_var + per_prompt^2 + (N-1) common_bias^2) / (1 + (N-1) common_grad^2).
    |mean g|^2 is a poor denominator when prompts share little direction: noise that differs
    across prompts inflates the plug-in |mean d| / |mean g|, and U(g) can be close to 0."""
    n = len(T)
    mc = np.zeros(n) if mc is None else mc
    a = np.einsum("ij,ij->i", D, D) - mc
    c = np.einsum("ij,ij->i", T, T)
    num, den = a.sum(), c.sum()
    (ud, ud_l), (ug, ug_l) = u_norm2(D), u_norm2(T)

    def jk(full, loo):
        return float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))) if n > 2 else 0.0

    pp = np.sqrt(max(num, 0) / den)
    pp_l = np.sqrt(np.clip(num - a, 0, None) / (den - c))
    den_l = (den - c) / (n - 1)
    cb, cb_l = np.sqrt(max(ud, 0) / (den / n)), np.sqrt(np.clip(ud_l, 0, None) / den_l)
    cg, cg_l = np.sqrt(max(ug, 0) / (den / n)), np.sqrt(np.clip(ug_l, 0, None) / den_l)
    M = D + T  # per-prompt expectations; their MC noise inflates |m_x|^2 by mc_x
    mm = np.einsum("ij,ij->i", M, M) - mc
    mt = np.einsum("ij,ij->i", M, T)
    c_opt = mt.sum() / mm.sum()
    resid = c_opt**2 * mm.sum() - 2 * c_opt * mt.sum() + den
    extra = {}
    if n_draws is not None:
        extra["within_var"] = float(np.mean(mc * n_draws) / (den / n))
    return {
        **extra,
        "per_prompt_scale_matched": float(np.sqrt(max(resid, 0) / den)),
        "scale": float(c_opt),
        "per_prompt": float(pp),
        "per_prompt_jk_se": jk(pp, pp_l),
        "common_bias": float(cb),
        "common_bias_jk_se": jk(cb, cb_l),
        "common_grad": float(cg),
        "common_grad_jk_se": jk(cg, cg_l),
    }


def exact_eq2(prompts, b=B_CONST, n_boot=2000, seed=0):
    """Closed form (no resampling) for shortest-K with constant baseline b and exact q.

    Per prompt, E_x[(1/G) sum_kept (r_i - b) s_i] = mean_j q_j (r_j - b) s_j, with q_j the
    tie-aware keep probability under the empirical length pmf. Dividing by E[q] = K/G gives
    Eq. 2: g + Cov(q, r s)/E[q] - b E[q s]/E[q]. Returns norms relative to ||g||, plus the
    relative bias of the G-normalised estimator for comparison with the resampled C1 row."""
    rows = []
    for p in prompts:
        support, counts = np.unique(p["L"], return_counts=True)
        q = keep_prob_from_pmf(
            torch.tensor(p["L"]), torch.tensor(support), torch.tensor(counts / counts.sum()), G, K
        ).numpy()
        Eq = q.mean()
        rs = p["r"][:, None] * p["S"]
        g_x = rs.mean(0)
        t1 = (q[:, None] * rs).mean(0) / Eq - g_x  # Cov(q, r s)/E[q]   (E[s] = 0 after centring)
        t2 = -b * (q[:, None] * p["S"]).mean(0) / Eq  # -b E[q s]/E[q]
        est_G = ((q * (p["r"] - b))[:, None] * p["S"]).mean(0)
        rows.append((g_x, t1, t2, est_G, Eq))
    g_x, t1, t2, est, Eq = (np.stack(z) for z in zip(*rows, strict=True))

    def stats(ix):
        g, a, c, e = g_x[ix].mean(0), t1[ix].mean(0), t2[ix].mean(0), est[ix].mean(0)
        n = np.linalg.norm(g)
        return {
            "rel_bias_G_normalised": float(np.linalg.norm(e - g) / n),
            "cosine_G_normalised": float(e @ g / (np.linalg.norm(e) * n)),
            "eq2_bias_rel": float(np.linalg.norm(a + c) / n),  # E[q]-normalised Eq. 2 bias
            "eq2_cosine": float((g + a + c) @ g / (np.linalg.norm(g + a + c) * n)),
            "reward_length_term_rel": float(np.linalg.norm(a) / n),
            "baseline_term_rel": float(np.linalg.norm(c) / n),
            "cos_baseline_term_g": float(c @ g / (np.linalg.norm(c) * n)) if b else None,
            "cos_reward_length_term_g": float(a @ g / (np.linalg.norm(a) * n)),
        }

    out = stats(np.arange(len(prompts)))
    rng = np.random.default_rng(seed + 13)
    boot = [stats(rng.integers(0, len(prompts), len(prompts))) for _ in range(n_boot)]
    for k in (
        "rel_bias_G_normalised",
        "eq2_bias_rel",
        "reward_length_term_rel",
        "baseline_term_rel",
    ):
        vals = [bt[k] for bt in boot]
        out[k + "_ci95"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    out["decomposed"] = {"bias": decompose(est - g_x, g_x)}
    for key, V in (("reward_length_term", t1), ("baseline_term", t2), ("eq2_bias", t1 + t2)):
        out["decomposed"][key] = decompose(V, g_x)  # E[q]-normalised terms of Eq. 2
    out["mean_q_minus_K_over_G_max"] = float(np.max(np.abs(Eq - K / G)))
    out["b"] = b
    return out


def analyse(prompts, R, seed, n_boot=2000, only=None, r_km=1000):
    draws = group_draws(prompts, R, seed)
    selected = {k: v for k, v in rules().items() if only is None or k in only}
    km = {}
    if any(v[1] in ("km20", "km160") for v in selected.values()):
        km_draws = [d[:r_km] for d in draws]
        for name, w in (("km20", 20), ("km160", 160)):
            km[name] = km_q(prompts, km_draws, w, seed + w)
    targets = np.stack([(p["r"][:, None] * p["S"]).mean(0) for p in prompts])  # g_x
    g = targets.mean(0)
    gg = g @ g
    res = {}
    for name, rule in selected.items():
        rng_t = torch.Generator().manual_seed(seed + 99)
        means, second, n_draws = [], [], []
        for x, p in enumerate(prompts):
            kmx = {k: (v[0][x], v[1][x]) for k, v in km.items()}
            idx = draws[x][:r_km] if rule[1] in ("km20", "km160") else draws[x]
            c, wa = coefficients(p, idx, rule, rng_t, kmx)
            means.append(c @ p["S"])
            gram = p["S"] @ p["S"].T
            second.append(
                np.mean(np.einsum("ri,rij,rj->r", wa, gram[idx[:, :, None], idx[:, None, :]], wa))
            )
            n_draws.append(len(idx))
        means = np.stack(means)
        m = means.mean(0)
        bias = m - g
        var1 = (np.mean(second) - m @ m) / gg
        boot_rng = np.random.default_rng(seed + 7)
        bs = []
        for _ in range(n_boot):
            b = boot_rng.integers(0, len(prompts), len(prompts))
            gb, mb = targets[b].mean(0), means[b].mean(0)
            bs.append(np.linalg.norm(mb - gb) / np.linalg.norm(gb))
        c_opt = (m @ g) / (m @ m) if m @ m > 0 else 0.0
        # Monte Carlo variance of each prompt's resampled mean: per-group variance / draws
        mc = (np.array(second) - np.einsum("ij,ij->i", means, means)) / np.array(n_draws)
        res[name] = {
            "decomposed": decompose(means - targets, targets, mc, np.array(n_draws)),
            "rel_bias": float(np.linalg.norm(bias) / np.sqrt(gg)),
            "rel_bias_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "cosine": float(m @ g / (np.linalg.norm(m) * np.sqrt(gg))),
            "scale_matched_err": float(np.linalg.norm(c_opt * m - g) / np.sqrt(gg)),
            "norm_ratio": float(np.linalg.norm(m) / np.sqrt(gg)),
            "var1": float(var1),
            **{f"rmse_{n}": float(np.sqrt((bias @ bias) / gg + var1 / n)) for n in NS},
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", type=Path)
    ap.add_argument("--resamples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta = json.loads((args.panel / "meta.json").read_text())
    # Not recorded before generate_panel.py passed it explicitly; generate() then used the
    # checkpoint's generation_config.json value (1.1). Training (TRL) samples with 1.0.
    rep_pen = meta.get("repetition_penalty", 1.1)
    prompts = load_panel(args.panel)
    name = args.panel.name
    res = analyse(prompts, args.resamples, args.seed)
    # Monte Carlo check: a second independent seed for the exact-q HT rule
    res_b = analyse(prompts, args.resamples, args.seed + 1, only={"C3* exact q, b=0.5"})
    eq2 = {f"b={b:g}": exact_eq2(prompts, b=b, seed=args.seed) for b in (0.0, B_CONST)}
    S_per = [len(p["L"]) for p in prompts]
    L_all = np.concatenate([p["L"] for p in prompts])
    r_all = np.concatenate([p["r"] for p in prompts])
    rk = [np.argsort(np.argsort(p["L"], kind="stable"), kind="stable") for p in prompts]
    top_quarter = np.concatenate([rk_i >= 0.75 * len(rk_i) for rk_i in rk])
    summary = {
        "panel": str(args.panel),
        "model": meta["model"],
        "revision": meta["revision"],
        "prompts": len(prompts),
        "samples_per_prompt": sorted(set(S_per)),
        "max_new_tokens": meta["max_new_tokens"],
        "repetition_penalty": rep_pen,
        "repetition_penalty_recorded": "repetition_penalty" in meta,
        "sketch_dim": meta["d1"] * meta["d2"],
        "resamples_per_prompt": args.resamples,
        "seed": args.seed,
        "reward_rate": float(r_all.mean()),
        "mean_length": float(L_all.mean()),
        "truncated_frac": float(np.mean(np.concatenate([~p["finished"] for p in prompts]))),
        "reward_longest_quarter_minus_rest_pp": float(
            100 * (r_all[top_quarter].mean() - r_all[~top_quarter].mean())
        ),
        "informative_prompts": int(sum(0 < p["r"].mean() < 1 for p in prompts)),
        "rules": res,
        "mc_check_exact_q_ht_rel_bias_seed2": res_b["C3* exact q, b=0.5"]["rel_bias"],
        "exact_eq2_shortest_k": eq2,
        "caveat": "Bias relative to each prompt's empirical response distribution (resampling "
        "with replacement); LM-head output-projection score only, Kronecker-sketched; "
        "frozen pretrained policy; one panel.",
    }
    out_dir = ROOT / "results" / "metrics" / f"gradient_panel_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    md = [
        f"# Gradient panel results: `{name}`",
        "",
        f"{meta['model']} (rev `{meta['revision'][:8]}`), frozen. {len(prompts)} {meta.get('dataset', 'GSM8K')} train "
        f"prompts × {S_per[0]} responses (T={meta['temperature']}, top-p={meta['top_p']}, "
        f"repetition penalty {rep_pen:g}"
        f"{'' if 'repetition_penalty' in meta else ' (model default, not recorded)'}"
        f"{'' if rep_pen == 1.0 else '; training samples with 1.0'}, cap "
        f"{meta['max_new_tokens']}), LM-head score sketched to {meta['d1'] * meta['d2']} dims. "
        f"{args.resamples} groups of 8 resampled per prompt (with replacement). Reward rate "
        f"{summary['reward_rate']:.3f}; mean length {summary['mean_length']:.0f}; truncated "
        f"{100 * summary['truncated_frac']:.1f}%; prompts with mixed rewards "
        f"{summary['informative_prompts']}/{len(prompts)}. Longest quarter of each prompt's "
        f"responses minus the rest: {summary['reward_longest_quarter_minus_rest_pp']:+.1f} pp "
        "reward.",
        "",
        "Bias is measured against each prompt's own response distribution, so exact-q HT has "
        "zero bias by construction; its measured value is the Monte Carlo floor "
        f"({res['C3* exact q, b=0.5']['rel_bias']:.3f}; independent seed "
        f"{summary['mc_check_exact_q_ht_rel_bias_seed2']:.3f}).",
        "",
        "| rule | rel. bias [95% CI over prompts] | cosine | scale-matched err | per-group var | "
        + " | ".join(f"RMSE, N={n}" for n in NS)
        + " |",
        "|---|---|---:|---:|---:|" + "---:|" * len(NS),
    ]
    for rn, v in res.items():
        lo, hi = v["rel_bias_ci95"]
        md.append(
            f"| {rn} | {v['rel_bias']:.3f} [{lo:.3f}, {hi:.3f}] | {v['cosine']:.3f} | "
            f"{v['scale_matched_err']:.3f} | {v['var1']:.1f} | "
            + " | ".join(f"{v[f'rmse_{n}']:.3f}" for n in NS)
            + " |"
        )
    md += [
        "",
        "RMSE_N = sqrt(bias² + var/N)/‖g‖ for an average of N independent groups (relative "
        "to the panel gradient g). N=150 is one of our training runs; N=4800 is the proposal's "
        "32 prompts × 150 steps.",
        "",
        "## Eq. 2 in closed form (shortest-6, constant baseline, exact q; no resampling)",
        "",
        "Expected kept-set update divided by E[q] = K/G: g + Cov(q, r·s)/E[q] − b·E[q·s]/E[q]. "
        "Norms relative to ‖g‖, 95% CI over prompts. The G-normalised row is the closed form "
        "of the resampled C1 b=0.5 entry above.",
        "",
        "| b | reward–length term | baseline term | cos(baseline term, g) | Eq. 2 bias "
        "(÷E[q]) | rel. bias (G-normalised) | cosine (G-normalised) |",
        "|---:|---|---|---:|---|---|---:|",
    ]

    def ci(v, k):
        lo, hi = v[k + "_ci95"]
        return f"{v[k]:.3f} [{lo:.3f}, {hi:.3f}]"

    for v in eq2.values():
        cb = "—" if v["cos_baseline_term_g"] is None else f"{v['cos_baseline_term_g']:.3f}"
        md.append(
            f"| {v['b']:g} | {ci(v, 'reward_length_term_rel')} | {ci(v, 'baseline_term_rel')} | "
            f"{cb} | {ci(v, 'eq2_bias_rel')} | {ci(v, 'rel_bias_G_normalised')} | "
            f"{v['cosine_G_normalised']:.3f} |"
        )
    first = next(iter(res.values()))["decomposed"]
    md += [
        "",
        "## Bias against a stable scale (mean per-prompt ‖g_x‖²)",
        "",
        "‖mean g‖ is a poor denominator when prompts share little gradient direction. Here every "
        "quantity is relative to the root-mean-square per-prompt gradient. Per-prompt: each "
        "prompt's expected update vs its own gradient (Monte Carlo noise subtracted; one prompt "
        "per step, as in our training). Shared: the part common to all prompts, from inner "
        "products between different prompts (it adds up over steps). ± jackknife SE over prompts. "
        f"Shared part of the true gradient: {first['common_grad']:.3f} ± "
        f"{first['common_grad_jk_se']:.3f}.",
        "",
        "| rule | per-prompt bias | after best rescaling | shared bias | within-prompt var |",
        "|---|---:|---:|---:|---:|",
    ]
    for rn, v in res.items():
        d = v["decomposed"]
        md.append(
            f"| {rn} | {d['per_prompt']:.3f} ± {d['per_prompt_jk_se']:.3f} | "
            f"{d['per_prompt_scale_matched']:.3f} (×{d['scale']:.2f}) | "
            f"{d['common_bias']:.3f} ± {d['common_bias_jk_se']:.3f} | {d['within_var']:.2f} |"
        )
    md += ["", "Closed form (shortest-6, exact q), same scale:", ""]
    md += ["| b | term | per-prompt | shared |", "|---:|---|---:|---:|"]
    for v in eq2.values():
        for key, d in v["decomposed"].items():
            md.append(
                f"| {v['b']:g} | {key} | {d['per_prompt']:.3f} ± {d['per_prompt_jk_se']:.3f} | "
                f"{d['common_bias']:.3f} ± {d['common_bias_jk_se']:.3f} |"
            )
    md.append("")
    (Path(__file__).with_name(f"PANEL_RESULTS_{name}.md")).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

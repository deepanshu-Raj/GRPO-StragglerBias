"""Diagnostics of keep probabilities and length-reward structure on REAL GSM8K rollouts.

[Aniket's workstream, applied to Deepanshu's logged rollouts; CPU only, no model needed.]

Data: ``results/metrics/*/rollouts.jsonl`` (Qwen2.5-1.5B-Instruct, T=1.0, seed 42, 150 training
groups of G=8 per run, one prompt per optimizer step) and the 40-group pilot
``results/metrics/pilot_qwen2.5-1.5b_t1.0/completions.jsonl``. Writes
``analysis/real/ROLLOUT_DIAGNOSTICS.md`` and ``.json``.

    .venv/bin/python analysis/real/rollout_diagnostics.py

Sections:
  1. Reward by within-group length rank, Long2 - Short6 with prompt-level bootstrap CIs.
  2. Length drift over training per condition.
  3. Calibration of estimated keep probabilities (C4 KM, uncensored pooled, group ECDF) on
     the real lengths of the full-group runs: reliability of q_hat, E[1{kept} w], max w.
  4. Ties at the K-th/K+1-th boundary (where the tie-break rule matters).

Caveats: rollouts come from a policy that changes over 150 steps; each run has ONE seed; the
"truth" for per-prompt q is unknown, so Section 3 checks a necessary condition (pooled
calibration E[kept | q_hat] = q_hat), not per-prompt correctness.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import torch

from grpo_straggler_bias.censored import PooledLengthEstimator
from grpo_straggler_bias.keep_prob import group_ecdf_keep_prob, shortest_k_mask

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
G, K, WINDOW, Q_FLOOR, N_BOOT = 8, 6, 20, 1e-3, 5000

RUNS = {
    "C0 full, b=0.5": "full_group_constant_baseline_qwen2.5-1.5b_t1.0_seed42",
    "C1 shortest-6, b=0.5": "shortest6_constant_baseline_qwen2.5-1.5b_t1.0_seed42",
    "C2 random-6, b=0.5": "random6_constant_baseline_qwen2.5-1.5b_t1.0_seed42",
    "C5 eps=0.5, b=0.5": "occasional_full_group_eps0.5_constant_baseline_qwen2.5-1.5b_t1.0_seed42",
    "C0 full, group mean": "full_group_grpo_full_finetune_qwen2.5-1.5b_t1.0_seed42",
    "C1 shortest-6, group mean": "shortest6_grpo_full_finetune_qwen2.5-1.5b_t1.0_seed42",
    "C2 random-6, group mean": "random6_grpo_full_finetune_qwen2.5-1.5b_t1.0_seed42",
}
FULL_RUNS = ("C0 full, b=0.5", "C0 full, group mean")
PILOT = "pilot_qwen2.5-1.5b_t1.0"


def load_rollouts(run_dir: str) -> tuple[np.ndarray, np.ndarray]:
    groups: dict[int, list[dict]] = collections.defaultdict(list)
    with open(METRICS / run_dir / "rollouts.jsonl") as f:
        for line in f:
            r = json.loads(line)
            groups[r["global_step_before_update"]].append(r)
    L, R = [], []
    for step in sorted(groups):
        rows = sorted(groups[step], key=lambda x: x["completion_idx"])
        if len(rows) != G:
            raise ValueError(f"{run_dir}: step {step} has {len(rows)} rows")
        L.append([x["length"] for x in rows])
        R.append([x["reward"] for x in rows])
    return np.array(L, dtype=float), np.array(R, dtype=float)


def load_pilot() -> tuple[np.ndarray, np.ndarray]:
    groups: dict[int, list[dict]] = collections.defaultdict(list)
    with open(METRICS / PILOT / "completions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            groups[r["prompt_idx"]].append(r)
    rows = [sorted(groups[k], key=lambda x: x["completion_idx"]) for k in sorted(groups)]
    return (
        np.array([[x["length"] for x in g] for g in rows], dtype=float),
        np.array([[x["reward"] for x in g] for g in rows], dtype=float),
    )


def ranks(L: np.ndarray) -> np.ndarray:
    """0-based within-group length rank; ties by completion index (as select_completions)."""
    return np.argsort(np.argsort(L, axis=1, kind="stable"), axis=1, kind="stable")


def bootstrap_ci(per_group: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean and 95% percentile CI, resampling groups (prompts)."""
    n = per_group.shape[0]
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boots = np.nanmean(per_group[idx], axis=1)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(np.nanmean(per_group)), float(lo), float(hi)


def reward_by_rank(L, R, rng) -> dict:
    rk = ranks(L)
    by_rank = []
    for j in range(G):
        per_group = R[rk == j].reshape(-1)  # exactly one response per group per rank
        by_rank.append(bootstrap_ci(per_group, rng))
    diff = R[rk >= K].reshape(L.shape[0], -1).mean(1) - R[rk < K].reshape(L.shape[0], -1).mean(1)
    return {"by_rank": by_rank, "long2_minus_short6": bootstrap_ci(diff, rng), "n_groups": len(L)}


def calibration(L: np.ndarray, seed: int) -> dict:
    """Online estimators stepped through the groups in training order (window = 20 groups)."""
    Lt = torch.tensor(L, dtype=torch.float64)
    M = shortest_k_mask(Lt, K, torch.Generator().manual_seed(seed))
    ev = PooledLengthEstimator(G, K, censored=False)  # evaluates q_hat at ALL lengths
    out = {}
    for name, censored, inc in [
        ("C4 KM (censored)", True, False),
        ("C4 KM, include_current", True, True),
        ("pooled uncensored", False, False),
        ("pooled uncensored, include_current", False, True),
    ]:
        est = PooledLengthEstimator(G, K, censored=censored, window=WINDOW, include_current=inc)
        qs = []
        for t in range(len(Lt)):
            lt, mt = Lt[t : t + 1], M[t : t + 1]
            cur = est._obs(lt, mt, None)
            cdf = est.fit(cur if (inc or len(est) == 0) else None)
            qs.append(ev.keep_prob(lt, mt, cdf))
            est.update(lt, mt)
        out[name] = torch.cat(qs)
    out["group ECDF (C3 candidate)"] = group_ecdf_keep_prob(Lt, K)
    res = {}
    m = M[WINDOW:]
    for name, q in out.items():
        q = q[WINDOW:]
        q_kept = torch.where(m, q, torch.ones_like(q))
        w = torch.where(m, 1 / q_kept.clamp(min=Q_FLOOR), torch.zeros_like(q))
        bins = [0.0, 0.5, 0.8, 0.95, 0.999, 1.0001]
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            s = (q >= lo) & (q < hi)
            if s.any():
                rel.append(
                    {
                        "bin": [lo, min(hi, 1.0)],
                        "n": int(s.sum()),
                        "mean_q": float(q[s].mean()),
                        "kept_rate": float(m[s].double().mean()),
                    }
                )
        res[name] = {
            "E_kept_w": float(w.mean()),
            "max_w": float(w[m].max()),
            "floor_hits": int((q_kept[m] < Q_FLOOR).sum()),
            "mae_reliability": float(
                np.average(
                    [abs(b["mean_q"] - b["kept_rate"]) for b in rel], weights=[b["n"] for b in rel]
                )
            ),
            "reliability": rel,
        }
    return res


def main() -> None:
    rng = np.random.default_rng(42)
    data = {name: load_rollouts(d) for name, d in RUNS.items()}
    pilot = load_pilot()
    out: dict = {"reward_by_rank": {}, "length_drift": {}, "ties": {}, "calibration": {}}
    for name, (L, R) in [*data.items(), ("pilot 1.5B T=1.0 (40 prompts)", pilot)]:
        out["reward_by_rank"][name] = reward_by_rank(L, R, rng)
        sortedL = np.sort(L, 1)
        out["ties"][name] = {
            "groups_with_any_tie": float(np.mean([len(set(x)) < G for x in L])),
            "groups_with_boundary_tie": float(np.mean(sortedL[:, K - 1] == sortedL[:, K])),
        }
        if name in data:
            out["length_drift"][name] = {
                "first50_mean": float(L[:50].mean()),
                "last50_mean": float(L[-50:].mean()),
                "max_length": float(L.max()),
                "mean_reward": float(R.mean()),
            }
    pooled_L = np.concatenate([data[n][0] for n in FULL_RUNS])
    pooled_R = np.concatenate([data[n][1] for n in FULL_RUNS])
    out["reward_by_rank"]["C0 runs pooled (300 groups)"] = reward_by_rank(pooled_L, pooled_R, rng)
    for i, n in enumerate(FULL_RUNS):
        out["calibration"][n] = calibration(data[n][0], seed=i)

    md = [
        "# Real-rollout diagnostics (GSM8K, Qwen2.5-1.5B-Instruct, T=1.0, seed 42)",
        "",
        "Generated by `analysis/real/rollout_diagnostics.py` from committed rollout logs "
        "(no GPU). Each training run = 150 groups of G=8, one prompt per optimizer step; the "
        "policy changes over the run. One training seed. CIs: 95% percentile bootstrap over "
        f"groups ({N_BOOT} resamples, seed 42). Length ties are broken by completion index.",
        "",
        "## 1. Reward rate by within-group length rank (1 = shortest)",
        "",
        "| data | groups | "
        + " | ".join(f"r{j + 1}" for j in range(G))
        + " | Long2 − Short6 (pp) [95% CI] |",
        "|---|---:|" + "---:|" * G + "---|",
    ]
    for name, v in out["reward_by_rank"].items():
        d = v["long2_minus_short6"]
        md.append(
            f"| {name} | {v['n_groups']} | "
            + " | ".join(f"{m:.2f}" for m, _, _ in v["by_rank"])
            + f" | {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] |"
        )
    md += [
        "",
        "Shortest-6 drops ranks 7–8. In the training rollouts the two dropped responses are "
        "about as often correct as the kept six (Long2 − Short6 CIs include 0), unlike the "
        "40-prompt pilot that motivated the study. In every training run the lowest reward "
        "rate is at rank 1 or 2 (the very shortest responses).",
        "",
        "## 2. Length over training",
        "",
        "| run | mean length, steps 0–49 | steps 100–149 | max length | mean reward |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, v in out["length_drift"].items():
        md.append(
            f"| {name} | {v['first50_mean']:.0f} | {v['last50_mean']:.0f} | "
            f"{v['max_length']:.0f} | {v['mean_reward']:.3f} |"
        )
    md += [
        "",
        "All conditions drift by +8 to +16 tokens; no condition reaches the 2048 cap. "
        "No differential length drift is visible at 150 steps (one seed).",
        "",
        "## 3. Calibration of estimated keep probabilities on real lengths",
        "",
        "Shortest-6 masks (seeded random tie-break) applied to the full-group runs; estimators "
        f"stepped through groups in training order with a {WINDOW}-group window (first "
        f"{WINDOW} groups excluded). q_hat is evaluated at every response's length (C4 itself "
        "never sees dropped lengths). A calibrated marginal q needs E[kept | q_hat] = q_hat and "
        f"E[1{{kept}} w] = 1. Weights use a floor q >= {Q_FLOOR}.",
        "",
        "| run | estimator | E[kept·w] | max w | floor hits | reliability MAE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for run, res in out["calibration"].items():
        for est, v in res.items():
            md.append(
                f"| {run} | {est} | {v['E_kept_w']:.3f} | {v['max_w']:.1f} | "
                f"{v['floor_hits']} | {v['mae_reliability']:.3f} |"
            )
    md += [
        "",
        "Reliability bins (C0 full, b=0.5):",
        "",
        "| estimator | q_hat bin | n | mean q_hat | observed keep rate |",
        "|---|---|---:|---:|---:|",
    ]
    for est, v in out["calibration"]["C0 full, b=0.5"].items():
        for b in v["reliability"]:
            md.append(
                f"| {est} | [{b['bin'][0]:.3f}, {b['bin'][1]:.3f}) | {b['n']} | "
                f"{b['mean_q']:.3f} | {b['kept_rate']:.3f} |"
            )
    md += [
        "",
        "Reading: C4 KM is close to calibrated in aggregate (E[kept·w] ≈ 1) but over-predicts q "
        "for mid-range responses (kept less often than predicted), i.e. it under-weights them. "
        "The uncensored pooled ECDF assigns q_hat = 0 to a kept response that is longer "
        "(normalised) than everything in the window, so weights hit the floor; including the "
        "current step removes the zeros but leaves weights in the hundreds. Group ECDF is a "
        "conditional (0/1) quantity and is not calibrated as a marginal probability.",
        "",
        "## 4. Ties",
        "",
        "| data | groups with any tied lengths | groups tied at the K/K+1 boundary |",
        "|---|---:|---:|",
    ]
    for name, v in out["ties"].items():
        md.append(
            f"| {name} | {v['groups_with_any_tie']:.2f} | {v['groups_with_boundary_tie']:.3f} |"
        )
    md.append("")
    here = Path(__file__).with_name("ROLLOUT_DIAGNOSTICS")
    here.with_suffix(".md").write_text("\n".join(md))
    here.with_suffix(".json").write_text(json.dumps(out, indent=1))
    print(f"wrote {here.with_suffix('.md')}")


if __name__ == "__main__":
    main()

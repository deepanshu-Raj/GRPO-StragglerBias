"""Toy-model validation of the straggler-bias derivation (Aniket's workstream).

Policy: softmax over M response "types". Type k has binary reward r_k and a
lognormal length distribution. Score s = e_k - pi (length sampling does not
depend on theta), so the exact gradient is grad J = sum_k pi_k r_k (e_k - pi).
All quantities are SYNTHETIC; nothing here is an experimental result.
"""
import numpy as np
from scipy.stats import binom, norm

rng = np.random.default_rng(0)
G, K, EPS = 8, 6, 0.2

# types: short-correct, medium-correct, short-wrong, long-wrong (rambling)
pi = np.array([0.30, 0.25, 0.15, 0.30])
r_k = np.array([1, 1, 0, 0])
mu = np.log([150, 300, 120, 700]); sig = 0.35
M = len(pi)

def F(L):  # exact mixture CDF F_x
    return (pi * norm.cdf((np.log(L)[..., None] - mu) / sig)).sum(-1)

def q_exact(L):  # Eq. (1)
    return binom.cdf(K - 1, G - 1, F(L))

grad_true = (pi * r_k)[:, None] * (np.eye(M) - pi)
grad_true = grad_true.sum(0)

N = 2_000_000
k = rng.choice(M, size=(N, G), p=pi)
L = np.exp(mu[k] + sig * rng.standard_normal((N, G)))
r = r_k[k].astype(float)
S = np.eye(M)[k] - pi                       # scores, (N,G,M)
rank = L.argsort(1).argsort(1)              # 0 = shortest
kept = rank < K
q = q_exact(L)

def report(name, est):  # est: (N,M) per-group estimate
    m, se = est.mean(0), est.std(0) / np.sqrt(N)
    bias = m - grad_true
    cos = m @ grad_true / np.linalg.norm(m) / np.linalg.norm(grad_true)
    z = np.abs(bias / np.maximum(se, 1e-12)).max()
    var = est.var(0).sum() / (grad_true @ grad_true)
    print(f"{name:34s} |bias|/|g|={np.linalg.norm(bias)/np.linalg.norm(grad_true):.4f}"
          f"  cos={cos:.5f}  max|z|={z:6.1f}  tr(Var)/|g|^2={var:7.2f}")

print("grad_true =", grad_true.round(4))
print(f"check E[q]=K/G: MC kept-rate {kept.mean():.4f}, E[q] {q.mean():.4f}, K/G {K/G:.4f}")
# Eq. (1) check: P(kept | L in bin) vs q
for lo, hi in [(100, 150), (300, 400), (600, 800), (1000, 1500)]:
    b = (L > lo) & (L < hi)
    print(f"  L in ({lo},{hi}): MC P(kept)={kept[b].mean():.4f}  mean q={q[b].mean():.4f}")

def agg(h, mask, denom):  # sum over kept of h*s / denom
    return ((h * mask)[..., None] * S).sum(1) / denom

print("\n-- Eq.(2) constant-baseline check (unweighted mean over kept, divide by K) --")
for b in [0.0, 0.5]:
    est = agg(r - b, kept, K)
    m = est.mean(0)
    # predicted: Cov(q, r s)/E[q] - b E[q s]/E[q]   (expectations over one response)
    Eq = (pi[:, None] * 0).sum()
    # single-response expectations, estimated with a large independent sample
    k1 = rng.choice(M, size=4_000_000, p=pi)
    L1 = np.exp(mu[k1] + sig * rng.standard_normal(k1.size)); q1 = q_exact(L1)
    s1 = np.eye(M)[k1] - pi; r1 = r_k[k1]
    pred = ((q1 * r1)[:, None] * s1).mean(0) / q1.mean() - grad_true \
           - b * (q1[:, None] * s1).mean(0) / q1.mean()
    print(f"  b={b}: MC bias {np.round(m-grad_true,4)}  Eq2 pred {np.round(pred,4)}")

print("\n-- estimators (cos, relative bias; scale differences show up in |bias| not cos) --")
rbar = r.mean(1, keepdims=True)
report("C0 group-mean baseline /G", agg(r - rbar, np.ones_like(kept), G))
loo = (r.sum(1, keepdims=True) - r) / (G - 1)
report("C0 RLOO /G", agg(r - loo, np.ones_like(kept), G))
rk = (r * kept).sum(1, keepdims=True) / K
report("C1 shortest-6, kept-mean /K", agg(r - rk, kept, K))
rmask = rng.random((N, G)).argsort(1) < K
rr = (r * rmask).sum(1, keepdims=True) / K
report("C2 random-6, kept-mean /K", agg(r - rr, rmask, K))

w = kept / np.maximum(q, 1e-300)
report("C3* true-q HT, b=0 /G", agg(r * w, kept, G))
def wloo(w, mask):
    sw = (w * mask).sum(1, keepdims=True); swr = (w * r * mask).sum(1, keepdims=True)
    return (swr - w * r) / np.maximum(sw - w, 1e-300)
report("C3* true-q HT, weighted LOO /G", agg((r - wloo(w, kept)) * w, kept, G))
print(f"     true-q weights: max {w[kept].max():.1f}, p99 {np.quantile(w[kept],0.99):.2f}")

# C3 as specified: F estimated from the group's own 8 lengths (plug-in ECDF of other 7)
Fhat = rank / (G - 1)
qhat = binom.cdf(K - 1, G - 1, Fhat)
w3 = np.where(kept, 1 / np.maximum(qhat, 1e-300), 0.0)
print("     C3 plug-in weights by rank:", np.round(1 / binom.cdf(K-1, G-1, np.arange(K)/(G-1)), 3))
report("C3 plug-in (group ECDF), wLOO /G", agg((r - wloo(w3, kept)) * w3, kept, G))

wc = np.minimum(w, 10) * kept
report("C4-oracle-q capped 10, wLOO /G", agg((r - wloo(wc, kept)) * wc, kept, G))

# C5: per-step coin shared across prompts; marginal inclusion eps + (1-eps) q
coin = rng.random((N, 1)) < EPS
mask5 = kept | coin
w5 = mask5 / (EPS + (1 - EPS) * q)
report("C5 eps-wait true-q, b=0 /G", agg(r * w5, mask5, G))
report("C5 eps-wait true-q, wLOO /G", agg((r - wloo(w5, mask5)) * w5, mask5, G))
w5bad = mask5 / np.maximum(q, 1e-300)  # reusing pure shortest-K q (wrong)
report("C5 with pure-q weights (WRONG), b=0", agg(r * w5bad, mask5, G))
print(f"     C5 max weight {w5[mask5].max():.3f} (bound 1/eps = {1/EPS})")

report("C3* true-q HT, const b=0.5 /G", agg((r - 0.5) * w, kept, G))
def hloo(w, mask):  # non-self-normalized HT LOO: sum_{j in S\i} w_j r_j / (G-1)
    return ((w * r * mask).sum(1, keepdims=True) - w * r) / (G - 1)
report("C3* true-q HT, HT-LOO /G", agg((r - hloo(w, kept)) * w, kept, G))
report("C4-oracle-q capped 10, b=0 /G", agg(r * wc, kept, G))
report("C5 eps-wait true-q, HT-LOO /G", agg((r - hloo(w5, mask5)) * w5, mask5, G))

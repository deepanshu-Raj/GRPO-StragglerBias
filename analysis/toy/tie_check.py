"""q(l) with integer lengths, ties broken uniformly at random (multinomial Eq. 1). SYNTHETIC."""
import numpy as np
from scipy.stats import multinomial
G, K, CAP = 8, 6, 1024
rng = np.random.default_rng(1)

def q_tie(p_less, p_eq, G=G, K=K):
    """P(kept | own length l): a others shorter, t others tied; kept w.p. clip((K-a)/(t+1),0,1)."""
    p_gt = max(0.0, 1 - p_less - p_eq); s = p_less + p_eq + p_gt; p_less, p_eq, p_gt = p_less/s, p_eq/s, p_gt/s
    tot = 0.0
    for a in range(G):
        for t in range(G - a):
            pr = multinomial.pmf([a, t, G - 1 - a - t], G - 1, [p_less, p_eq, p_gt])
            tot += pr * min(1.0, max(0.0, (K - a) / (t + 1)))
    return tot

# length pmf: discrete lognormal-ish body, truncated at CAP (mass at CAP = truncation rate)
raw = np.exp(np.log(400) + 0.8 * rng.standard_normal(5_000_000)).astype(int) // 50 * 50 + 50
lens = np.minimum(raw, CAP)
vals, cnt = np.unique(lens, return_counts=True); pmf = cnt / cnt.sum()
print(f"truncation rate P(L=CAP) = {pmf[-1]:.3f}")
cdf_less = np.concatenate([[0], np.cumsum(pmf)[:-1]])

N = 400_000
Lg = rng.choice(vals, size=(N, G), p=pmf)
key = Lg + rng.random((N, G))                    # random tie-break
kept = key.argsort(1).argsort(1) < K
for v in [vals[0], 400, 800, CAP]:
    j = np.searchsorted(vals, v)
    m = Lg == v
    print(f"L={v:5d}: MC {kept[m].mean():.4f}   q_tie {q_tie(cdf_less[j], pmf[j]):.4f}"
          f"   naive Bin(F(L)) {__import__('scipy').stats.binom.cdf(K-1, G-1, min(1.0, cdf_less[j]+pmf[j])):.4f}")

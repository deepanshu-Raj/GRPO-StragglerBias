# Straggler-Dropping Bias: Mathematical Derivations

This document derives the selection bias induced by
shortest-K retention and examines the conditions under
which importance weighting and randomized waiting recover
the full-group policy-gradient estimator.

The theoretical identities are validated using exact
enumeration and synthetic Monte Carlo experiments.
Numerical results from synthetic models are distinguished
from GSM8K and ARC-Challenge experiments.

**Implementation:** [keep_prob.py](../src/grpo_straggler_bias/keep_prob.py),
[weights.py](../src/grpo_straggler_bias/weights.py),
[censored.py](../src/grpo_straggler_bias/censored.py),
[online_wait.py](../src/grpo_straggler_bias/online_wait.py).

---

## 1. Preliminaries

For a fixed prompt $`x`$, let a policy $`\pi_\theta`$ independently
sample $`G`$ responses:

```math
y_1,\ldots,y_G \sim \pi_\theta(\cdot\mid x).
```

Each response is associated with a length $`L_i`$, reward
$`r_i`$, and policy score

```math
s_i=\nabla_\theta\log\pi_\theta(y_i\mid x).
```

Under the usual score-function regularity conditions,

```math
\mathbb{E}[s_i]=0.
```

For a constant reward baseline $`b`$, define the contribution

```math
h_i=(r_i-b)s_i.
```

The population policy gradient is

```math
g=\nabla_\theta J
=\mathbb{E}[r_i s_i]
=\mathbb{E}[h_i].
```

The full-group estimator is

```math
\hat g_{\mathrm{full}}
=\frac{1}{G}\sum_{i=1}^{G}h_i.
```

Let $`S`$ denote the set of retained responses, with
$`|S|=K`$ under shortest-K selection. Unless stated
otherwise, expectations are taken over responses
sampled independently from the fixed policy.

The experimental configuration uses

```math
G=8,\qquad K=6,\qquad b=0.5.
```

## 2. Inclusion probability

### 2.1 Continuous response lengths

Let $`F_x`$ denote the response-length distribution
for prompt $`x`$. We suppress the prompt subscript
when the context is unambiguous.

A response of length $`l`$ is retained by shortest-K
if at most $`K-1`$ of the remaining $`G-1`$ responses
are shorter.

Under a continuous length distribution, the number
of shorter responses follows

```math
A\mid L_i=l
\sim \mathrm{Binomial}(G-1,F(l)).
```

The marginal inclusion probability is therefore

```math
q(l)=
\Pr\left(A\leq K-1\mid L_i=l\right).
\qquad (1)
```

Equivalently,

```math
q(l)=
\sum_{a=0}^{K-1}
\binom{G-1}{a}
F(l)^a[1-F(l)]^{G-1-a}.
```

Longer responses generally have smaller inclusion
probabilities.

### 2.2 Discrete lengths and ties

Token counts are discrete, so multiple responses
may have identical lengths.

For a candidate response of length $`l`$, define

```math
\begin{aligned}
p_{\lt } &= \Pr(L\lt l),\\
p_{=} &= \Pr(L=l),\\
p_{\gt } &= 1-p_{\lt }-p_{=}.
\end{aligned}
```

Let $`A`$ count the other responses strictly shorter
than $`l`$, and let $`T`$ count those tied with $`l`$.

Under uniform random tie-breaking, conditional
inclusion is

```math
\Pr(i\in S\mid A=a,T=t)
=
\mathrm{clip}
\left(\frac{K-a}{t+1},0,1\right).
```

Marginalizing over the multinomial distribution gives

```math
\begin{aligned}
q(l)
&=
\sum_{a+t\leq G-1}
\frac{(G-1)!}{a!\,t!\,(G-1-a-t)!}\\
&\quad\cdot
p_{\lt }^{a}p_{=}^{t}p_{\gt }^{G-1-a-t}\\
&\quad\cdot
\mathrm{clip}
\left(\frac{K-a}{t+1},0,1\right).
\end{aligned}
\qquad (2)
```

This reduces to Equation (1) when $`p_{=}=0`$.

If every response has the same length,

```math
q(l)=\frac{K}{G}.
```

A finite token cap with positive probability mass
at the cap also gives a strictly positive inclusion
probability for capped responses. Substituting the
ordinary CDF into the continuous formula would
incorrectly assign them zero probability.

The implementation also supports stable index-based
tie-breaking. Individual index-specific probabilities
may differ from Equation (2), but exchangeability
preserves the averaged inclusion probability.

### 2.3 Expected retention

Exactly $`K`$ responses are retained in every group:

```math
\sum_{i=1}^{G}\mathbf{1}_{\{i\in S\}}=K.
```

Taking expectations and using exchangeability,

```math
G\mathbb{E}[q(L)]=K.
```

Hence

```math
\boxed{\mathbb{E}[q(L)]=\frac{K}{G}}.
```

## 3. Selection-induced gradient bias

### 3.1 Retained-group normalization

Define the retained-group estimator

```math
\hat g_K=\frac{1}{K}\sum_{i\in S}h_i.
```

Since inclusion depends on response length,

```math
\mathbb{E}
\left[\mathbf{1}_{\{i\in S\}}h_i\right]
=
\mathbb{E}[q(L_i)h_i].
```

It follows that

```math
\begin{aligned}
\mathbb{E}[\hat g_K]
&=\frac{G}{K}\mathbb{E}[qh]\\
&=\frac{\mathbb{E}[qh]}{\mathbb{E}[q]}\\
&=g+
\frac{\mathrm{Cov}(q,h)}{\mathbb{E}[q]}.
\end{aligned}
```

The resulting bias is

```math
\boxed{
B_K=
\frac{\mathrm{Cov}(q,h)}{\mathbb{E}[q]}
}.
\qquad (3)
```

Substituting $`h=(r-b)s`$ yields

```math
B_K=
\frac{\mathrm{Cov}(q,rs)}{\mathbb{E}[q]}
-
b\frac{\mathbb{E}[qs]}{\mathbb{E}[q]}.
\qquad (4)
```

The first term captures the dependence between
inclusion probability and reward-weighted scores.
The second term arises because selection generally
destroys the zero-mean property of the policy score.

When the weighting function $`q`$ is held fixed,

```math
\frac{\mathbb{E}[qs]}{\mathbb{E}[q]}
=
\nabla_\theta\log
\mathbb{E}_{y\sim\pi_\theta}[q(L)].
```

A constant baseline therefore need not remain
bias-neutral after length-dependent selection.

### 3.2 Fixed-group normalization

The primary training experiments retain the original
group-size denominator:

```math
\hat g_{\mathrm{short}}
=
\frac{1}{G}\sum_{i\in S}h_i.
```

Its expectation is

```math
\mathbb{E}[\hat g_{\mathrm{short}}]
=
\mathbb{E}[qh].
```

Using Equation (3),

```math
\boxed{
B_G=
\left(\frac{K}{G}-1\right)g
+
\frac{K}{G}B_K
}.
\qquad (5)
```

This separates the loss of gradient magnitude due
to retaining fewer responses from the additional
distortion induced by length-dependent selection.

### 3.3 Random retention as a control

Uniform random-K selection assigns every response
the same inclusion probability:

```math
q_{\mathrm{random}}=\frac{K}{G}.
```

Consequently,

```math
\mathbb{E}[\hat g_{\mathrm{random}}]
=
\frac{K}{G}g.
```

Random retention introduces a scalar change under
fixed-group normalization, but no directional bias
in expectation.

This distinction motivates reporting both raw bias
and residual bias after optimal scalar rescaling.

## 4. Horvitz–Thompson correction

### 4.1 Exact inverse-probability weighting

Let $`p_i=\Pr(i\in S\mid y_i)`$ denote the true marginal
inclusion probability of response $`i`$.

The Horvitz–Thompson estimator is

```math
\hat g_{\mathrm{HT}}
=
\frac{1}{G}
\sum_{i\in S}\frac{h_i}{p_i}.
```

For each response,

```math
\begin{aligned}
\mathbb{E}
\left[
\frac{\mathbf{1}_{\{i\in S\}}h_i}{p_i}
\right]
&=
\mathbb{E}
\left[
\frac{h_i}{p_i}
\mathbb{E}[\mathbf{1}_{\{i\in S\}}\mid y_i]
\right]\\
&=\mathbb{E}[h_i].
\end{aligned}
```

Summing over the complete group gives

```math
\boxed{
\mathbb{E}[\hat g_{\mathrm{HT}}]=g
}.
\qquad (6)
```

The result requires correct marginal inclusion
probabilities, positivity wherever the contribution
is nonzero, a fixed denominator $`G`$, and a baseline
independent of the current group.

The inclusion probabilities must describe the actual
selection rule, including tie-breaking and any
runtime effects that alter completion order.

### 4.2 Estimated inclusion probabilities

Suppose the true probability $`p`$ is replaced by
an estimate $`\hat p`$ fixed conditional on the
response and independently of the current selection
event.

Then

```math
\mathbb{E}[\hat g]
=
\mathbb{E}\left[h\frac{p}{\hat p}\right].
```

The resulting bias is

```math
B_{\mathrm{estimated}}
=
\mathbb{E}
\left[
h\left(\frac{p}{\hat p}-1\right)
\right].
```

This identity does not generally apply when the
estimated probability depends on the same realized
selection event. In particular, estimating a length
distribution from the current retained group requires
additional care.

### 4.3 Capped importance weights

To control large inverse-probability weights, define

```math
w(p)=\min\left(\frac{1}{p},c\right),
```

where $`c`$ is a positive weight cap.

With exact inclusion probabilities,

```math
\mathbb{E}[\hat g_{\mathrm{cap}}]
=
\mathbb{E}[\min(1,cp)h].
```

Thus

```math
\boxed{
B_{\mathrm{cap}}
=
-\mathbb{E}[(1-cp)_+h]
}.
\qquad (7)
```

Here $`(z)_+=\max(z,0)`$.

Clipping affects responses with $`p\lt 1/c`$. Its bias
depends on the gradient information carried by
these low-probability responses.

In the synthetic five-type model, a cap of 10
introduces approximately 18% relative bias even
with exact inclusion probabilities.

## 5. Heavy-tailed importance weights

Consider the continuous-length setting and let

```math
m=G-K\gt 0.
```

As $`F(l)\to1`$, Equation (1) gives

```math
q(l)\sim
\binom{G-1}{m}[1-F(l)]^m.
```

For $`G=8`$ and $`K=6`$,

```math
q(l)\sim21[1-F(l)]^2.
```

By the probability integral transform,

```math
U=F(L)\sim\mathrm{Uniform}(0,1).
```

The inverse-probability second-moment term is

```math
\mathbb{E}\left[\frac{1}{q(U)}\right]
=
\int_0^1\frac{du}{q(u)}
=
\infty.
```

Among retained responses, the weight distribution
satisfies the asymptotic tail relation

```math
\begin{aligned}
\Pr(w\gt t\mid i\in S)
&\propto
\int_{\{u:q(u)\lt 1/t\}}q(u)\,du\\
&\asymp t^{-(m+1)/m}.
\end{aligned}
```

For shortest-6 of 8, the exponent is $`-3/2`$.

The retained-response importance weights therefore
have finite mean but infinite variance under the
continuous idealization.

For the gradient contribution itself,

```math
\mathbb{E}
\left[
\mathbf{1}_{\{i\in S\}}w_i^2\Vert h_i\Vert ^2
\right]
=
\mathbb{E}
\left[\frac{\Vert h_i\Vert ^2}{q(L_i)}\right].
```

Whether this second moment diverges depends on
the behavior of the score and reward in the tail.
Infinite weight variance does not, by itself,
establish infinite gradient variance.

With discrete, finitely supported token lengths
and positive inclusion probabilities, the weights
are bounded, although they may still be large.

In the continuous synthetic experiment, the
uncapped estimator's empirical variance increased
from 4.2 to 10.8 as the Monte Carlo sample size
increased from 10,000 to 1,000,000. The capped
estimator remained near 0.74.

## 6. Estimating the CDF from the current group

Given a realized group and its tie-breaking outcome,
shortest-K inclusion is deterministic.

This conditional inclusion indicator is not the
marginal inclusion probability defined in Section 2.

Estimating the CDF from the other responses in
the same group gives, in the absence of ties,

```math
\hat F(L_i)
=
\frac{\mathrm{rank}(L_i)-1}{G-1}.
```

Substituting this estimate into Equation (1) produces
weights determined entirely by the response's
within-group rank.

For shortest-6 of 8, the resulting weights are
approximately

```math
(1,\ 1,\ 1.003,\ 1.028,\ 1.142,\ 1.564).
```

These rank-based weights do not generally recover
the prompt-specific marginal inclusion probabilities.

The implementation evaluates group-ECDF, pooled
uncensored ECDF, and oracle CDF alternatives.

## 7. Bias of weighted leave-one-out baselines

An alternative baseline is the importance-weighted
mean of the other retained responses:

```math
b_{-i}
=
\frac{
\sum_{j\in S\setminus\{i\}}w_jr_j
}{
\sum_{j\in S\setminus\{i\}}w_j
}.
```

Assume continuous lengths and exact weights

```math
w_i=\frac{1}{q(L_i)}.
```

Fix response $`i`$ and let $`O`$ denote the remaining
$`G-1`$ responses. Define $`T(O)`$ as their $`K`$-th
shortest length.

Response $`i`$ is retained precisely when

```math
L_i\lt T(O).
```

On this event, the remaining retained responses
are the shortest $`K-1`$ elements of $`O`$. Therefore
the baseline is a function of those other responses:

```math
b_{-i}=\beta(O).
```

Define

```math
v(T)=
\mathbb{E}
\left[
\frac{\mathbf{1}_{\{L\lt T\}}s}{q(L)}
\right].
```

The baseline contribution to the estimator's bias
can be written as

```math
B_{\mathrm{LOO}}
=
-\mathbb{E}_O[\beta(O)v(T(O))].
```

Exact marginal weighting implies

```math
\mathbb{E}_O[v(T(O))]
=
\mathbb{E}[s]=0.
```

Consequently,

```math
\boxed{
B_{\mathrm{LOO}}
=
-\mathrm{Cov}(\beta(O),v(T(O)))
}.
\qquad (8)
```

Although the baseline excludes response $`i`$,
the selection cutoff couples the baseline and
its weighted score contribution.

The bias vanishes when the baseline is constant
or when length is independent of the score.

For the non-self-normalized HT leave-one-out
baseline,

```math
b_{-i}^{\mathrm{HT}}
=
\frac{1}{G-1}
\sum_{j\in S\setminus\{i\}}w_jr_j,
```

the same argument applies with a different
function $`\beta`$.

Exact enumeration of the five-type synthetic model
gives relative biases of 8.5% for weighted LOO
and 23% for HT-LOO. The continuous toy gives
approximately 14% and 4%, respectively.

The primary experiments therefore use a constant
baseline of 0.5.

## 8. Randomized waiting

### 8.1 Marginal inclusion weighting

With probability $`\varepsilon`$, retain the complete
group. Otherwise, retain only the shortest $`K`$
responses.

The marginal inclusion probability becomes

```math
p_\varepsilon(l)
=
\varepsilon+(1-\varepsilon)q(l).
```

For any $`\varepsilon\gt 0`$,

```math
p_\varepsilon(l)\geq\varepsilon.
```

The corresponding importance weights satisfy

```math
w_\varepsilon(l)
=
\frac{1}{p_\varepsilon(l)}
\leq\frac{1}{\varepsilon}.
```

Using $`p_\varepsilon`$ in the Horvitz–Thompson
estimator recovers unbiasedness.

Reusing the original shortest-K probability
instead produces the bias

```math
B_{\mathrm{incorrect}}
=
\varepsilon
\mathbb{E}
\left[
h\left(\frac{1}{q(L)}-1\right)
\right],
```

when this expectation exists.

The exact five-type synthetic model exhibits
277% relative bias under this incorrect weighting.

### 8.2 Group-conditional ε-wait

The primary correction avoids estimating marginal
inclusion probabilities altogether.

For a realized group, let $`S`$ denote the responses
that shortest-K would retain and let $`D`$ denote
the complementary dropped set.

Define the retained and omitted contributions:

```math
a=\frac{1}{G}\sum_{i\in S}h_i,
\qquad
d=\frac{1}{G}\sum_{i\in D}h_i.
```

The full-group gradient is

```math
\hat g_{\mathrm{full}}=a+d.
```

Draw an independent Bernoulli variable

```math
C\sim\mathrm{Bernoulli}(\varepsilon).
```

The group-conditional ε-wait estimator is

```math
\boxed{
\hat g_\varepsilon
=
a+\frac{C}{\varepsilon}d
}.
\qquad (9)
```

Taking expectations over the waiting decision
while holding the realized group and tie-breaking
outcome fixed,

```math
\begin{aligned}
\mathbb{E}_C[\hat g_\varepsilon\mid\text{group}]
&=
a+\frac{\mathbb{E}[C]}{\varepsilon}d\\
&=a+d\\
&=\hat g_{\mathrm{full}}.
\end{aligned}
```

Hence

```math
\boxed{
\mathbb{E}_C[\hat g_\varepsilon\mid\text{group}]
=
\hat g_{\mathrm{full}}
}.
\qquad (10)
```

This is conditional unbiasedness: the expectation
recovers the full-group estimate for every
realized response group.

### 8.3 Additional variance

The conditional estimation error is

```math
\hat g_\varepsilon-\hat g_{\mathrm{full}}
=
\left(\frac{C}{\varepsilon}-1\right)d.
```

Its conditional covariance is

```math
\mathrm{Cov}_C
(\hat g_\varepsilon\mid\text{group})
=
\frac{1-\varepsilon}{\varepsilon}dd^\top.
```

By the law of total covariance,

```math
\begin{aligned}
\mathrm{Cov}(\hat g_\varepsilon)
&=
\mathrm{Cov}(\hat g_{\mathrm{full}})\\
&\quad+
\frac{1-\varepsilon}{\varepsilon}
\mathbb{E}[dd^\top].
\end{aligned}
\qquad (11)
```

Taking traces yields

```math
\begin{aligned}
\mathrm{tr}\mathrm{Cov}(\hat g_\varepsilon)
&=
\mathrm{tr}\mathrm{Cov}(\hat g_{\mathrm{full}})\\
&\quad+
\frac{1-\varepsilon}{\varepsilon}
\mathbb{E}[\Vert d\Vert ^2].
\end{aligned}
```

The conditional relative RMS error, for a nonzero
full-group gradient, is

```math
\sqrt{\frac{1-\varepsilon}{\varepsilon}}
\frac{\Vert d\Vert }{\Vert \hat g_{\mathrm{full}}\Vert }.
```

For waiting probabilities of 0.2, 0.5 and 0.8,
the multiplicative noise factors are 2, 1 and 0.5.

The corresponding matched-rollout diagnostic
reports relative RMS errors of 0.962, 0.481
and 0.241.

### 8.4 Retention cost

The number of retained responses is

```math
R=K+C(G-K).
```

Therefore,

```math
\mathbb{E}[R]=K+\varepsilon(G-K).
```

The expected retained fraction is

```math
\boxed{
\frac{\mathbb{E}[R]}{G}
=
\frac{K}{G}
+
\varepsilon\left(1-\frac{K}{G}\right)
}.
\qquad (12)
```

For $`G=8`$ and $`K=6`$:

| Waiting probability | Expected retained fraction |
|---:|---:|
| 0.2 | 80% |
| 0.5 | 87.5% |
| 0.8 | 95% |
| 1.0 | 100% |

The case $`\varepsilon=1`$ recovers full-group
training. Shortest-K is a separate biased
estimator, not a valid unbiased ε-wait estimator
evaluated at zero.

These fractions are retention-cost proxies,
not measured runtime savings.

## 9. Accumulation of bias and noise

### 9.1 Error relative to the realized full group

For shortest-K selection, the error relative
to the full-group estimate is

```math
e_{\mathrm{short}}=-d.
```

For ε-wait,

```math
e_\varepsilon
=
\left(\frac{C}{\varepsilon}-1\right)d.
```

Across $`N`$ independent, identically distributed
groups under a fixed policy, define

```math
\mu_d=\mathbb{E}[d].
```

The accumulated shortest-K squared error is

```math
\begin{aligned}
\mathbb{E}
\left[
\left\Vert \sum_{n=1}^{N}e_{\mathrm{short},n}\right\Vert ^2
\right]
&=
N\mathbb{E}[\Vert d\Vert ^2]\\
&\quad+
N(N-1)\Vert \mu_d\Vert ^2.
\end{aligned}
```

With independent waiting decisions, the corresponding
ε-wait error is

```math
\mathbb{E}
\left[
\left\Vert \sum_{n=1}^{N}e_{\varepsilon,n}\right\Vert ^2
\right]
=
N\frac{1-\varepsilon}{\varepsilon}
\mathbb{E}[\Vert d\Vert ^2].
```

The coherent bias term can grow quadratically in
squared error, whereas independent zero-mean waiting
noise grows linearly.

A large-N comparison, retaining only the leading
coherent bias term for shortest-K, gives the
approximate crossover scale

```math
N^\star
\approx
\frac{1-\varepsilon}{\varepsilon}
\frac{\mathbb{E}[\Vert d\Vert ^2]}{\Vert \mu_d\Vert ^2},
```

provided the shared omitted contribution is nonzero.

This is an asymptotic comparison of errors relative
to realized full-group estimates. It is distinct
from the empirical projection below.

### 9.2 Frozen-panel error projection

The empirical gradient panels separate three
normalized components:

- Within-prompt noise, $`W`$ (variance).
- Squared per-prompt bias, $`B^2`$.
- Squared shared bias, $`B_{\mathrm{shared}}^2`$.

Let $`R_g`$ denote the RMS per-prompt reference
gradient norm.

For independent prompt draws and a frozen policy,
the projected accumulated error, normalized by
$`\sqrt{N}R_g`$, is

```math
\boxed{
\mathrm{RMSE}_N
=
\sqrt{
W+B^2+(N-1)B_{\mathrm{shared}}^2
}
}.
\qquad (13)
```

The shared component determines the coherent
accumulation of bias across prompts.

The empirical crossover between shortest-6 and
group-conditional ε-wait with $`\varepsilon=0.5`$
is approximately 4,388 steps on GSM8K and
9,044 steps on ARC-Challenge.

These are frozen-panel projections, not observed
training trajectories. In particular, they do not
establish when downstream accuracy would improve
under an evolving policy.

See [gradient-panel methodology](gradient_panel.md)
for the empirical estimation procedure.

## 10. Positivity and hard deadlines

Inverse-probability weighting requires

```math
p_i\gt 0
\qquad\text{whenever}\qquad
h_i\neq0.
```

Consider a deterministic length deadline $`\tau`$.
Its inclusion probability is

```math
p_\tau(l)=\mathbf{1}_{\{l\leq\tau\}}.
```

Responses beyond the deadline are never observed.

The omitted gradient contribution is

```math
B_\tau
=
-\mathbb{E}
\left[
h\mathbf{1}_{\{L\gt \tau\}}
\right].
```

No reweighting of the retained responses alone
can generally identify this missing contribution.

Randomized full-group waiting restores positive
conditional inclusion probabilities for otherwise
discarded responses.

## 11. Baseline and normalization effects

Different group-dependent baselines may introduce
deterministic scale factors even in the absence
of length-dependent selection.

The following expectations assume independent
responses and use $`g=\nabla_\theta J`$.

| Estimator | Expected gradient |
|---|---|
| Full group, group-mean baseline, divide by G | $`(1-1/G)g`$ |
| Full group, leave-one-out baseline, divide by G | $`g`$ |
| Random-K, retained-mean baseline, divide by K | $`(1-1/K)g`$ |
| Random-K, retained-mean baseline, divide by G | $`(K-1)g/G`$ |
| Exact HT, constant baseline, divide by G | $`g`$ |

For $`G=8`$ and $`K=6`$, the non-unit factors
are $`7/8`$, $`5/6`$ and $`5/8`$.

Such changes affect relative-error metrics
without necessarily altering gradient direction.

An appropriate scale-free comparison is

```math
\min_{\alpha}
\frac{
\Vert \alpha\mathbb{E}[\hat g]-g\Vert
}{
\Vert g\Vert
}.
```

The primary Dr. GRPO implementation uses a fixed
group size and completion-length denominator,
with dropped responses retained as zero-weight
rows. This keeps the normalization convention
consistent across selection conditions.

## 12. Censored inclusion-probability estimation

### 12.1 Independent censoring

Let $`T_i`$ be the $`K`$-th shortest length among
the other $`G-1`$ responses.

For continuous lengths,

```math
i\in S
\quad\Longleftrightarrow\quad
L_i\lt T_i.
```

Because the responses are sampled independently,

```math
L_i\perp T_i.
```

A dropped response is right-censored at the
retention boundary. In raw length units, within
a fixed prompt and under the stated assumptions,
this supports Kaplan–Meier estimation.

Discrete ties require an explicit event and
censoring convention.

### 12.2 Pooling across prompts

In practice, each prompt may be observed only once.
The C4 estimator therefore pools information
across recent response groups.

Let $`c_x`$ be the length of the

```math
\left\lceil\frac{K}{2}\right\rceil
```

-th shortest response in a group.

The normalized lengths are

```math
Z_i=\frac{L_i}{c_x}.
```

Retained responses contribute observed events,
while dropped responses contribute right-censored
observations at the longest retained length.

The implementation estimates a pooled CDF using
a rolling window of 20 previous groups and
applies capped inverse-probability weights:

```math
w_i=
\min\left(\frac{1}{\hat q_i},10\right).
```

The group-dependent normalization introduces
dependence between normalized observations.
Consequently, the pooled CDF need not recover
the true prompt-specific length distribution,
even when prompt distributions belong to an
exact scale family.

### 12.3 Synthetic calibration

The synthetic calibration experiment evaluates
three families of prompt-specific length distributions.

| Length family | Oracle-scale MAE | Group-normalized MAE |
|---|---:|---:|
| Common shape, varying scale | 0.002 | 0.077 |
| Varying distribution shape | 0.034 | 0.088 |
| Prompt-dependent long-response mixture | 0.065 | 0.073 |

Group normalization introduces substantial
calibration error even in the common-shape
scale family.

With a weight cap of 10, tail probability
estimates exhibit relative biases between
-37% and -42%, compared with -17% to -21%
from clipping exact weights alone.

### 12.4 Empirical calibration

For recorded GSM8K rollouts, the true
prompt-specific inclusion probabilities are
unknown. A necessary pooled calibration
condition is

```math
\mathbb{E}
\left[
\mathbf{1}_{\{i\in S\}}\mid\hat q_i
\right]
=
\hat q_i.
```

The recorded-rollout diagnostics reveal
systematic overestimation of intermediate
inclusion probabilities by pooled Kaplan–Meier.

For example, predicted probabilities of
approximately 0.65 and 0.89 correspond to
observed inclusion rates of 0.60 and 0.76.

Uncensored pooled ECDF estimation can additionally
produce zero estimated inclusion probabilities
when a response exceeds the previous estimation
window's support.

The full calibration diagnostics are available in
[ROLLOUT_DIAGNOSTICS.md](../analysis/real/ROLLOUT_DIAGNOSTICS.md).

## 13. Decoding-cost approximation

Let $`L_{(K)}`$ and $`L_{(G)}`$ denote the $`K`$-th
and $`G`$-th ordered response lengths.

Under the idealized assumption that decode
iterations determine completion cost, the expected
ε-wait decoding horizon is

```math
\mathbb{E}_C[H_\varepsilon\mid\text{group}]
=
L_{(K)}
+
\varepsilon\left(L_{(G)}-L_{(K)}\right).
```

For a batch of $`B`$ prompts, the simulated
shortest-K decoding savings are

```math
1-
\frac{
\max_{1\leq j\leq B}L_{j,(K)}
}{
\max_{1\leq j\leq B}L_{j,(G)}
}.
```

These approximations exclude prefill, scheduling,
preemption and hardware utilization effects.

All experimental response groups are generated
before selection. No measured wall-clock speedup
or asynchronous execution benefit is claimed.

## Validation and numerical results

The mathematical identities and estimator behavior
are evaluated through exact enumeration, synthetic
Monte Carlo experiments, and frozen-policy gradient
panels.

- [Synthetic estimator validation](../analysis/toy/FINDINGS_SYNTHETIC.md)
- [GSM8K gradient panel](../analysis/panel/PANEL_RESULTS_qwen1.5b_p128_s64_rp1.md)
- [ARC-Challenge gradient panel](../analysis/panel/PANEL_RESULTS_arc_qwen1.5b_p128_s64_rp1.md)
- [Decode-iteration analysis](../analysis/real/SIMULATED_WAIT.md)

Run the implementation tests with:

~~~bash
python -m pytest -q
~~~

# Experiment rationale and mathematical contract

Status: **candidate v1; static review required before VM execution**

## 1. Research object

The paper's durable idea is that a hindsight union and a pre-response
single-commit decision are different policy classes. Their difference cannot
be interpreted without naming three measurement choices:

1. a scorer, which turns each archived response into a binary outcome;
2. a coupling, which specifies how one outcome from each model is joined;
3. a pre-response policy, if a router gap or percentage is reported.

The rebuilt experiment preserves this idea without claiming that an archived
same-index schedule reveals a natural cross-model coupling or that a post-hoc
best model is a learned router.

## 2. Population functionals and archived-sample estimators

For scorer channel \(S\), query \(i\), model \(m\), and draw \(j\), let

\[
B^S_{imj}\in\{0,1\}
\]

denote scorer-conditioned correctness. Under a fully specified response and
scoring protocol, its conceptual cell probability is

\[
p^S_{im}=\Pr(B^S_{imj}=1).
\]

For a nonempty model subpool \(A\), define the named product-coupling union,
clairvoyant single-commit ceiling, and premium:

\[
U^{S,\perp}_{i,A}=1-\prod_{m\in A}(1-p^S_{im}),
\qquad
R^S_{i,A}=\max_{m\in A}p^S_{im},
\]

\[
\Delta^{S,\perp}_{i,A}=U^{S,\perp}_{i,A}-R^S_{i,A}\ge 0.
\]

With fixed nonnegative query weights summing to one,

\[
\bar\Delta^{S,\perp}_{A}
=\sum_i w_i\Delta^{S,\perp}_{i,A}.
\]

The archived tensors contain \(k=30\) responses per cell. This release
therefore reports the explicitly empirical plug-in quantities

\[
\widehat p^S_{im}(k)
=\frac{1}{k}\sum_{j\in J_k} B^S_{imj},
\]

\[
\widehat U^{S,\perp}_{i,A}(k)
=1-\prod_{m\in A}(1-\widehat p^S_{im}(k)),
\quad
\widehat R^S_{i,A}(k)=\max_{m\in A}\widehat p^S_{im}(k),
\]

\[
\widehat\Delta^{S,\perp}_{i,A}(k)
=\widehat U^{S,\perp}_{i,A}(k)-\widehat R^S_{i,A}(k).
\]

The full-`k` result is a measurement of the archived empirical distribution,
not an unbiased estimate with a validated 95% confidence interval. In
particular, the maximum has winner's-curse bias, and the sign of the total
plug-in bias is not asserted. The finite-`k` experiment measures estimator
stability under frozen prefixes; it does not establish convergence or model
call-budget performance.

## 3. Coupling is part of the estimand

For any joint law \(\mu\) with the same marginals,

\[
U^{S,\mu}_{i,A}
=\Pr_{\mu}\!\left(\bigcup_{m\in A}\{B^S_{im}=1\}\right).
\]

Only the Fréchet interval is identified by the marginals:

\[
R^S_{i,A}
\le U^{S,\mu}_{i,A}
\le \min\!\left(1,\sum_{m\in A}p^S_{im}\right).
\]

Consequently,

\[
0\le\Delta^{S,\mu}_{i,A}
\le\min\!\left(1,\sum_{m\in A}p^S_{im}\right)-R^S_{i,A}.
\]

The product value lies inside this interval but is neither a universal upper
nor lower bound. The same-index diagnostic

\[
\widehat U^{S,\mathrm{pair}}_A
=\frac{1}{Nk}\sum_{i,j}\max_{m\in A}B^S_{imj}
\]

describes the archived engineering pairing only. Reusing draw index or numeric
seed across models does not prove independence, common randomness, or an
externally meaningful natural coupling.

## 4. Why no empirical router quantity appears

For a valid pre-response randomized policy \(\pi_i(m)\), evaluated on outcomes
fresh conditional on all policy information,

\[
q^{S,\pi}_{i,A}=\sum_{m\in A}\pi_i(m)p^S_{im}\le R^S_{i,A}.
\]

Only then is the decomposition

\[
\bar U^{S,\perp}_A-\bar q^{S,\pi}_A
=\left(\bar R^S_A-\bar q^{S,\pi}_A\right)
+\bar\Delta^{S,\perp}_A
\]

scientifically interpretable. The first term is clairvoyant single-commit
headroom, not demonstrated recoverable performance.

The existing best-of-`K` path selects a per-query winner from outcomes and
evaluates it on those same outcomes; it also compares 30 single-model calls
with an 11-model one-call-each union. That path has evaluation-label leakage
and a budget mismatch. No independently sealed or cross-fitted learned policy
artifact currently repairs both problems. Therefore `named_policy.enabled` is
false, and the result schema forbids `q`, router-gap, recovery, and gap-share
fields. The algebraic theorem may remain in the paper; an empirical percentage
may not.

## 5. Why every retained scorer is reported

Changing the scorer changes every \(B^S_{imj}\), hence every marginal,
ceiling, union, and premium. GSM8K and GPQA retain `v2`, `v1`, and `legacy`
channels; MATH-500 retains Math-Verify and legacy lexical channels. These
channels must be bound to the same raw-response, query, model, and draw
identities. The audited channel may be visually designated, but the release
must report all retained channels and may not call the designation
outcome-blind. Scorer disagreement is evaluator-conditioning sensitivity, not
automatically annotation error.

## 6. Purpose of each experiment

### E0 — Input and identity preflight

Prove that a computation is attached to the intended bytes and axes before
computing a number. E0 validates hashes, schemas, exact `(M,N,k)` layout,
`uint8` binary values, ordered model/query/draw IDs, scorer fingerprints, and
cross-channel cell identity. Missing IDs or undeclared axis changes fail; the
loader never guesses or silently transposes.

### E1 — Scorer-conditioned core measurement

For every benchmark and retained scorer, compute the full-pool empirical
product union, empirical single-commit ceiling, absolute premium, per-model
marginals, and the same-index descriptive union. This is the only source of a
future headline number; no historical result is copied in.

### E2 — Coupling identification

Compute the Fréchet endpoints per query, then emit their predeclared
equal-weight averages alongside the product reference and paired diagnostic.
The v1 canonical output does not claim to expose a separate per-query endpoint
file. E2 demonstrates which part of an oracle number is supplied by observed
marginals and which part is supplied by an assumed coupling.

### E3 — Exact model-subpool enumeration

Enumerate all \(2^{11}-1=2{,}047\) nonempty subsets in canonical bitmask order.
This detects whether a conclusion depends on one chosen pool. Singleton
premiums must be zero. Results are stratified by pool size; the 2,047 subsets
are not treated as iid observations, and their spread is not a confidence
interval.

### E4 — Fixed provenance-group sensitivity

Evaluate the predeclared full pool, a fixed one-per-declared-group pool, the
Qwen2.5 size sweep, and every leave-one-declared-group-out pool. Group mapping
and representatives are frozen without using a within-family accuracy
argmax. These results are descriptive robustness checks, not causal estimates
of model diversity.

### E5 — Frozen finite-`k` sensitivity

For `k = 1, 2, 5, 10, 15, 20, 25, 30`, compute the same plug-in measurements
on nested prefixes of every predeclared draw permutation. The same permutation
is used for all scorer channels of a benchmark. Every replicate is retained;
summary min/median/mean/max values cannot be used as confidence limits.
At `k=1`, every empirical marginal is exactly zero or one, so the plug-in
product union equals the plug-in maximum and the premium is structurally zero.
That endpoint is an estimator degeneracy, not evidence that models lack
complementary success modes.

### E10 — Deterministic rendering and receipts

Generate canonical JSON first, then derive tables and figures from those bytes.
Scientific receipts bind contract, input, code, scorer, and output hashes but
exclude time, hostname, user, current directory, IP, and Git remote. A second
clean extraction must reproduce canonical JSON, JSONL, TEX, and SVG
byte-for-byte.

The output verifier is an authorization-aware deterministic full replay of the
reviewed implementation, not a separately implemented mathematical oracle.
It detects artifact drift and recomputation mismatch; shared formula errors
are addressed by analytic identities and independent hand-computable synthetic
tests, not claimed impossible by replay alone.

## 7. Predeclared invariants

- Product union is inside the Fréchet interval.
- Product premium is nonnegative up to a fixed numerical tolerance; tiny
  negative roundoff canonicalizes to zero, while a larger negative value fails.
- Every singleton pool has zero premium.
- Full-pool union is monotone under adding models; premium need not be.
- Exactly 2,047 unique nonempty subsets exist for 11 models.
- At `k=30`, every finite-`k` permutation yields identical full-draw results.
- Reordering a source tensor by complete model IDs preserves results; lacking
  those IDs or relying on position alone fails.
- A disabled named-policy path produces no router-derived field.

## 8. Interpretation boundary

Allowed conclusions are conditional on the fixed archived responses,
benchmark queries, model set, scoring channel, empirical draw distribution,
and explicitly named coupling. There is no cross-benchmark average and no
inference to a population of benchmarks or models. The benchmark and pool were
informed by the withdrawn study, so the analysis is not described as
outcome-blind.

Any future change to a scorer, pool, query weights, draw permutations, metric,
or output field changes reviewed source or contract bytes and invalidates the
current review snapshot. A change to an input tensor or ID order changes the
frozen-input manifest hash and invalidates the later formal-run authorization.

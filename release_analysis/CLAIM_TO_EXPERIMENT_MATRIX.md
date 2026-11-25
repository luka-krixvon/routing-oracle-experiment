# Claim-to-experiment matrix

Status: **candidate claims only; no numerical claim is active before VM R5**

The matrix is deliberately narrower than the withdrawn paper. A claim becomes
paper-eligible only if its listed experiment, invariant, and provenance gates
all pass. “Measure” below does not precommit the sign or magnitude of a result.

| ID | Candidate claim | Evidence | Required pass condition | Safe wording | Forbidden interpretation |
|---|---|---|---|---|---|
| C1 | A hindsight union and a one-model pre-response commitment are different decision classes. | Mathematical definitions; synthetic coupling tests | Definitions use the same benchmark, scorer, pool, protocol, and weights; valid policy is pre-response and conditionally fresh. | “The union and single-commit ceiling answer different counterfactual questions.” | The ceiling is learned-router accuracy or is attainable. |
| C2 | For a named product coupling, the fixed-tensor empirical union premium is \(\widehat{\bar U}^{\perp}-\widehat{\bar R}\). | E0, E1 | All bytes and axes validate; every retained scorer is computed; \(\widehat U^\perp\ge\widehat R\) per query within tolerance. | “The empirical product-coupling premium is X probability points on this archived tensor.” | “X% of the routing gap,” universal noise, or a population effect. |
| C3 | Scorer choice can change the measured marginals and therefore the premium. | E0, E1 | Channels share exact raw-response/query/model/draw identity; every retained channel is reported. | “Across the retained scorer channels, the measurement ranges from …” | Selecting only the most favorable scorer or calling disagreement annotation error. |
| C4 | Marginals identify a Fréchet interval, not a unique cross-model union. | E2; same-marginal/different-pairing fixture | Product lies inside the interval; paired diagnostic is labeled engineering-only. | “The product value is one named reference inside the marginally identified interval.” | Product or same-index pairing is the actual/natural coupling, or a universal bound. |
| C5 | The empirical premium may depend on the chosen model pool. | E3, E4 | All 2,047 nonempty subpools are enumerated; singleton premium is zero; fixed pools/groups match contract. | “Pool-composition sensitivity is … for these declared subsets.” | Subsets are iid samples, their spread is a CI, or full-pool premium is necessarily maximal. |
| C6 | The plug-in measurement has finite-draw sensitivity. | E5 | Frozen nested permutations are used for all scorer channels; all replicates are retained; `k=30` results agree exactly. | “The plug-in estimate changes across frozen finite-`k` prefixes.” | A convergence proof, decoding CI, or deployment call-budget curve. |
| C7 | For any valid named fresh-draw single-commit policy, the gap decomposes into clairvoyant headroom plus product premium. | Algebraic proof only in v1 | Policy measurability/freshness conditions are stated; no empirical value is inserted. | “For a valid policy \(\pi\), the following identity holds …” | The first term is demonstrated recoverable advantage. |
| C8 | No valid empirical router percentage is available in release v1. | Contract gate; negative leakage tests | `named_policy.enabled=false`; output schema contains no `q`, gap-share, recovery, or router-performance fields. | “We do not estimate a learned-router gap in this release.” | Substituting post-hoc per-query argmax, global best on the same evaluation set, zero, or mean accuracy for `q`. |
| C9 | The released result is reproducible from bound logical inputs. | E0, E10 | Run A/B canonical outputs are byte-identical; receipts bind contract/input/code/scorer/output; no silent fallback or partial output. | “The canonical outputs reproduce byte-for-byte under the release environment.” | The original model generations are reproducible when historical model/tokenizer revisions are missing. |
| C10 | Findings are conditional fixed-case measurements. | Design disclosure; all experiments | No cross-benchmark average; no query/model-population interval; historical-pilot dependence disclosed. | “Results are conditional on these three archived benchmark/model/scorer systems.” | Generalization to arbitrary benchmarks, models, routers, or deployments. |

## Experiment output obligations

| Experiment | Must output | Must not output |
|---|---|---|
| E0 | Input/contract identity checks and stable error codes | Repaired, inferred, or silently transposed axes |
| E1 | Per benchmark × scorer: empirical marginals, product union, ceiling, absolute premium, paired diagnostic | Cross-scorer averages, router percentages, copied historical headline values |
| E2 | Equal-weight averages of per-query Fréchet union/premium endpoints and identification width | A promised per-query output file, “actual coupling” verdict, or correlation-based coupling claims |
| E3 | All bitmask-ordered subpools, stratified summaries, invariant checks | p-values, confidence intervals, or model-population inference over subsets |
| E4 | Exact memberships and results for every fixed/leave-group pool | Outcome-selected one-per-family representatives |
| E5 | Every frozen permutation × `k` result plus descriptive summaries | Selected favorable permutation or confidence language |
| E10 | Canonical result files, stable receipts, deterministic tables/figures | Host/time/path/private-review fields in scientific outputs |

## Claims removed from the withdrawn version

The following are not repairable by wording alone and are outside the v1
release contract:

- a generic ordering \(O_{\mathrm{repro}}\le O_{\mathrm{agg}}\le O_{\mathrm{exp}}\);
- `12–36% of the routing gap` without a valid named policy;
- `recoverable specialist advantage`, `best-of-K recoverability`,
  \(\Delta^{\mathrm{know}}\), or \(\Delta^{\mathrm{guess}}\);
- same-index or same-seed union as the product or natural coupling;
- query bootstrap or the old variance gate as decoding uncertainty;
- outcome-selected one-per-lineage and localization as confirmatory robustness;
- any statement that the old public artifacts reproduce every headline result.

If a future independently sealed, out-of-sample policy is added, it requires a
new contract and review snapshot. It is not an optional switch in this one.

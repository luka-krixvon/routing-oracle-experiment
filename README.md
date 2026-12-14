# What Does a Routing Oracle Measure Under Stochastic Decoding?

## Coupling, Scorer Choice, and Single-Commit Ceilings

**Published in Transactions on Machine Learning Research (12/2026).** The
published version is on
[OpenReview](https://openreview.net/forum?id=4AcZwTNDJq); the
[arXiv record](https://arxiv.org/abs/2607.03436) is the preprint-series entry.
A [video summary](https://youtu.be/k78QqQo13PY) of the paper is on YouTube.
**Release v2.0.0 adds the analysis implementation** that produced the
paper's numbers, in [`release_analysis/`](release_analysis/).

> **Start with the dated materials below.** The top-level `src/`, `scripts/`,
> `configs/`, `tests/`, figures, and runner scripts are preserved legacy
> material. They are **not the implementation or reproduction entry point for
> the current manuscript**. The earlier README's scientific framing and
> headline claims have been superseded.

## Current materials

| File | Purpose |
|---|---|
| [Author-named preprint](releases/2026-09-27/routing-oracle-preprint.pdf) | Review-stage manuscript of 27 September 2026, including the retrospective policy illustration and limited human check. The published TMLR version supersedes it. |
| [Manuscript source](releases/2026-09-27/routing-oracle-source.zip) | LaTeX source, bibliography, and manuscript assets; **not analysis source code**. |
| [Numerical evidence](releases/2026-09-27/routing-oracle-evidence.zip) | Byte-identical copy of the anonymous supplementary evidence submitted with the revision. |
| [SHA-256 checksums](releases/2026-09-27/SHA256SUMS) | File-integrity checks for the dated artifacts. |
| [Release notes and evidence boundaries](releases/2026-09-27/README.md) | Contents, preserved-version status, verification, and limitations. |

The evidence ZIP has SHA-256
`8cc507cb7eef5b4b8559ba11f17889ee9921ac4bf3c5a42adadf05faa6c3badf`.
Its original documentation and manifests are intentionally preserved.
Preparation-time status labels and the anonymous manuscript's PDF binding
inside that ZIP describe the archived submission package, not the current
author-named PDF. Use the dated release notes and outer checksums for the
public artifacts.

## Analysis source (v2.0.0)

[`release_analysis/`](release_analysis/) is the fixed-tensor analysis
implementation used for the paper: the tree that passed the pre-execution
review and produced the canonical Run-A results, with one post-review change.
Two internal identifiers (a local account name and a host name) were removed
from the identity-scanner denylist `release/release_policy_v1.json`, and that
file's entry in the 72-entry source manifest
(`release/source_manifest_v1.json`, SHA-256
`8c43e2a8d40e5ba762b6a0f37a47e52b35225bbc90334ffbc81b67827968f909`)
was updated. The other 71 files are byte-identical to the reviewed tree. The
canonical results still record the reviewed manifest (SHA-256
`95a01ca64684e57edcfcd8d892686a86ee1086d822681ff815e4e7d8efb39fe6`), which
differs from the shipped manifest only in that entry. The directory also
contains the frozen input views, the canonical results (`results/run-a`) and a
pinned container
(`Dockerfile`, hash-locked `requirements.lock`, Python 3.12).

Checks that anyone can run (verified for this release on Linux, x86-64):

```bash
cd release_analysis
docker build --platform linux/amd64 -t routing-oracle-audit .
# full test suite (190 tests)
docker run --rm --network none --read-only --tmpfs /tmp \
  -v "$PWD":/workspace/release_analysis:ro --entrypoint python routing-oracle-audit \
  -I -B -c "import sys; sys.path.insert(0, '/workspace/release_analysis/src'); import pytest; raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider']))"
# verify that all 72 source files match the shipped manifest
docker run --rm --network none --read-only --tmpfs /tmp \
  -v "$PWD":/workspace/release_analysis:ro routing-oracle-audit validate-candidate
```

The formal `run`, `verify-output` and `compare-outputs` commands are
fail-closed: they also require the private review snapshot, review report
and authorization receipt held in the operator record, so third parties
cannot execute them. Before the denylist change above, the author re-ran
`verify-output` on the reviewed tree, which recomputes every canonical output
from the frozen tensors; it returned `AUTHORIZED_RECOMPUTATION_VERIFIED`.
Because the shipped manifest now differs from the reviewed one, these
authorization-bound commands no longer accept the shipped tree. The frozen tensors are public,
so the reported numbers can also be recomputed independently.
`release_analysis/LICENSE.anonymous` is the reviewed copy of the MIT license
with the anonymous copyright line used during double-blind review; the
repository [LICENSE](LICENSE) applies to the released code.

## What the current paper contributes

- **A coupling-aware measurement contract.** A policy that commits to one
  model before seeing its response and a hindsight any-correct union are
  different decision classes. Marginal model success probabilities identify
  a sharp interval for the union; a product union additionally names a
  cross-model independence assumption. The contract separates the
  single-commit ceiling, coupling, scorer, model pool, response budget, and
  finite-draw estimation.
- **A fixed-archive audit.** Frozen correctness tensors cover 11 open models,
  30 archived responses per query–model cell, 500 GSM8K queries, 500 MATH-500
  queries, and 198 GPQA-Diamond queries. The audit reports every retained
  scorer channel, all 2,047 nonempty model subpools, fixed-pool checks, and
  eight frozen finite-draw paths. These are sensitivity analyses of a fixed
  archive, not confidence intervals or population estimates.
- **A retrospective held-out policy illustration.** A separate MATH-500
  300/100/100 train/tune/evaluation procedure instantiates the matched
  policy-specific decomposition. Evaluation scores were excluded from
  fitting, tuning, and prediction, but the archive had been inspected
  historically. The illustration does not establish new-data
  generalization, a routing improvement, or a deployable policy.
- **A limited reference-based human check.** Two initial judgments were
  obtained for each of 30 GSM8K and 30 GPQA-Diamond response cells. Definite
  two-person consensus covered 26/30 and 11/30 cells, respectively, and
  agreed with the frozen scorer on those subsets. The remaining 4 and 19
  cells stay undetermined. This is not archive-wide scorer validation,
  independent verification of benchmark references, or validation of other
  scorer channels.

The study does not re-evaluate external routing benchmarks' published
numbers. Its results are conditional on the declared archive, scorer,
pool, coupling, and decision class. They are not a current leaderboard,
an equal-cost routing gain, or a guarantee of attainable routing headroom.
The GSM8K and GPQA display scorers were developed after limited output
inspection; the later human check does not remove that exposure.

## What can be checked, and what is not released

The evidence contains frozen score tensors and their identities, numerical
contracts, canonical Run-A results, hash records, separate revision outputs,
and aggregate human-check material. These support independent checks of
reported score-tensor-to-result arithmetic and evidence bindings.

Release v2.0.0 adds the analysis implementation, its tests and a pinned
runtime environment (see [Analysis source](#analysis-source-v200)). It is
still **not a complete end-to-end reproducibility release**: it does not
provide the private review and authorization records, historical raw model
responses, or a reusable generation-to-scoring pipeline. The LaTeX source
ZIP builds the manuscript. The preserved top-level legacy code is not a
substitute for `release_analysis/`.

Individual human returns, explanations, participant identities, and consent
records are not publicly released. Only aggregate counts, documentation,
and the historical judgment rules are included; they cannot reproduce
case-level human judgments or independently establish contributor expertise
or independence.

## Legacy material

Earlier code, figures, and documentation remain available for historical
reference. Existing Git history and tags are retained. For the previous
documentation and its original context, use the
[legacy README at commit `0304028`](https://github.com/luka-krixvon/routing-oracle-experiment/blob/0304028d5ad721af96f4cc97fca10f8490126133/README.md).

Do not use that legacy README's claims, figures, or execution instructions
as documentation for the September 2026 manuscript.

## Citation

> Teng-Ruei Chen. 2026. *What Does a Routing Oracle Measure Under Stochastic
> Decoding? Coupling, Scorer Choice, and Single-Commit Ceilings.*
> Transactions on Machine Learning Research. https://openreview.net/forum?id=4AcZwTNDJq

```bibtex
@article{chen2026what,
  title={What Does a Routing Oracle Measure Under Stochastic Decoding? Coupling, Scorer Choice, and Single-Commit Ceilings},
  author={Teng-Ruei Chen},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=4AcZwTNDJq}
}
```

[CITATION.cff](CITATION.cff) carries the same reference. The
[arXiv record](https://arxiv.org/abs/2607.03436) is the preprint-series
entry.

## Licensing

The [MIT license](LICENSE) covers the repository's code, including the
legacy code and the analysis implementation in `release_analysis/`; it is
not a blanket license for the manuscript, evidence, model weights, or
third-party benchmark content. This update does not relicense
third-party material. Applicable upstream rights and terms remain in force.

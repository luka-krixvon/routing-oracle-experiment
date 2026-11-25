# Routing-oracle fixed-tensor analysis

Status: **CANDIDATE_SPECIFICATION — no formal result is authorized by the contract alone**

This directory is a clean, isolated implementation of the fixed-tensor audit.
It does not import, patch, or silently reuse pre-existing `src/`, `scripts/`,
figures, result JSON, or paper prose.

The release studies a narrow question:

> For a fixed benchmark, fixed model pool, retained scorer, and archived set of
> repeated responses, how much larger is the empirical product-coupling
> one-draw union than the empirical clairvoyant single-commit ceiling, and how
> sensitive is that measurement to scorer, coupling, finite draw count, and
> pool composition?

The study is a historical-pilot-informed retrospective fixed-tensor
measurement audit. It is not a fresh TRAIN/EVAL experiment, a de novo
preregistration, a learned-router evaluation, or a confidence statement about
new benchmarks, models, or deployments.

## Binding decisions

- The headline quantity is an absolute empirical product-coupling premium in
  probability points. It is not a percentage of an unnamed routing gap.
- Product coupling is a named counterfactual reference. Same-index model draws
  are reported only as an engineering-pairing diagnostic.
- Every retained scorer channel is reported. A favorable channel may not be
  selected after observing the premium.
- The named-policy path is disabled because no independently selected or
  cross-fitted policy artifact currently satisfies the evaluation contract.
- Finite-`k` and model-subpool results are sensitivity analyses, not confidence
  intervals or samples from a model population.
- Formal execution is blocked until an external static review is adjudicated
  and an out-of-band-hash-pinned authorization receipt binds the unchanged
  contract, reviewed source manifest, exact review snapshot/report, and later
  frozen-input manifest.
- All formal tests and analyses will run on the designated VM. No scientific
  result is created in this pre-review phase.

## Review-first workflow

1. Freeze the rationale, claim matrix, contract, exact reviewed-path set,
   schemas, implementation, tests, lockfile, container, and private release
   policy.
2. Build and verify `release/source_manifest_v1.json` from that exact path set.
3. Build a static-review snapshot. The future frozen-input directory must be
   absent or empty; the snapshot contains only its expected manifest ID/path
   gate and explicitly contains no formal results.
4. Ask Claude Code to perform a read-only adversarial review of the exact
   snapshot bytes. Its report trailer must bind the snapshot ID and SHA-256.
5. Adjudicate every P0/P1 issue. If any reviewed byte changes, discard the old
   verdict and repeat steps 1–4; the contract never authorizes itself.
6. On the VM, rebuild the dependency-only image from this frozen context and
   run the complete test suite with the reviewed tree mounted at
   `/workspace/release_analysis`. The application is imported from that mount,
   not from a second copy installed inside the image. Python starts with
   `-I -B`; the reviewed `src/` and `tests/` roots are closed-world, so an
   extra `sitecustomize.py`, `conftest.py`, bytecode cache, symlink, or special
   node is fatal.
7. Still on the VM, build the three frozen input views from the exact declared
   source/evidence/raw-response files. This computes no headline metric.
8. Build an authorization receipt that additionally binds the resulting frozen
   input manifest. Record its SHA-256 in a separate operator-controlled
   adjudication record before running the analysis.
9. Run A, independently verify it by full frozen-tensor recomputation, freeze
   the anonymous allowlist, build and verify the anonymous ZIP, then perform a
   clean network-disabled run B, verify B, and compare every canonical output
   byte.

`verify-output`, `compare-outputs`, `build-anonymous`, and `verify-anonymous`
all require the same four private authorization arguments as the formal run:

```text
--review-snapshot PRIVATE_SNAPSHOT.json
--review-report PRIVATE_REPORT.md
--authorization PRIVATE_AUTHORIZATION.json
--expected-authorization-sha256 OUT_OF_BAND_SHA256
```

The exact post-authorization order is:

```text
routing-oracle-audit run ... --output results/run-a
routing-oracle-audit verify-output ... --output results/run-a
routing-oracle-audit build-anonymous ... \
  --canonical-output results/run-a --output routing-oracle-supplement.zip
routing-oracle-audit verify-anonymous ... \
  --canonical-output results/run-a --bundle routing-oracle-supplement.zip
routing-oracle-audit run ... --output results/run-b
routing-oracle-audit verify-output ... --output results/run-b
routing-oracle-audit compare-outputs ... \
  --first results/run-a --second results/run-b
```

Here `...` denotes exactly the four private arguments above (and, for `run`,
its already documented output arguments). It must not be replaced by a second
policy, allowlist, source manifest, or authorization.

The external report and outer authorization hash are integrity and anti-mixup
controls under a trusted-operator process. They are not a reviewer digital
signature, proof of reviewer identity or independence, or a trusted timestamp.
Likewise, `formal_results_present=false` is a process assertion bound to the
snapshot bytes, not a cryptographic proof about all files that ever existed.

The scientific rationale is in `EXPERIMENT_RATIONALE.md`; the exact mapping
from claims to evidence is in `CLAIM_TO_EXPERIMENT_MATRIX.md`; the executable
candidate contract is in `configs/analysis_contract_v1.json`.

## Release boundary

The static-review tree is private: its denylist deliberately contains author
aliases and machine identifiers so the scanner can remove them. It must never
be uploaded as the double-blind supplement.

The eventual anonymous supplement is built from an exact frozen allowlist and
a reviewed private policy. Every allowlisted byte must be either a reviewed
source-manifest entry, a verified frozen-input artifact, or a canonical output
that just passed authorization-aware full replay. The public ZIP manifest
binds the frozen allowlist hash and a generic scanner-profile ID. It
deliberately omits the raw hash of the private identity denylist, because that
would be an offline dictionary commitment to author aliases. The private
policy's exact bytes remain bound by the private source/review authorization.
The verifier reconstructs the canonical ZIP bytes. It will
exclude author identity, personal URLs, Git history, hostnames, IP addresses,
absolute paths, private review notes, and environment receipts. Author-facing
review reports remain outside this directory. `CITATION.cff` and named GitHub
metadata are added only after double-blind review ends.

The identity scanner is deterministic defense in depth, not a mathematical
proof of anonymity. Human inspection of the final allowlist and ZIP remains a
release gate.

`release/anonymous_allowlist_v1.json` is intentionally absent from the static
source manifest: it can become `FROZEN` only after a canonical output passes
authorization-aware replay. Its entries are nevertheless restricted by the
provenance gate above; it cannot introduce an arbitrary post-review claim.
The frozen entries themselves must already be unique and lexicographically
ordered by logical path; input order is part of the exact bound control bytes
and is never silently normalized.

## VM container protocol

Build the reviewed dependency image from `release_analysis/` as the Docker
context, record the resulting immutable image digest, and use only read-only
mounts for source/config/schema/private authorization material. Before pytest,
run `validate-candidate` against that same mount. Run pytest with isolated
Python, automatic third-party plugin loading disabled, and the reviewed tests
as the configuration boundary:

```text
docker run --rm --network none --read-only \
  -v REVIEWED_RELEASE_ANALYSIS:/workspace/release_analysis:ro \
  IMAGE_DIGEST validate-candidate

docker run --rm --network none --read-only \
  -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  -v REVIEWED_RELEASE_ANALYSIS:/workspace/release_analysis:ro \
  --entrypoint python IMAGE_DIGEST -I -B -c \
  "import sys; sys.path.insert(0,'/workspace/release_analysis/src'); import pytest; raise SystemExit(pytest.main(['-c','/workspace/release_analysis/pyproject.toml','--confcutdir=/workspace/release_analysis/tests','/workspace/release_analysis/tests']))"
```

Writable frozen-input and result locations must be separate, initially empty
nested mounts; the enclosing reviewed tree remains read-only. Run B uses a
fresh result mount, `--network none`, the same image digest and authorization,
and no access to run A's result mount. The comparison proves byte identity of
the two directories; the operator's VM receipt, not the comparison function,
records that B was independently executed rather than copied.

## Current non-results

This directory intentionally contains no `results/reference/` headline output.
Historical numbers elsewhere in the repository are forensic inputs, not
release results, and may not be copied into the paper until the VM gates pass.

# Static-review scope

The immutable contract status is `CANDIDATE_SPECIFICATION`. Static review
occurs before any formal VM result is generated; the contract alone can never
authorize a run.

The review snapshot may include only:

- experiment rationale and claim matrix;
- analysis/release contracts and JSON schemas;
- isolated source code;
- synthetic and negative tests;
- dependency lock and container definition;
- private anonymous-package policy and identity scanner; and
- exact reviewed-path control plus content-hash manifest.

The snapshot contains only the future input gate's expected manifest ID and
logical path. No frozen-input manifest, normalized tensor, or other artifact
may exist in that future input directory at static-review time.

The materialized review tree must contain exactly the manifest-listed bytes
under `src/` and `tests/`. Unlisted source, bytecode caches, `sitecustomize`,
pytest `conftest`, symlinks, and special filesystem nodes are out of scope and
must cause the snapshot or VM preflight to fail rather than being ignored.

It must state `formal_results_present=false`. It must not include legacy
headlines, reference results, paper tables/figures, private environment
receipts, or review correspondence. The static-review tree itself is private,
not anonymous: its scanner policy may contain author aliases and machine
identifiers solely as denylist controls. It must not be submitted as the TMLR
supplement.

The reviewer is asked to inspect only. The reviewer must not edit code, run a
formal experiment, use a GPU, commit, push, or publish. Findings must identify
file and line, violated contract, a concrete counterexample, missing test,
minimal fix, and possible headline impact.

The reviewer writes its report outside `release_analysis/`. A positive static
verdict means only that Codex may adjudicate the review and issue a separate,
out-of-band-hash-pinned authorization receipt. It does not certify the
mathematics, inputs, or future results.

The report's final three nonempty lines must state the exact snapshot ID, exact
snapshot SHA-256, and `FINAL_VERDICT: READY_FOR_VM`. The outer authorization
hash is an operator-controlled integrity and anti-mixup pin. It is not a
digital signature, reviewer-identity proof, independence proof, or trusted
timestamp.

Any source, contract, schema, fixture, dependency, container, or packaging
change after the snapshot invalidates the verdict and requires a new source
manifest, snapshot, review, adjudication, and authorization receipt.

The public anonymous bundle must not contain this report, snapshot,
authorization, private policy, or a raw hash commitment to the private
identity denylist. Those private controls are required at build/verification
time but remain outside double-blind artifacts.

# Changelog

- Candidate validation now reports `CANDIDATE_ONLY`, and a source manifest is
  published only after its in-memory payload passes the complete source-tree
  verification gate.
- Python source and test roots now use a closed-world reviewed path check;
  isolated container startup ignores `PYTHONPATH`, and frozen-input building
  verifies the reviewed source and loaded package before normalization.
- Anonymous packaging now uses read-once controls, privacy-safe failure text,
  scans logical and NPZ-member paths plus NPY headers, rejects SVG style
  attributes, and omits the private identity-denylist hash from public metadata.
- Output verification, byte comparison, and anonymous packaging now require
  the same private, out-of-band-hash-confirmed review authorization used by the
  runner; the private review material is not serialized into public outputs.
- E1/E3/E4/E5 now receive the same contract-declared scientific tolerance
  explicitly, and a four-model integer-count oracle guards the product-union
  formula independently of the production expression.
- Frozen anonymous allowlists must now arrive in canonical lexicographic path
  order, resolving the conflict between exact allowlist-byte binding and ZIP
  order-insensitivity.

## 0.1.0 — static-review candidate

- Isolated the replacement analysis from every legacy runner and result.
- Defined the fixed-tensor empirical product-coupling estimand.
- Disabled empirical named-policy and router-gap outputs.
- Bound all retained scorer channels, canonical axes, fixed pools, exact
  subpools, and finite-`k` permutations in one candidate contract.
- Added fail-closed schemas and a review-before-VM gate.
- Bound every external review report to the exact snapshot ID and digest, and
  bound the later frozen-input manifest in a separate authorization receipt.
- Made the container execute the reviewed mounted source rather than an
  installed duplicate.
- Added full output recomputation, deterministic ZIP reconstruction, and exact
  policy/allowlist binding to the independent verifiers.

No formal scientific result is included in this version.

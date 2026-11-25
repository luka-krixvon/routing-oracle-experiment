"""Internal data returned by the complete formal-run trust-chain verifier."""

from __future__ import annotations

from dataclasses import dataclass, field


_VERIFIED_AUTHORIZATION_SEAL = object()


@dataclass(frozen=True, slots=True)
class VerifiedRunAuthorization:
    """Hashes proven together by :func:`verify_review_authorization`.

    Scientific loaders accept this value only after the verifier has checked
    the immutable contract, source manifest, review snapshot, external report,
    authorization receipt, and caller-supplied outer receipt digest.
    """

    authorization_id: str
    authorization_sha256: str
    contract_id: str
    contract_sha256: str
    source_manifest_id: str
    source_manifest_sha256: str
    input_manifest_id: str
    input_manifest_sha256: str
    review_snapshot_id: str
    review_snapshot_sha256: str
    external_review_report_sha256: str
    verdict: str
    contract_payload: bytes = field(repr=False)
    source_manifest_payload: bytes = field(repr=False)
    input_manifest_payload: bytes = field(repr=False)
    _verification_seal: object = field(repr=False, compare=False)

    @property
    def was_verified_in_process(self) -> bool:
        """Distinguish verifier output from an arbitrary look-alike dataclass."""

        return self._verification_seal is _VERIFIED_AUTHORIZATION_SEAL

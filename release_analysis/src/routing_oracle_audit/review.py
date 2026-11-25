"""Hash-bound external-review snapshot and VM-authorization verification."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .authorization_types import (
    VerifiedRunAuthorization,
    _VERIFIED_AUTHORIZATION_SEAL,
)
from .canonical import canonical_json_bytes, sha256_bytes
from .contract import load_strict_json_bytes, validate_json_schema
from .errors import ContractValidationError


_FINAL_VERDICT_PREFIX = "FINAL_VERDICT:"
_READY_VERDICT = "READY_FOR_VM"
_SNAPSHOT_ID_PREFIX = "REVIEW_SNAPSHOT_ID:"
_SNAPSHOT_SHA256_PREFIX = "REVIEW_SNAPSHOT_SHA256:"


def _read_once(path: Path, *, code: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ContractValidationError(code, "A required review artifact is invalid.")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ContractValidationError(
            code, "A required review artifact cannot be read."
        ) from exc


def _load_json_payload(payload: bytes, *, code: str) -> Mapping[str, Any]:
    value = load_strict_json_bytes(
        payload,
        error_type=ContractValidationError,
        error_code=code,
    )
    if not isinstance(value, Mapping):
        raise ContractValidationError(code, "A review artifact must be a JSON object.")
    return value


def _require_snapshot_bound_ready_report(
    report_bytes: bytes,
    *,
    snapshot_id: str,
    snapshot_sha256: str,
) -> None:
    """Require a final verdict trailer that names the exact reviewed snapshot."""

    try:
        report_text = report_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ContractValidationError(
            "REVIEW_REPORT_ENCODING_INVALID",
            "The external review report must be strict UTF-8 text.",
        ) from exc
    final_lines = [line.strip() for line in report_text.splitlines() if line.strip()]
    expected_verdict = f"{_FINAL_VERDICT_PREFIX} {_READY_VERDICT}"
    if not final_lines or final_lines[-1] != expected_verdict:
        raise ContractValidationError(
            "REVIEW_REPORT_VERDICT_MISSING",
            "The external review report does not end in the required ready verdict.",
        )
    expected_binding = (
        f"{_SNAPSHOT_ID_PREFIX} {snapshot_id}",
        f"{_SNAPSHOT_SHA256_PREFIX} {snapshot_sha256}",
    )
    if len(final_lines) < 3 or tuple(final_lines[-3:-1]) != expected_binding:
        raise ContractValidationError(
            "REVIEW_REPORT_SNAPSHOT_BINDING_MISMATCH",
            "The external review report does not bind the exact reviewed snapshot.",
        )


def build_review_snapshot(
    *,
    snapshot_id: str,
    contract_id: str,
    contract_logical_path: str,
    contract_bytes: bytes,
    source_manifest_id: str,
    source_manifest_logical_path: str,
    source_manifest_bytes: bytes,
    input_manifest_id: str,
    input_manifest_logical_path: str,
) -> dict[str, Any]:
    """Build the immutable pre-review snapshot without formal results."""

    return {
        "schema_version": "routing-oracle.review-snapshot.v1",
        "snapshot_id": snapshot_id,
        "formal_results_present": False,
        "contract": {
            "contract_id": contract_id,
            "logical_path": contract_logical_path,
            "sha256": sha256_bytes(contract_bytes),
        },
        "source_manifest": {
            "manifest_id": source_manifest_id,
            "logical_path": source_manifest_logical_path,
            "sha256": sha256_bytes(source_manifest_bytes),
        },
        "input_manifest_gate": {
            "status": "NOT_PRESENT_AT_STATIC_REVIEW",
            "manifest_id": input_manifest_id,
            "logical_path": input_manifest_logical_path,
        },
    }


def build_review_authorization(
    *,
    authorization_id: str,
    review_snapshot: Mapping[str, Any],
    review_snapshot_bytes: bytes,
    external_review_report_bytes: bytes,
    input_manifest_id: str,
    input_manifest_logical_path: str,
    input_manifest_bytes: bytes,
) -> dict[str, Any]:
    """Build the post-input authorization receipt without self-hashing it."""

    expected_snapshot_bytes = canonical_json_bytes(dict(review_snapshot))
    if review_snapshot_bytes != expected_snapshot_bytes:
        raise ContractValidationError(
            "REVIEW_SNAPSHOT_BYTES_MISMATCH",
            "The review snapshot mapping differs from its canonical bytes.",
        )
    if review_snapshot.get("formal_results_present") is not False:
        raise ContractValidationError(
            "REVIEW_SNAPSHOT_CONTAINS_RESULTS",
            "The authorization must be built from a result-free review snapshot.",
        )
    review_snapshot_sha256 = sha256_bytes(review_snapshot_bytes)
    _require_snapshot_bound_ready_report(
        external_review_report_bytes,
        snapshot_id=str(review_snapshot["snapshot_id"]),
        snapshot_sha256=review_snapshot_sha256,
    )
    return {
        "schema_version": "routing-oracle.review-authorization.v1",
        "authorization_id": authorization_id,
        "status": "AUTHORIZED_FOR_VM",
        "verdict": _READY_VERDICT,
        "formal_results_present": False,
        "adjudication_status": "ALL_P0_P1_RESOLVED",
        "contract": dict(review_snapshot["contract"]),
        "source_manifest": dict(review_snapshot["source_manifest"]),
        "input_manifest": {
            "manifest_id": input_manifest_id,
            "logical_path": input_manifest_logical_path,
            "sha256": sha256_bytes(input_manifest_bytes),
        },
        "review_snapshot": {
            "snapshot_id": review_snapshot["snapshot_id"],
            "sha256": review_snapshot_sha256,
        },
        "external_review_report_sha256": sha256_bytes(external_review_report_bytes),
    }


def verify_review_authorization(
    *,
    contract_path: Path,
    contract_logical_path: str,
    source_manifest_path: Path,
    source_manifest_logical_path: str,
    input_manifest_path: Path,
    input_manifest_logical_path: str,
    review_snapshot_path: Path,
    review_snapshot_schema_path: Path,
    external_review_report_path: Path,
    authorization_path: Path,
    authorization_schema_path: Path,
    expected_authorization_sha256: str,
) -> VerifiedRunAuthorization:
    """Verify the complete external trust chain and return a bound token.

    ``expected_authorization_sha256`` is the deliberately out-of-band root.  It
    must be supplied by the operator from the adjudication record; the receipt
    cannot authorize itself by embedding its own digest.
    """

    if (
        not isinstance(expected_authorization_sha256, str)
        or len(expected_authorization_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_authorization_sha256)
    ):
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_EXPECTED_HASH_INVALID",
            "The outer authorization SHA-256 must be an exact lowercase digest.",
        )

    contract_bytes = _read_once(contract_path, code="REVIEW_CONTRACT_READ_ERROR")
    source_manifest_bytes = _read_once(
        source_manifest_path, code="REVIEW_SOURCE_MANIFEST_READ_ERROR"
    )
    input_manifest_bytes = _read_once(
        input_manifest_path, code="REVIEW_INPUT_MANIFEST_READ_ERROR"
    )
    snapshot_bytes = _read_once(
        review_snapshot_path, code="REVIEW_SNAPSHOT_READ_ERROR"
    )
    report_bytes = _read_once(
        external_review_report_path, code="REVIEW_REPORT_READ_ERROR"
    )
    authorization_bytes = _read_once(
        authorization_path, code="REVIEW_AUTHORIZATION_READ_ERROR"
    )
    snapshot_schema_bytes = _read_once(
        review_snapshot_schema_path, code="REVIEW_SNAPSHOT_SCHEMA_READ_ERROR"
    )
    authorization_schema_bytes = _read_once(
        authorization_schema_path, code="REVIEW_AUTHORIZATION_SCHEMA_READ_ERROR"
    )

    authorization_sha256 = sha256_bytes(authorization_bytes)
    if authorization_sha256 != expected_authorization_sha256:
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_HASH_MISMATCH",
            "The authorization receipt does not match the outer trusted digest.",
        )
    snapshot = _load_json_payload(snapshot_bytes, code="REVIEW_SNAPSHOT_JSON_INVALID")
    authorization = _load_json_payload(
        authorization_bytes, code="REVIEW_AUTHORIZATION_JSON_INVALID"
    )
    snapshot_schema = _load_json_payload(
        snapshot_schema_bytes, code="REVIEW_SNAPSHOT_SCHEMA_INVALID"
    )
    authorization_schema = _load_json_payload(
        authorization_schema_bytes, code="REVIEW_AUTHORIZATION_SCHEMA_INVALID"
    )
    validate_json_schema(
        snapshot,
        snapshot_schema,
        error_type=ContractValidationError,
        error_code="REVIEW_SNAPSHOT_SCHEMA_MISMATCH",
    )
    validate_json_schema(
        authorization,
        authorization_schema,
        error_type=ContractValidationError,
        error_code="REVIEW_AUTHORIZATION_SCHEMA_MISMATCH",
    )

    if snapshot["formal_results_present"] is not False:
        raise ContractValidationError(
            "REVIEW_SNAPSHOT_CONTAINS_RESULTS",
            "The reviewed snapshot must predate every formal result.",
        )
    if authorization["formal_results_present"] is not False:
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_CONTAINS_RESULTS",
            "The authorization must bind a result-free review snapshot.",
        )

    contract = _load_json_payload(contract_bytes, code="REVIEW_CONTRACT_JSON_INVALID")
    source_manifest = _load_json_payload(
        source_manifest_bytes, code="REVIEW_SOURCE_MANIFEST_JSON_INVALID"
    )
    input_manifest = _load_json_payload(
        input_manifest_bytes, code="REVIEW_INPUT_MANIFEST_JSON_INVALID"
    )
    contract_sha256 = sha256_bytes(contract_bytes)
    source_manifest_sha256 = sha256_bytes(source_manifest_bytes)
    input_manifest_sha256 = sha256_bytes(input_manifest_bytes)
    review_snapshot_sha256 = sha256_bytes(snapshot_bytes)
    if snapshot["contract"] != {
        "contract_id": contract["contract_id"],
        "logical_path": contract_logical_path,
        "sha256": contract_sha256,
    }:
        raise ContractValidationError(
            "REVIEW_SNAPSHOT_CONTRACT_MISMATCH",
            "The review snapshot does not bind the exact immutable contract.",
        )
    if snapshot["source_manifest"] != {
        "manifest_id": source_manifest["manifest_id"],
        "logical_path": source_manifest_logical_path,
        "sha256": source_manifest_sha256,
    }:
        raise ContractValidationError(
            "REVIEW_SNAPSHOT_SOURCE_MISMATCH",
            "The review snapshot does not bind the exact source manifest.",
        )
    if contract["source_manifest"]["logical_path"] != source_manifest_logical_path:
        raise ContractValidationError(
            "REVIEW_SOURCE_LOGICAL_PATH_MISMATCH",
            "The reviewed source-manifest path differs from the contract.",
        )
    expected_input_gate = {
        "status": "NOT_PRESENT_AT_STATIC_REVIEW",
        "manifest_id": contract["input_manifest"]["manifest_id"],
        "logical_path": input_manifest_logical_path,
    }
    if (
        contract["input_manifest"]["logical_path"] != input_manifest_logical_path
        or snapshot["input_manifest_gate"] != expected_input_gate
    ):
        raise ContractValidationError(
            "REVIEW_INPUT_GATE_MISMATCH",
            "The static-review snapshot does not declare the contract's later input gate.",
        )
    if authorization["contract"] != snapshot["contract"]:
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_CONTRACT_MISMATCH",
            "The authorization does not bind the reviewed contract.",
        )
    if authorization["source_manifest"] != snapshot["source_manifest"]:
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_SOURCE_MISMATCH",
            "The authorization does not bind the reviewed source manifest.",
        )
    if authorization["input_manifest"] != {
        "manifest_id": input_manifest["manifest_id"],
        "logical_path": input_manifest_logical_path,
        "sha256": input_manifest_sha256,
    }:
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_INPUT_MISMATCH",
            "The authorization does not bind the exact frozen-input manifest.",
        )
    if (
        input_manifest["manifest_id"] != contract["input_manifest"]["manifest_id"]
        or input_manifest.get("status") != "FROZEN"
    ):
        raise ContractValidationError(
            "REVIEW_INPUT_MANIFEST_NOT_FROZEN",
            "Formal authorization requires the declared frozen-input manifest.",
        )
    if authorization["review_snapshot"] != {
        "snapshot_id": snapshot["snapshot_id"],
        "sha256": review_snapshot_sha256,
    }:
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_SNAPSHOT_MISMATCH",
            "The authorization does not bind the exact review snapshot.",
        )
    report_sha256 = sha256_bytes(report_bytes)
    if authorization["external_review_report_sha256"] != report_sha256:
        raise ContractValidationError(
            "REVIEW_REPORT_HASH_MISMATCH",
            "The external review report differs from the authorized bytes.",
        )
    _require_snapshot_bound_ready_report(
        report_bytes,
        snapshot_id=str(snapshot["snapshot_id"]),
        snapshot_sha256=review_snapshot_sha256,
    )
    if (
        authorization["status"] != "AUTHORIZED_FOR_VM"
        or authorization["verdict"] != _READY_VERDICT
        or authorization["adjudication_status"] != "ALL_P0_P1_RESOLVED"
    ):
        raise ContractValidationError(
            "REVIEW_AUTHORIZATION_NOT_READY",
            "The external review has not authorized a formal VM run.",
        )

    return VerifiedRunAuthorization(
        authorization_id=str(authorization["authorization_id"]),
        authorization_sha256=authorization_sha256,
        contract_id=str(contract["contract_id"]),
        contract_sha256=contract_sha256,
        source_manifest_id=str(source_manifest["manifest_id"]),
        source_manifest_sha256=source_manifest_sha256,
        input_manifest_id=str(input_manifest["manifest_id"]),
        input_manifest_sha256=input_manifest_sha256,
        review_snapshot_id=str(snapshot["snapshot_id"]),
        review_snapshot_sha256=review_snapshot_sha256,
        external_review_report_sha256=report_sha256,
        verdict=_READY_VERDICT,
        contract_payload=contract_bytes,
        source_manifest_payload=source_manifest_bytes,
        input_manifest_payload=input_manifest_bytes,
        _verification_seal=_VERIFIED_AUTHORIZATION_SEAL,
    )


def canonical_review_snapshot_bytes(snapshot: Mapping[str, Any]) -> bytes:
    """Expose the one permitted byte encoding for a review snapshot."""

    return canonical_json_bytes(dict(snapshot))

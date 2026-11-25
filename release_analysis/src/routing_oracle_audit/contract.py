"""Strict JSON-schema and cross-field validation for the analysis contract."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from .authorization_types import VerifiedRunAuthorization
from .canonical import (
    compact_canonical_json_bytes,
    sha256_bytes,
)
from .errors import AuditError, ContractValidationError, InputValidationError


_ErrorT = TypeVar("_ErrorT", bound=AuditError)
_BENCHMARK_ORDER = ("gsm8k", "math500", "gpqa_diamond")
_EXPERIMENT_ORDER = ("E0", "E1", "E2", "E3", "E4", "E5", "E10")


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-standard numeric token {token!r} is forbidden.")


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object keys are forbidden.")
        result[key] = value
    return result


def load_strict_json_bytes(
    payload: bytes,
    *,
    error_type: type[_ErrorT] = ContractValidationError,
    error_code: str = "JSON_DOCUMENT_READ_ERROR",
) -> Any:
    """Parse strict UTF-8 JSON bytes, rejecting duplicate keys and NaN."""

    try:
        text = payload.decode("utf-8", errors="strict")
        return json.loads(
            text,
            parse_constant=_reject_nonfinite_json,
            object_pairs_hook=_reject_duplicate_object_keys,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise error_type(
            error_code,
            "A declared JSON document is unreadable, ambiguous, or non-standard.",
        ) from exc


def load_strict_json(
    path: Path,
    *,
    error_type: type[_ErrorT] = ContractValidationError,
    error_code: str = "JSON_DOCUMENT_READ_ERROR",
) -> Any:
    """Read RFC-compatible UTF-8 JSON without accepting NaN or Infinity."""

    try:
        payload = path.read_bytes()
        return load_strict_json_bytes(
            payload,
            error_type=error_type,
            error_code=error_code,
        )
    except OSError as exc:
        raise error_type(
            error_code,
            "A declared JSON document is missing, unreadable, or non-standard.",
        ) from exc


def _validation_location(error: ValidationError) -> str:
    location = "$"
    for part in error.absolute_path:
        if isinstance(part, int):
            location += f"[{part}]"
        else:
            location += f".{part}"
    return location


def validate_json_schema(
    instance: Any,
    schema: Any,
    *,
    error_type: type[_ErrorT],
    error_code: str,
) -> None:
    """Validate with JSON Schema Draft 2020-12 and deterministic first error."""

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise error_type(
            "JSON_SCHEMA_DEFINITION_INVALID",
            "A bundled JSON schema is not a valid Draft 2020-12 schema.",
        ) from exc

    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda item: (
            tuple(str(part) for part in item.absolute_path),
            tuple(str(part) for part in item.absolute_schema_path),
            item.message,
        ),
    )
    if errors:
        first = errors[0]
        raise error_type(
            error_code,
            f"Schema validation failed at {_validation_location(first)}: "
            f"{first.message}",
        )


def _require_unique(values: Sequence[str], *, code: str, label: str) -> None:
    if len(values) != len(set(values)):
        raise ContractValidationError(code, f"{label} must not contain duplicates.")


def _validate_contract_semantics(contract: Mapping[str, Any]) -> None:
    models = tuple(contract["model_pool"]["canonical_model_ids"])
    _require_unique(
        models,
        code="CONTRACT_DUPLICATE_MODEL_ID",
        label="Canonical model identifiers",
    )

    grouped_models = tuple(
        model_id
        for group in contract["model_pool"]["declared_provenance_groups"]
        for model_id in group["model_ids"]
    )
    _require_unique(
        grouped_models,
        code="CONTRACT_PROVENANCE_OVERLAP",
        label="Declared provenance-group membership",
    )
    if set(grouped_models) != set(models):
        raise ContractValidationError(
            "CONTRACT_PROVENANCE_NOT_PARTITION",
            "Declared provenance groups must partition the canonical model pool.",
        )

    for fixed_pool in contract["model_pool"]["fixed_pools"]:
        members = tuple(fixed_pool["model_ids"])
        _require_unique(
            members,
            code="CONTRACT_FIXED_POOL_DUPLICATE_MODEL",
            label="Fixed-pool membership",
        )
        if not set(members).issubset(models):
            raise ContractValidationError(
                "CONTRACT_FIXED_POOL_UNKNOWN_MODEL",
                "A fixed pool contains a model outside the canonical pool.",
            )

    benchmarks = tuple(contract["benchmarks"])
    benchmark_ids = tuple(item["benchmark_id"] for item in benchmarks)
    if benchmark_ids != _BENCHMARK_ORDER:
        raise ContractValidationError(
            "CONTRACT_BENCHMARK_ORDER_MISMATCH",
            "Benchmarks must appear once in the frozen canonical order.",
        )

    view_ids = tuple(item["input_view_id"] for item in benchmarks)
    _require_unique(
        view_ids,
        code="CONTRACT_DUPLICATE_INPUT_VIEW_ID",
        label="Input-view identifiers",
    )
    for benchmark in benchmarks:
        channels = tuple(benchmark["retained_scorer_channels"])
        channel_ids = tuple(item["channel_id"] for item in channels)
        array_names = tuple(item["array_name"] for item in channels)
        _require_unique(
            channel_ids,
            code="CONTRACT_DUPLICATE_CHANNEL_ID",
            label="Scorer-channel identifiers",
        )
        _require_unique(
            array_names,
            code="CONTRACT_DUPLICATE_CHANNEL_ARRAY",
            label="Scorer-channel array names",
        )
        if benchmark["display_channel_id"] not in channel_ids:
            raise ContractValidationError(
                "CONTRACT_DISPLAY_CHANNEL_UNKNOWN",
                "The display scorer must be one of the retained channels.",
            )

    experiment_ids = tuple(item["experiment_id"] for item in contract["experiments"])
    if experiment_ids != _EXPERIMENT_ORDER:
        raise ContractValidationError(
            "CONTRACT_EXPERIMENT_SET_MISMATCH",
            "Required experiments must appear once in the frozen canonical order.",
        )

    finite_k = contract["finite_k"]
    permutations = finite_k["permutations"]
    if len(permutations) != len(_BENCHMARK_ORDER) or set(permutations) != set(
        _BENCHMARK_ORDER
    ):
        raise ContractValidationError(
            "CONTRACT_PERMUTATION_BENCHMARK_ORDER_MISMATCH",
            "Finite-k permutation keys must follow canonical benchmark order.",
        )
    expected_hash = sha256_bytes(compact_canonical_json_bytes(permutations))
    if finite_k["permutation_payload_sha256"] != expected_hash:
        raise ContractValidationError(
            "CONTRACT_PERMUTATION_HASH_MISMATCH",
            "Finite-k permutations do not match their frozen canonical hash.",
        )


def validate_contract(
    contract: Any,
    schema: Any,
) -> Mapping[str, Any]:
    """Validate schema and cross-field invariants without authorizing a run."""

    validate_json_schema(
        contract,
        schema,
        error_type=ContractValidationError,
        error_code="CONTRACT_SCHEMA_INVALID",
    )
    if not isinstance(contract, Mapping):
        raise ContractValidationError(
            "CONTRACT_ROOT_TYPE_INVALID",
            "The analysis contract must be a JSON object.",
        )
    _validate_contract_semantics(contract)
    return contract


def load_contract(contract_path: Path, schema_path: Path) -> Mapping[str, Any]:
    """Load and validate the immutable candidate specification.

    This function intentionally does not call :func:`assert_run_authorized` so
    external reviewers can validate the candidate before formal execution.
    """

    contract = load_strict_json(
        contract_path,
        error_type=ContractValidationError,
        error_code="CONTRACT_READ_ERROR",
    )
    schema = load_strict_json(
        schema_path,
        error_type=ContractValidationError,
        error_code="CONTRACT_SCHEMA_READ_ERROR",
    )
    return validate_contract(contract, schema)


def assert_run_authorized(
    contract: Mapping[str, Any],
    authorization: VerifiedRunAuthorization | None,
) -> None:
    """Fail closed unless an external hash-bound authorization was verified."""

    if contract.get("status") != "CANDIDATE_SPECIFICATION":
        raise ContractValidationError(
            "CONTRACT_STATUS_INVALID",
            "The immutable scientific contract has an unexpected status.",
        )
    study_design = contract.get("study_design", {})
    if study_design.get("contract_alone_authorizes_formal_results") is not False:
        raise ContractValidationError(
            "CONTRACT_SELF_AUTHORIZATION_FORBIDDEN",
            "The scientific contract may not authorize itself.",
        )
    if authorization is None:
        raise ContractValidationError(
            "EXTERNAL_REVIEW_AUTHORIZATION_REQUIRED",
            "Formal execution requires a verified external authorization receipt.",
        )
    contract_document = load_strict_json_bytes(
        authorization.contract_payload,
        error_type=ContractValidationError,
        error_code="EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH",
    )
    source_document = load_strict_json_bytes(
        authorization.source_manifest_payload,
        error_type=ContractValidationError,
        error_code="EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH",
    )
    input_document = load_strict_json_bytes(
        authorization.input_manifest_payload,
        error_type=ContractValidationError,
        error_code="EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH",
    )
    if (
        not authorization.was_verified_in_process
        or not isinstance(contract_document, Mapping)
        or not isinstance(source_document, Mapping)
        or not isinstance(input_document, Mapping)
        or contract_document != contract
        or authorization.contract_id != contract.get("contract_id")
        or authorization.contract_sha256
        != sha256_bytes(authorization.contract_payload)
        or authorization.source_manifest_id != source_document.get("manifest_id")
        or source_document.get("manifest_id")
        != contract.get("source_manifest", {}).get("manifest_id")
        or authorization.source_manifest_sha256
        != sha256_bytes(authorization.source_manifest_payload)
        or authorization.input_manifest_id != input_document.get("manifest_id")
        or input_document.get("manifest_id")
        != contract.get("input_manifest", {}).get("manifest_id")
        or authorization.input_manifest_sha256
        != sha256_bytes(authorization.input_manifest_payload)
        or input_document.get("status") != "FROZEN"
        or authorization.verdict != "READY_FOR_VM"
    ):
        raise ContractValidationError(
            "EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH",
            "The verified authorization does not bind this contract.",
        )


def validate_manifest_schema(manifest: Any, schema: Any) -> Mapping[str, Any]:
    """Validate a frozen-input manifest with the same Draft 2020-12 engine."""

    validate_json_schema(
        manifest,
        schema,
        error_type=InputValidationError,
        error_code="INPUT_MANIFEST_SCHEMA_INVALID",
    )
    if not isinstance(manifest, Mapping):
        raise InputValidationError(
            "INPUT_MANIFEST_ROOT_TYPE_INVALID",
            "The frozen-input manifest must be a JSON object.",
        )
    return manifest

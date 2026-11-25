"""Independent verification and byte comparison of canonical analysis outputs."""

from __future__ import annotations

import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .canonical import canonical_json_bytes, sha256_bytes
from .contract import (
    assert_run_authorized,
    load_strict_json,
    load_strict_json_bytes,
    validate_contract,
    validate_json_schema,
)
from .errors import InputValidationError, ScientificInvariantError
from .input_builder import load_source_bindings
from .io import load_input_bundle, resolve_declared_path
from .named_policy import assert_no_named_policy_outputs, require_named_policy_unavailable
from .recompute import recompute_expected_artifacts
from .review import verify_review_authorization
from .serialization import canonical_jsonl_bytes
from .source_integrity import (
    load_and_verify_source_manifest,
    validate_executed_package_against_reviewed_tree,
    validate_input_lineage_against_bindings,
)


_CONTRACT_PATH = "configs/analysis_contract_v1.json"
_CONTRACT_SCHEMA_PATH = "schemas/analysis_contract_v1.schema.json"
_INPUT_MANIFEST_SCHEMA_PATH = "schemas/frozen_input_manifest_v1.schema.json"
_SOURCE_BINDINGS_PATH = "configs/source_bindings_v1.json"
_SOURCE_BINDINGS_SCHEMA_PATH = "schemas/source_bindings_v1.schema.json"
_SOURCE_MANIFEST_SCHEMA_PATH = "schemas/source_manifest_v1.schema.json"
_REVIEWED_PATHS_SCHEMA_PATH = "schemas/reviewed_source_paths_v1.schema.json"
_SCIENTIFIC_RESULTS_SCHEMA_PATH = "schemas/scientific_results_v1.schema.json"
_SUBPOOL_SCHEMA_PATH = "schemas/subpool_record_v1.schema.json"
_FINITE_K_SCHEMA_PATH = "schemas/finite_k_record_v1.schema.json"
_RECEIPT_SCHEMA_PATH = "schemas/analysis_receipt_v1.schema.json"
_REVIEW_SNAPSHOT_SCHEMA_PATH = "schemas/review_snapshot_v1.schema.json"
_REVIEW_AUTHORIZATION_SCHEMA_PATH = "schemas/review_authorization_v1.schema.json"


def _read_regular_once(path: Path, *, code: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ScientificInvariantError(code, "A canonical output dependency is not a regular file.")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ScientificInvariantError(
            code, "A canonical output dependency cannot be read."
        ) from exc


def _strict_object(payload: bytes, *, code: str) -> Mapping[str, Any]:
    value = load_strict_json_bytes(
        payload,
        error_type=ScientificInvariantError,
        error_code=code,
    )
    if not isinstance(value, Mapping):
        raise ScientificInvariantError(code, "A canonical JSON artifact must be an object.")
    if canonical_json_bytes(value) != payload:
        raise ScientificInvariantError(
            "OUTPUT_JSON_NOT_CANONICAL",
            "A canonical JSON artifact differs from its required byte encoding.",
        )
    return value


def _strict_jsonl(payload: bytes, *, code: str) -> tuple[Mapping[str, Any], ...]:
    if not payload or not payload.endswith(b"\n"):
        raise ScientificInvariantError(code, "A canonical JSONL artifact must end with LF.")
    records: list[Mapping[str, Any]] = []
    for line in payload.splitlines():
        value = load_strict_json_bytes(
            line,
            error_type=ScientificInvariantError,
            error_code=code,
        )
        if not isinstance(value, Mapping):
            raise ScientificInvariantError(code, "Every JSONL record must be an object.")
        records.append(value)
    if canonical_jsonl_bytes(records) != payload:
        raise ScientificInvariantError(code, "A JSONL artifact is not canonically encoded.")
    return tuple(records)


def _validate_records(
    records: Sequence[Mapping[str, Any]],
    schema: Mapping[str, Any],
    *,
    code: str,
) -> None:
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for index, record in enumerate(records):
        try:
            validator.validate(record)
        except ValidationError as exc:
            raise ScientificInvariantError(
                code, f"Canonical JSONL record {index} violates its schema."
            ) from exc


def _assert_jsonl_order(
    *,
    contract: Mapping[str, Any],
    subpool_records: Sequence[Mapping[str, Any]],
    finite_k_records: Sequence[Mapping[str, Any]],
) -> None:
    expected_subpool: list[tuple[str, str, int]] = []
    expected_finite: list[tuple[str, str, int, int]] = []
    masks = range(1, 1 << len(contract["model_pool"]["canonical_model_ids"]))
    replicate_count = int(contract["finite_k"]["permutation_count_per_benchmark"])
    k_grid = tuple(int(value) for value in contract["finite_k"]["k_grid"])
    for benchmark in contract["benchmarks"]:
        benchmark_id = str(benchmark["benchmark_id"])
        for channel in benchmark["retained_scorer_channels"]:
            channel_id = str(channel["channel_id"])
            expected_subpool.extend((benchmark_id, channel_id, mask) for mask in masks)
            expected_finite.extend(
                (benchmark_id, channel_id, replicate, k)
                for replicate in range(replicate_count)
                for k in k_grid
            )
    actual_subpool = [
        (str(record["benchmark_id"]), str(record["channel_id"]), int(record["bitmask"]))
        for record in subpool_records
    ]
    actual_finite = [
        (
            str(record["benchmark_id"]),
            str(record["channel_id"]),
            int(record["permutation_index"]),
            int(record["k"]),
        )
        for record in finite_k_records
    ]
    if actual_subpool != expected_subpool or actual_finite != expected_finite:
        raise ScientificInvariantError(
            "OUTPUT_JSONL_ORDER_MISMATCH",
            "Canonical JSONL rows are missing, duplicated, or out of contract order.",
        )


def _exact_result_files(result_root: Path, expected: Sequence[str]) -> dict[str, bytes]:
    if result_root.is_symlink() or not result_root.is_dir():
        raise InputValidationError(
            "RESULT_DIRECTORY_INVALID", "The canonical result root must be a real directory."
        )
    expected_files = set(expected)
    expected_directories = {
        parent.as_posix()
        for logical_path in expected
        for parent in Path(logical_path).parents
        if parent.as_posix() != "."
    }
    actual_files: set[str] = set()
    for item in result_root.rglob("*"):
        relative = item.relative_to(result_root).as_posix()
        try:
            mode = item.lstat().st_mode
        except OSError as exc:
            raise ScientificInvariantError(
                "RESULT_OUTPUT_READ_ERROR",
                "A canonical result node cannot be inspected.",
            ) from exc
        if stat.S_ISLNK(mode) or (
            stat.S_ISDIR(mode) and relative not in expected_directories
        ):
            raise ScientificInvariantError(
                "RESULT_OUTPUT_SET_MISMATCH",
                "The result directory contains an unexpected or unsafe node.",
            )
        if stat.S_ISREG(mode):
            actual_files.add(relative)
        elif not stat.S_ISDIR(mode):
            raise ScientificInvariantError(
                "RESULT_OUTPUT_SET_MISMATCH",
                "The result directory contains a special filesystem node.",
            )
    if actual_files != expected_files:
        raise ScientificInvariantError(
            "RESULT_OUTPUT_SET_MISMATCH",
            "The result directory differs from the exact canonical output set.",
        )
    return {
        logical_path: _read_regular_once(
            result_root.joinpath(*Path(logical_path).parts),
            code="RESULT_OUTPUT_READ_ERROR",
        )
        for logical_path in expected
    }


def verify_analysis_output(
    *,
    release_root: Path,
    output_logical_path: str,
    review_snapshot_path: Path,
    external_review_report_path: Path,
    authorization_path: Path,
    expected_authorization_sha256: str,
) -> Mapping[str, Any]:
    """Verify authorization, then replay one canonical result directory."""

    contract_path = resolve_declared_path(release_root, _CONTRACT_PATH)
    contract_payload = _read_regular_once(contract_path, code="OUTPUT_CONTRACT_READ_ERROR")
    contract_document = load_strict_json_bytes(
        contract_payload,
        error_type=ScientificInvariantError,
        error_code="OUTPUT_CONTRACT_JSON_INVALID",
    )
    contract_schema = load_strict_json(
        resolve_declared_path(release_root, _CONTRACT_SCHEMA_PATH),
        error_type=ScientificInvariantError,
        error_code="OUTPUT_CONTRACT_SCHEMA_READ_ERROR",
    )
    contract = validate_contract(contract_document, contract_schema)
    source_logical_path = str(contract["source_manifest"]["logical_path"])
    input_logical_path = str(contract["input_manifest"]["logical_path"])
    authorization = verify_review_authorization(
        contract_path=contract_path,
        contract_logical_path=_CONTRACT_PATH,
        source_manifest_path=resolve_declared_path(
            release_root, source_logical_path
        ),
        source_manifest_logical_path=source_logical_path,
        input_manifest_path=resolve_declared_path(release_root, input_logical_path),
        input_manifest_logical_path=input_logical_path,
        review_snapshot_path=review_snapshot_path,
        review_snapshot_schema_path=resolve_declared_path(
            release_root, _REVIEW_SNAPSHOT_SCHEMA_PATH
        ),
        external_review_report_path=external_review_report_path,
        authorization_path=authorization_path,
        authorization_schema_path=resolve_declared_path(
            release_root, _REVIEW_AUTHORIZATION_SCHEMA_PATH
        ),
        expected_authorization_sha256=expected_authorization_sha256,
    )
    assert_run_authorized(contract, authorization)
    if authorization.contract_payload != contract_payload:
        raise ScientificInvariantError(
            "OUTPUT_AUTHORIZED_CONTRACT_MISMATCH",
            "The output verifier contract differs from the authorized bytes.",
        )
    result_root = resolve_declared_path(release_root, output_logical_path)
    expected_outputs = tuple(contract["output_contract"]["canonical_outputs"])
    payloads = _exact_result_files(result_root, expected_outputs)

    receipt = _strict_object(
        payloads["analysis_receipt.json"], code="OUTPUT_RECEIPT_JSON_INVALID"
    )
    receipt_schema = load_strict_json(
        resolve_declared_path(release_root, _RECEIPT_SCHEMA_PATH),
        error_type=ScientificInvariantError,
        error_code="OUTPUT_RECEIPT_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        receipt,
        receipt_schema,
        error_type=ScientificInvariantError,
        error_code="OUTPUT_RECEIPT_SCHEMA_INVALID",
    )
    if receipt["contract"] != {
        "contract_id": contract["contract_id"],
        "logical_path": _CONTRACT_PATH,
        "path_base": "release_root",
        "sha256": sha256_bytes(contract_payload),
    }:
        raise ScientificInvariantError(
            "OUTPUT_RECEIPT_CONTRACT_MISMATCH",
            "The result receipt does not bind the current immutable contract bytes.",
        )

    input_payload = authorization.input_manifest_payload
    source_payload = authorization.source_manifest_payload
    input_document = _strict_object(input_payload, code="OUTPUT_INPUT_MANIFEST_INVALID")
    source_document = _strict_object(source_payload, code="OUTPUT_SOURCE_MANIFEST_INVALID")
    if receipt["input_manifest"] != {
        "manifest_id": input_document["manifest_id"],
        "logical_path": input_logical_path,
        "path_base": "release_root",
        "sha256": sha256_bytes(input_payload),
    } or receipt["source_manifest"] != {
        "manifest_id": source_document["manifest_id"],
        "logical_path": source_logical_path,
        "path_base": "release_root",
        "sha256": sha256_bytes(source_payload),
    }:
        raise ScientificInvariantError(
            "OUTPUT_RECEIPT_MANIFEST_MISMATCH",
            "The result receipt does not bind the current input/source manifests.",
        )

    source_tree = load_and_verify_source_manifest(
        release_root=release_root,
        contract=contract,
        manifest_payload=source_payload,
        manifest_schema_path=resolve_declared_path(
            release_root, _SOURCE_MANIFEST_SCHEMA_PATH
        ),
        reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
    )
    loaded_contract, loaded_input, loaded_views = load_input_bundle(
        release_root,
        contract_logical_path=_CONTRACT_PATH,
        contract_schema_logical_path=_CONTRACT_SCHEMA_PATH,
        manifest_schema_logical_path=_INPUT_MANIFEST_SCHEMA_PATH,
        require_frozen=True,
        contract_payload=contract_payload,
        manifest_payload=input_payload,
    )
    source_bindings = load_source_bindings(
        resolve_declared_path(release_root, _SOURCE_BINDINGS_PATH),
        resolve_declared_path(release_root, _SOURCE_BINDINGS_SCHEMA_PATH),
        loaded_contract,
        binding_payload=source_tree.entry_payload_by_path[_SOURCE_BINDINGS_PATH],
        schema_payload=source_tree.entry_payload_by_path[_SOURCE_BINDINGS_SCHEMA_PATH],
    )
    validate_input_lineage_against_bindings(
        input_manifest=loaded_input,
        contract=loaded_contract,
        source_bindings=source_bindings,
        reviewed_source_tree=source_tree,
    )
    validate_executed_package_against_reviewed_tree(
        release_root=release_root,
        reviewed_source_tree=source_tree,
    )
    expected_artifacts = recompute_expected_artifacts(
        contract=loaded_contract,
        input_manifest=loaded_input,
        views=loaded_views,
        source_tree=source_tree,
        contract_sha256=sha256_bytes(contract_payload),
        input_manifest_sha256=sha256_bytes(input_payload),
    )
    mismatched_artifacts = tuple(
        logical_path
        for logical_path in sorted(expected_artifacts)
        if payloads.get(logical_path) != expected_artifacts[logical_path]
    )
    if mismatched_artifacts:
        raise ScientificInvariantError(
            "OUTPUT_RECOMPUTATION_MISMATCH",
            "Published artifacts differ from deterministic frozen-tensor recomputation.",
        )

    scientific = _strict_object(
        payloads["scientific_results.json"], code="OUTPUT_SCIENTIFIC_JSON_INVALID"
    )
    scientific_schema = load_strict_json(
        resolve_declared_path(release_root, _SCIENTIFIC_RESULTS_SCHEMA_PATH),
        error_type=ScientificInvariantError,
        error_code="OUTPUT_SCIENTIFIC_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        scientific,
        scientific_schema,
        error_type=ScientificInvariantError,
        error_code="OUTPUT_SCIENTIFIC_SCHEMA_INVALID",
    )
    if (
        scientific["analysis_contract_sha256"] != sha256_bytes(contract_payload)
        or scientific["frozen_input_manifest_sha256"] != sha256_bytes(input_payload)
        or scientific["source_manifest_sha256"] != sha256_bytes(source_payload)
    ):
        raise ScientificInvariantError(
            "OUTPUT_SCIENTIFIC_PROVENANCE_MISMATCH",
            "Scientific results do not bind their current contract/input/source bytes.",
        )

    receipt_results = tuple(receipt["scientific_results"])
    result_ids = {
        "scientific_results.json": "routing-oracle.scientific-results.v1",
        "subpool_results.jsonl": "routing-oracle.subpool-results.v1",
        "finite_k_results.jsonl": "routing-oracle.finite-k-results.v1",
        "tables/core_metrics.tex": "routing-oracle.core-metrics-table.v1",
        "tables/scorer_sensitivity.tex": "routing-oracle.scorer-sensitivity-table.v1",
        "figures/core_metrics.svg": "routing-oracle.core-metrics-figure.v1",
        "figures/robustness.svg": "routing-oracle.robustness-figure.v1",
    }
    expected_references = [
        {
            "result_id": result_ids[path],
            "logical_path": path,
            "path_base": "receipt_directory",
            "sha256": sha256_bytes(payloads[path]),
        }
        for path in result_ids
    ]
    expected_references.sort(key=lambda item: (item["result_id"], item["logical_path"]))
    if list(receipt_results) != expected_references:
        raise ScientificInvariantError(
            "OUTPUT_RECEIPT_RESULT_SET_MISMATCH",
            "The receipt does not bind the exact deterministic result IDs and bytes.",
        )
    for reference in receipt_results:
        logical_path = str(reference["logical_path"])
        if (
            reference["path_base"] != "receipt_directory"
            or reference["sha256"] != sha256_bytes(payloads[logical_path])
        ):
            raise ScientificInvariantError(
                "OUTPUT_RECEIPT_RESULT_HASH_MISMATCH",
                "A receipt result reference does not match its published bytes.",
            )

    subpool_records = _strict_jsonl(
        payloads["subpool_results.jsonl"], code="OUTPUT_SUBPOOL_JSONL_INVALID"
    )
    finite_k_records = _strict_jsonl(
        payloads["finite_k_results.jsonl"], code="OUTPUT_FINITE_K_JSONL_INVALID"
    )
    _validate_records(
        subpool_records,
        load_strict_json(
            resolve_declared_path(release_root, _SUBPOOL_SCHEMA_PATH),
            error_type=ScientificInvariantError,
            error_code="OUTPUT_SUBPOOL_SCHEMA_READ_ERROR",
        ),
        code="OUTPUT_SUBPOOL_SCHEMA_INVALID",
    )
    _validate_records(
        finite_k_records,
        load_strict_json(
            resolve_declared_path(release_root, _FINITE_K_SCHEMA_PATH),
            error_type=ScientificInvariantError,
            error_code="OUTPUT_FINITE_K_SCHEMA_READ_ERROR",
        ),
        code="OUTPUT_FINITE_K_SCHEMA_INVALID",
    )
    _assert_jsonl_order(
        contract=contract,
        subpool_records=subpool_records,
        finite_k_records=finite_k_records,
    )
    for field, logical_path, records in (
        ("subpool_results", "subpool_results.jsonl", subpool_records),
        ("finite_k_results", "finite_k_results.jsonl", finite_k_records),
    ):
        reference = scientific[field]
        if (
            reference["logical_path"] != logical_path
            or reference["sha256"] != sha256_bytes(payloads[logical_path])
            or int(reference["row_count"]) != len(records)
        ):
            raise ScientificInvariantError(
                "OUTPUT_SCIENTIFIC_ARTIFACT_REFERENCE_MISMATCH",
                "A scientific artifact reference has the wrong path, hash, or row count.",
            )

    forbidden = require_named_policy_unavailable(contract)
    assert_no_named_policy_outputs(scientific, forbidden)
    assert_no_named_policy_outputs(subpool_records, forbidden)
    assert_no_named_policy_outputs(finite_k_records, forbidden)
    for logical_path in (
        "tables/core_metrics.tex",
        "tables/scorer_sensitivity.tex",
        "figures/core_metrics.svg",
        "figures/robustness.svg",
    ):
        try:
            payloads[logical_path].decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ScientificInvariantError(
                "OUTPUT_RENDER_ENCODING_INVALID",
                "Every rendered table and figure must be strict UTF-8.",
            ) from exc

    return {
        "schema_version": "routing-oracle.output-verification.v1",
        "authorization_id": authorization.authorization_id,
        "authorization_sha256": authorization.authorization_sha256,
        "output_logical_path": output_logical_path,
        "status": "AUTHORIZED_RECOMPUTATION_VERIFIED",
        "file_sha256": {
            path: sha256_bytes(payloads[path]) for path in sorted(payloads)
        },
    }


def compare_analysis_outputs(
    *,
    release_root: Path,
    first_output_logical_path: str,
    second_output_logical_path: str,
    review_snapshot_path: Path,
    external_review_report_path: Path,
    authorization_path: Path,
    expected_authorization_sha256: str,
) -> Mapping[str, Any]:
    """Verify two runs independently and require byte identity for every output."""

    if first_output_logical_path == second_output_logical_path:
        raise InputValidationError(
            "OUTPUT_COMPARISON_PATHS_IDENTICAL",
            "Run A and run B must be distinct result directories.",
        )
    first = verify_analysis_output(
        release_root=release_root,
        output_logical_path=first_output_logical_path,
        review_snapshot_path=review_snapshot_path,
        external_review_report_path=external_review_report_path,
        authorization_path=authorization_path,
        expected_authorization_sha256=expected_authorization_sha256,
    )
    second = verify_analysis_output(
        release_root=release_root,
        output_logical_path=second_output_logical_path,
        review_snapshot_path=review_snapshot_path,
        external_review_report_path=external_review_report_path,
        authorization_path=authorization_path,
        expected_authorization_sha256=expected_authorization_sha256,
    )
    if first["file_sha256"] != second["file_sha256"]:
        raise ScientificInvariantError(
            "OUTPUT_BYTE_COMPARISON_FAILED",
            "Run A and run B are not byte-identical across canonical outputs.",
        )
    return {
        "schema_version": "routing-oracle.output-comparison.v1",
        "status": "BYTE_IDENTICAL",
        "first_output_logical_path": first_output_logical_path,
        "second_output_logical_path": second_output_logical_path,
        "file_sha256": first["file_sha256"],
    }

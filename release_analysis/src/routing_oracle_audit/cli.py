"""Single fail-closed command-line boundary for the fixed-tensor audit."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .canonical import canonical_json_bytes, sha256_bytes
from .contract import (
    assert_run_authorized,
    load_contract,
    load_strict_json,
    load_strict_json_bytes,
    validate_contract,
    validate_json_schema,
)
from .errors import AuditError, InputValidationError
from .input_builder import build_frozen_input_views, load_source_bindings
from .io import load_input_bundle
from .packaging import (
    ExactJsonDocument,
    build_anonymous_zip,
    scan_text,
    verify_anonymous_zip,
)
from .receipts import build_source_manifest
from .review import (
    build_review_authorization,
    build_review_snapshot,
    verify_review_authorization,
)
from .runner import run_release_analysis
from .source_integrity import (
    load_and_verify_source_manifest,
    validate_executed_package_against_reviewed_tree,
    validate_input_lineage_against_bindings,
)
from .verification import compare_analysis_outputs, verify_analysis_output


_BENCHMARK_IDS = ("gsm8k", "math500", "gpqa_diamond")
_CONTRACT_PATH = "configs/analysis_contract_v1.json"
_CONTRACT_SCHEMA_PATH = "schemas/analysis_contract_v1.schema.json"
_SOURCE_BINDINGS_PATH = "configs/source_bindings_v1.json"
_SOURCE_BINDINGS_SCHEMA_PATH = "schemas/source_bindings_v1.schema.json"
_INPUT_MANIFEST_SCHEMA_PATH = "schemas/frozen_input_manifest_v1.schema.json"
_SOURCE_MANIFEST_SCHEMA_PATH = "schemas/source_manifest_v1.schema.json"
_REVIEWED_PATHS_SCHEMA_PATH = "schemas/reviewed_source_paths_v1.schema.json"
_REVIEW_SNAPSHOT_SCHEMA_PATH = "schemas/review_snapshot_v1.schema.json"
_REVIEW_AUTHORIZATION_SCHEMA_PATH = "schemas/review_authorization_v1.schema.json"
_RELEASE_POLICY_PATH = "release/release_policy_v1.json"
_ANONYMOUS_ALLOWLIST_PATH = "release/anonymous_allowlist_v1.json"
_RELEASE_POLICY_SCHEMA_PATH = "schemas/release_policy_v1.schema.json"
_ANONYMOUS_ALLOWLIST_SCHEMA_PATH = "schemas/anonymous_allowlist_v1.schema.json"
_ANONYMOUS_BUNDLE_SCHEMA_PATH = "schemas/anonymous_bundle_manifest_v1.schema.json"


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise InputValidationError(
            "CLI_ARGUMENTS_INVALID",
            "Command-line arguments are missing, unknown, or malformed.",
        )


def _release_root(value: str) -> Path:
    root = Path(value)
    if root.is_symlink() or not root.is_dir():
        raise InputValidationError(
            "RELEASE_ROOT_INVALID", "The release root must be a real existing directory."
        )
    return root.resolve(strict=True)


def _path(root: Path, logical_path: str) -> Path:
    from .io import resolve_declared_path

    return resolve_declared_path(root, logical_path)


def _read_regular(path: Path, *, code: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise InputValidationError(code, "A required CLI input is not a regular file.")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputValidationError(code, "A required CLI input cannot be read.") from exc


def _write_new_file(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise InputValidationError(
            "CLI_OUTPUT_ALREADY_EXISTS", "A CLI output path must be new."
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def _assignment_map(values: Sequence[str], *, label: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for raw in values:
        benchmark_id, separator, path = raw.partition("=")
        if not separator or not path or benchmark_id in result:
            raise InputValidationError(
                "CLI_BENCHMARK_PATH_INVALID",
                f"Every {label} must use one unique benchmark_id=path assignment.",
            )
        result[benchmark_id] = Path(path)
    if tuple(sorted(result)) != tuple(sorted(_BENCHMARK_IDS)):
        raise InputValidationError(
            "CLI_BENCHMARK_PATH_SET_MISMATCH",
            f"Exactly one {label} assignment is required for each benchmark.",
        )
    return result


def _emit(value: Mapping[str, Any]) -> int:
    sys.stdout.buffer.write(canonical_json_bytes(dict(value)))
    sys.stdout.buffer.flush()
    return 0


def _validate_candidate(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    contract = load_contract(_path(root, _CONTRACT_PATH), _path(root, _CONTRACT_SCHEMA_PATH))
    load_source_bindings(
        _path(root, _SOURCE_BINDINGS_PATH),
        _path(root, _SOURCE_BINDINGS_SCHEMA_PATH),
        contract,
    )
    reviewed_path = _path(root, contract["source_manifest"]["reviewed_paths_logical_path"])
    reviewed_paths = load_strict_json(
        reviewed_path,
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_READ_ERROR",
    )
    reviewed_schema = load_strict_json(
        _path(root, _REVIEWED_PATHS_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        reviewed_paths,
        reviewed_schema,
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_SCHEMA_INVALID",
    )
    entries = tuple(reviewed_paths["entries"])
    pairs = tuple((item["logical_path"], item["role"]) for item in entries)
    if pairs != tuple(sorted(pairs)) or len(pairs) != len(set(pairs)):
        raise InputValidationError(
            "REVIEWED_SOURCE_PATHS_ORDER_INVALID",
            "The exact reviewed path set must be unique and lexicographically ordered.",
        )
    source_manifest_path = _path(root, contract["source_manifest"]["logical_path"])
    source_present = source_manifest_path.is_file() and not source_manifest_path.is_symlink()
    if source_present:
        payload = _read_regular(source_manifest_path, code="SOURCE_MANIFEST_READ_ERROR")
        load_and_verify_source_manifest(
            release_root=root,
            contract=contract,
            manifest_payload=payload,
            manifest_schema_path=_path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
            reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
        )
    return {
        "schema_version": "routing-oracle.candidate-validation.v1",
        "contract_id": contract["contract_id"],
        "contract_status": contract["status"],
        "reviewed_source_entry_count": len(entries),
        "source_manifest_present_and_verified": source_present,
        "formal_results_generated": False,
        "status": "CANDIDATE_ONLY",
    }


def _build_source_manifest(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    contract = load_contract(_path(root, _CONTRACT_PATH), _path(root, _CONTRACT_SCHEMA_PATH))
    reviewed_paths = load_strict_json(
        _path(root, contract["source_manifest"]["reviewed_paths_logical_path"]),
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_READ_ERROR",
    )
    reviewed_schema = load_strict_json(
        _path(root, _REVIEWED_PATHS_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        reviewed_paths,
        reviewed_schema,
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_SCHEMA_INVALID",
    )
    entries = tuple(reviewed_paths["entries"])
    logical_paths = tuple(str(item["logical_path"]) for item in entries)
    roles = {str(item["logical_path"]): str(item["role"]) for item in entries}
    manifest = build_source_manifest(
        root=root,
        manifest_id=str(contract["source_manifest"]["manifest_id"]),
        logical_paths=logical_paths,
        manifest_logical_path=str(contract["source_manifest"]["logical_path"]),
        roles=roles,
    )
    schema = load_strict_json(
        _path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="SOURCE_MANIFEST_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        manifest,
        schema,
        error_type=InputValidationError,
        error_code="SOURCE_MANIFEST_SCHEMA_INVALID",
    )
    payload = canonical_json_bytes(manifest)
    load_and_verify_source_manifest(
        release_root=root,
        contract=contract,
        manifest_payload=payload,
        manifest_schema_path=_path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
        reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
    )
    output = _path(root, contract["source_manifest"]["logical_path"])
    _write_new_file(output, payload)
    return {
        "schema_version": "routing-oracle.source-manifest-build.v1",
        "manifest_id": manifest["manifest_id"],
        "entry_count": len(manifest["entries"]),
        "sha256": sha256_bytes(payload),
        "status": "BUILT_AND_VERIFIED",
    }


def _assert_static_review_precedes_inputs(input_path: Path) -> None:
    if input_path.exists() or input_path.is_symlink():
        raise InputValidationError(
            "REVIEW_INPUT_ALREADY_PRESENT_AT_STATIC_REVIEW",
            "The static-review snapshot must predate the frozen input manifest.",
        )
    input_parent = input_path.parent
    if input_parent.exists():
        try:
            input_parent_has_entries = any(input_parent.iterdir())
        except OSError as exc:
            raise InputValidationError(
                "REVIEW_INPUT_DIRECTORY_READ_ERROR",
                "The future frozen-input directory cannot be inspected.",
            ) from exc
        if (
            input_parent.is_symlink()
            or not input_parent.is_dir()
            or input_parent_has_entries
        ):
            raise InputValidationError(
                "REVIEW_INPUT_ALREADY_PRESENT_AT_STATIC_REVIEW",
                "The static-review snapshot must predate every frozen input artifact.",
            )


def _build_review_snapshot(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    contract_path = _path(root, _CONTRACT_PATH)
    contract_bytes = _read_regular(contract_path, code="REVIEW_CONTRACT_READ_ERROR")
    contract_document = load_strict_json_bytes(
        contract_bytes,
        error_type=InputValidationError,
        error_code="REVIEW_CONTRACT_JSON_INVALID",
    )
    contract_schema = load_strict_json(
        _path(root, _CONTRACT_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="REVIEW_CONTRACT_SCHEMA_READ_ERROR",
    )
    contract = validate_contract(contract_document, contract_schema)
    input_path = _path(root, str(contract["input_manifest"]["logical_path"]))
    _assert_static_review_precedes_inputs(input_path)
    source_logical = str(contract["source_manifest"]["logical_path"])
    source_bytes = _read_regular(
        _path(root, source_logical), code="REVIEW_SOURCE_MANIFEST_READ_ERROR"
    )
    source_document = load_strict_json_bytes(
        source_bytes,
        error_type=InputValidationError,
        error_code="REVIEW_SOURCE_MANIFEST_JSON_INVALID",
    )
    load_and_verify_source_manifest(
        release_root=root,
        contract=contract,
        manifest_payload=source_bytes,
        manifest_schema_path=_path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
        reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
    )
    snapshot = build_review_snapshot(
        snapshot_id=args.snapshot_id,
        contract_id=str(contract["contract_id"]),
        contract_logical_path=_CONTRACT_PATH,
        contract_bytes=contract_bytes,
        source_manifest_id=str(source_document["manifest_id"]),
        source_manifest_logical_path=source_logical,
        source_manifest_bytes=source_bytes,
        input_manifest_id=str(contract["input_manifest"]["manifest_id"]),
        input_manifest_logical_path=str(contract["input_manifest"]["logical_path"]),
    )
    schema = load_strict_json(
        _path(root, _REVIEW_SNAPSHOT_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="REVIEW_SNAPSHOT_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        snapshot,
        schema,
        error_type=InputValidationError,
        error_code="REVIEW_SNAPSHOT_SCHEMA_INVALID",
    )
    payload = canonical_json_bytes(snapshot)
    _write_new_file(Path(args.output), payload)
    return {
        "schema_version": "routing-oracle.review-snapshot-build.v1",
        "snapshot_id": snapshot["snapshot_id"],
        "sha256": sha256_bytes(payload),
        "formal_results_present": False,
        "status": "BUILT",
    }


def _build_inputs(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    contract = load_contract(
        _path(root, _CONTRACT_PATH), _path(root, _CONTRACT_SCHEMA_PATH)
    )
    source_payload = _read_regular(
        _path(root, str(contract["source_manifest"]["logical_path"])),
        code="SOURCE_MANIFEST_READ_ERROR",
    )
    source_tree = load_and_verify_source_manifest(
        release_root=root,
        contract=contract,
        manifest_payload=source_payload,
        manifest_schema_path=_path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
        reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
    )
    validate_executed_package_against_reviewed_tree(
        release_root=root,
        reviewed_source_tree=source_tree,
    )
    manifest = build_frozen_input_views(
        release_root=root,
        contract_path=_path(root, _CONTRACT_PATH),
        contract_schema_path=_path(root, _CONTRACT_SCHEMA_PATH),
        bindings_path=_path(root, _SOURCE_BINDINGS_PATH),
        bindings_schema_path=_path(root, _SOURCE_BINDINGS_SCHEMA_PATH),
        manifest_schema_path=_path(root, _INPUT_MANIFEST_SCHEMA_PATH),
        source_paths=_assignment_map(args.source, label="source"),
        evidence_paths=_assignment_map(args.evidence, label="evidence"),
        raw_response_paths=_assignment_map(args.raw_response, label="raw-response"),
        status="FROZEN",
    )
    payload = canonical_json_bytes(manifest)
    return {
        "schema_version": "routing-oracle.frozen-input-build.v1",
        "manifest_id": manifest["manifest_id"],
        "sha256": sha256_bytes(payload),
        "view_count": len(manifest["views"]),
        "scientific_metrics_computed": False,
        "status": "BUILT_AND_FROZEN",
    }


def _authorize_run(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    snapshot_bytes = _read_regular(Path(args.review_snapshot), code="REVIEW_SNAPSHOT_READ_ERROR")
    snapshot = load_strict_json_bytes(
        snapshot_bytes,
        error_type=InputValidationError,
        error_code="REVIEW_SNAPSHOT_JSON_INVALID",
    )
    snapshot_schema = load_strict_json(
        _path(root, _REVIEW_SNAPSHOT_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="REVIEW_SNAPSHOT_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        snapshot,
        snapshot_schema,
        error_type=InputValidationError,
        error_code="REVIEW_SNAPSHOT_SCHEMA_INVALID",
    )
    contract = load_contract(_path(root, _CONTRACT_PATH), _path(root, _CONTRACT_SCHEMA_PATH))
    input_logical = str(contract["input_manifest"]["logical_path"])
    input_bytes = _read_regular(
        _path(root, input_logical), code="REVIEW_INPUT_MANIFEST_READ_ERROR"
    )
    report_bytes = _read_regular(Path(args.review_report), code="REVIEW_REPORT_READ_ERROR")
    authorization = build_review_authorization(
        authorization_id=args.authorization_id,
        review_snapshot=snapshot,
        review_snapshot_bytes=snapshot_bytes,
        external_review_report_bytes=report_bytes,
        input_manifest_id=str(contract["input_manifest"]["manifest_id"]),
        input_manifest_logical_path=input_logical,
        input_manifest_bytes=input_bytes,
    )
    schema = load_strict_json(
        _path(root, _REVIEW_AUTHORIZATION_SCHEMA_PATH),
        error_type=InputValidationError,
        error_code="REVIEW_AUTHORIZATION_SCHEMA_READ_ERROR",
    )
    validate_json_schema(
        authorization,
        schema,
        error_type=InputValidationError,
        error_code="REVIEW_AUTHORIZATION_SCHEMA_INVALID",
    )
    payload = canonical_json_bytes(authorization)
    authorization_sha256 = sha256_bytes(payload)
    output = Path(args.output)
    if output.exists() or output.is_symlink():
        raise InputValidationError(
            "CLI_OUTPUT_ALREADY_EXISTS", "A CLI output path must be new."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, 0o644)
        verified = verify_review_authorization(
            contract_path=_path(root, _CONTRACT_PATH),
            contract_logical_path=_CONTRACT_PATH,
            source_manifest_path=_path(
                root, str(contract["source_manifest"]["logical_path"])
            ),
            source_manifest_logical_path=str(
                contract["source_manifest"]["logical_path"]
            ),
            input_manifest_path=_path(root, input_logical),
            input_manifest_logical_path=input_logical,
            review_snapshot_path=Path(args.review_snapshot),
            review_snapshot_schema_path=_path(root, _REVIEW_SNAPSHOT_SCHEMA_PATH),
            external_review_report_path=Path(args.review_report),
            authorization_path=temporary_path,
            authorization_schema_path=_path(
                root, _REVIEW_AUTHORIZATION_SCHEMA_PATH
            ),
            expected_authorization_sha256=authorization_sha256,
        )
        loaded_contract, loaded_input, _ = load_input_bundle(
            root,
            contract_logical_path=_CONTRACT_PATH,
            contract_schema_logical_path=_CONTRACT_SCHEMA_PATH,
            manifest_schema_logical_path=_INPUT_MANIFEST_SCHEMA_PATH,
            require_frozen=True,
            contract_payload=verified.contract_payload,
            manifest_payload=verified.input_manifest_payload,
        )
        assert_run_authorized(loaded_contract, verified)
        source_tree = load_and_verify_source_manifest(
            release_root=root,
            contract=loaded_contract,
            manifest_payload=verified.source_manifest_payload,
            manifest_schema_path=_path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
            reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
        )
        validate_executed_package_against_reviewed_tree(
            release_root=root,
            reviewed_source_tree=source_tree,
        )
        source_bindings = load_source_bindings(
            _path(root, _SOURCE_BINDINGS_PATH),
            _path(root, _SOURCE_BINDINGS_SCHEMA_PATH),
            loaded_contract,
            binding_payload=source_tree.entry_payload_by_path[
                _SOURCE_BINDINGS_PATH
            ],
            schema_payload=source_tree.entry_payload_by_path[
                _SOURCE_BINDINGS_SCHEMA_PATH
            ],
        )
        validate_input_lineage_against_bindings(
            input_manifest=loaded_input,
            contract=loaded_contract,
            source_bindings=source_bindings,
            reviewed_source_tree=source_tree,
        )
        try:
            os.link(temporary_path, output)
        except FileExistsError as exc:
            raise InputValidationError(
                "CLI_OUTPUT_ALREADY_EXISTS", "A CLI output path must remain new."
            ) from exc
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
    return {
        "schema_version": "routing-oracle.review-authorization-build.v1",
        "authorization_id": authorization["authorization_id"],
        "sha256": authorization_sha256,
        "status": "BUILT_AWAITING_OUT_OF_BAND_HASH_CONFIRMATION",
    }


def _run(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    result = run_release_analysis(
        release_root=root,
        output_logical_path=args.output,
        review_snapshot_path=Path(args.review_snapshot),
        external_review_report_path=Path(args.review_report),
        authorization_path=Path(args.authorization),
        expected_authorization_sha256=args.expected_authorization_sha256,
    )
    return {
        "schema_version": "routing-oracle.analysis-run.v1",
        "result_id": result["result_id"],
        "formal_status": result["formal_status"],
        "output_logical_path": args.output,
        "status": "PUBLISHED",
    }


def _verify_output(args: argparse.Namespace) -> Mapping[str, Any]:
    return verify_analysis_output(
        release_root=_release_root(args.release_root),
        output_logical_path=args.output,
        review_snapshot_path=Path(args.review_snapshot),
        external_review_report_path=Path(args.review_report),
        authorization_path=Path(args.authorization),
        expected_authorization_sha256=args.expected_authorization_sha256,
    )


def _compare_outputs(args: argparse.Namespace) -> Mapping[str, Any]:
    return compare_analysis_outputs(
        release_root=_release_root(args.release_root),
        first_output_logical_path=args.first,
        second_output_logical_path=args.second,
        review_snapshot_path=Path(args.review_snapshot),
        external_review_report_path=Path(args.review_report),
        authorization_path=Path(args.authorization),
        expected_authorization_sha256=args.expected_authorization_sha256,
    )


def _verified_packaging_controls(
    root: Path,
    *,
    canonical_output_logical_path: str,
    review_snapshot_path: Path,
    external_review_report_path: Path,
    authorization_path: Path,
    expected_authorization_sha256: str,
) -> tuple[ExactJsonDocument, ExactJsonDocument, Mapping[str, Any]]:
    """Load the frozen allowlist only after verifying the reviewed policy bytes."""

    contract = load_contract(
        _path(root, _CONTRACT_PATH), _path(root, _CONTRACT_SCHEMA_PATH)
    )
    source_payload = _read_regular(
        _path(root, str(contract["source_manifest"]["logical_path"])),
        code="SOURCE_MANIFEST_READ_ERROR",
    )
    source_tree = load_and_verify_source_manifest(
        release_root=root,
        contract=contract,
        manifest_payload=source_payload,
        manifest_schema_path=_path(root, _SOURCE_MANIFEST_SCHEMA_PATH),
        reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
    )
    validate_executed_package_against_reviewed_tree(
        release_root=root,
        reviewed_source_tree=source_tree,
    )
    output_verification = verify_analysis_output(
        release_root=root,
        output_logical_path=canonical_output_logical_path,
        review_snapshot_path=review_snapshot_path,
        external_review_report_path=external_review_report_path,
        authorization_path=authorization_path,
        expected_authorization_sha256=expected_authorization_sha256,
    )
    policy_path = _path(root, _RELEASE_POLICY_PATH)
    allowlist_path = _path(root, _ANONYMOUS_ALLOWLIST_PATH)
    try:
        policy_payload = source_tree.entry_payload_by_path[_RELEASE_POLICY_PATH]
        policy_schema_payload = source_tree.entry_payload_by_path[
            _RELEASE_POLICY_SCHEMA_PATH
        ]
        allowlist_schema_payload = source_tree.entry_payload_by_path[
            _ANONYMOUS_ALLOWLIST_SCHEMA_PATH
        ]
        bundle_schema_payload = source_tree.entry_payload_by_path[
            _ANONYMOUS_BUNDLE_SCHEMA_PATH
        ]
    except KeyError as exc:
        raise InputValidationError(
            "ANONYMOUS_CONTROL_NOT_REVIEWED",
            "The reviewed source closure omits an anonymous-release control.",
        ) from exc
    if _read_regular(policy_path, code="ANONYMOUS_POLICY_READ_ERROR") != policy_payload:
        raise InputValidationError(
            "ANONYMOUS_POLICY_SOURCE_MISMATCH",
            "The active anonymous-release policy differs from reviewed bytes.",
        )
    policy = load_strict_json_bytes(
        policy_payload,
        error_type=InputValidationError,
        error_code="ANONYMOUS_POLICY_JSON_INVALID",
    )
    allowlist_payload = _read_regular(
        allowlist_path, code="ANONYMOUS_ALLOWLIST_READ_ERROR"
    )
    allowlist = load_strict_json_bytes(
        allowlist_payload,
        error_type=InputValidationError,
        error_code="ANONYMOUS_ALLOWLIST_JSON_INVALID",
    )
    policy_schema = load_strict_json_bytes(
        policy_schema_payload,
        error_type=InputValidationError,
        error_code="ANONYMOUS_POLICY_SCHEMA_INVALID",
    )
    allowlist_schema = load_strict_json_bytes(
        allowlist_schema_payload,
        error_type=InputValidationError,
        error_code="ANONYMOUS_ALLOWLIST_SCHEMA_INVALID",
    )
    bundle_schema = load_strict_json_bytes(
        bundle_schema_payload,
        error_type=InputValidationError,
        error_code="ANONYMOUS_BUNDLE_SCHEMA_INVALID",
    )
    validate_json_schema(
        policy,
        policy_schema,
        error_type=InputValidationError,
        error_code="ANONYMOUS_POLICY_SCHEMA_MISMATCH",
    )
    validate_json_schema(
        allowlist,
        allowlist_schema,
        error_type=InputValidationError,
        error_code="ANONYMOUS_ALLOWLIST_SCHEMA_MISMATCH",
    )
    trusted_hashes = dict(source_tree.entry_sha256_by_path)
    source_logical_path = str(contract["source_manifest"]["logical_path"])
    input_logical_path = str(contract["input_manifest"]["logical_path"])
    input_payload = _read_regular(
        _path(root, input_logical_path), code="ANONYMOUS_INPUT_MANIFEST_READ_ERROR"
    )
    input_manifest = load_strict_json_bytes(
        input_payload,
        error_type=InputValidationError,
        error_code="ANONYMOUS_INPUT_MANIFEST_INVALID",
    )
    trusted_hashes[source_logical_path] = sha256_bytes(source_payload)
    trusted_hashes[input_logical_path] = sha256_bytes(input_payload)
    for view in input_manifest["views"]:
        trusted_hashes[str(view["logical_path"])] = str(view["file_sha256"])
    output_prefix = canonical_output_logical_path.rstrip("/")
    for logical_path, digest in output_verification["file_sha256"].items():
        trusted_hashes[f"{output_prefix}/{logical_path}"] = str(digest)
    for entry in allowlist["entries"]:
        if trusted_hashes.get(str(entry["logical_path"])) != str(entry["sha256"]):
            raise InputValidationError(
                "ANONYMOUS_ENTRY_PROVENANCE_INVALID",
                "Every anonymous entry must be reviewed source, frozen input, or verified output.",
            )
    return (
        ExactJsonDocument(document=policy, payload=policy_payload),
        ExactJsonDocument(document=allowlist, payload=allowlist_payload),
        bundle_schema,
    )


def _build_anonymous(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    policy, allowlist, bundle_schema = _verified_packaging_controls(
        root,
        canonical_output_logical_path=args.canonical_output,
        review_snapshot_path=Path(args.review_snapshot),
        external_review_report_path=Path(args.review_report),
        authorization_path=Path(args.authorization),
        expected_authorization_sha256=args.expected_authorization_sha256,
    )
    if scan_text(
        Path(args.output).name,
        logical_path="anonymous_bundle_filename.txt",
        policy=policy.document,
    ):
        raise InputValidationError(
            "ANONYMOUS_OUTPUT_FILENAME_PRIVATE",
            "The publishable anonymous bundle filename contains private material.",
        )
    manifest = build_anonymous_zip(
        source_root=root,
        output_path=Path(args.output),
        allowlist=allowlist,
        policy=policy,
        manifest_schema=bundle_schema,
    )
    output_payload = _read_regular(Path(args.output), code="ANONYMOUS_BUNDLE_READ_ERROR")
    return {
        "schema_version": "routing-oracle.anonymous-bundle-build.v1",
        "bundle_id": manifest["bundle_id"],
        "entry_count": len(manifest["entries"]),
        "sha256": sha256_bytes(output_payload),
        "status": "BUILT",
    }


def _verify_anonymous(args: argparse.Namespace) -> Mapping[str, Any]:
    root = _release_root(args.release_root)
    policy, allowlist, bundle_schema = _verified_packaging_controls(
        root,
        canonical_output_logical_path=args.canonical_output,
        review_snapshot_path=Path(args.review_snapshot),
        external_review_report_path=Path(args.review_report),
        authorization_path=Path(args.authorization),
        expected_authorization_sha256=args.expected_authorization_sha256,
    )
    payload = _read_regular(Path(args.bundle), code="ANONYMOUS_BUNDLE_READ_ERROR")
    manifest = verify_anonymous_zip(
        bundle_path=Path(args.bundle),
        policy=policy,
        allowlist=allowlist,
        manifest_schema=bundle_schema,
        bundle_payload=payload,
    )
    return {
        "schema_version": "routing-oracle.anonymous-bundle-verification.v1",
        "bundle_id": manifest["bundle_id"],
        "entry_count": len(manifest["entries"]),
        "sha256": sha256_bytes(payload),
        "status": "VERIFIED",
    }


def _parser() -> argparse.ArgumentParser:
    parser = _SafeArgumentParser(prog="routing-oracle-audit")
    parser.add_argument("--release-root", default=".")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-candidate")
    validate.set_defaults(handler=_validate_candidate)

    source_manifest = subparsers.add_parser("build-source-manifest")
    source_manifest.set_defaults(handler=_build_source_manifest)

    snapshot = subparsers.add_parser("build-review-snapshot")
    snapshot.add_argument("--snapshot-id", required=True)
    snapshot.add_argument("--output", required=True)
    snapshot.set_defaults(handler=_build_review_snapshot)

    inputs = subparsers.add_parser("build-inputs")
    inputs.add_argument("--source", action="append", required=True)
    inputs.add_argument("--evidence", action="append", required=True)
    inputs.add_argument("--raw-response", action="append", required=True)
    inputs.set_defaults(handler=_build_inputs)

    authorize = subparsers.add_parser("authorize-run")
    authorize.add_argument("--authorization-id", required=True)
    authorize.add_argument("--review-snapshot", required=True)
    authorize.add_argument("--review-report", required=True)
    authorize.add_argument("--output", required=True)
    authorize.set_defaults(handler=_authorize_run)

    run = subparsers.add_parser("run")
    run.add_argument("--review-snapshot", required=True)
    run.add_argument("--review-report", required=True)
    run.add_argument("--authorization", required=True)
    run.add_argument("--expected-authorization-sha256", required=True)
    run.add_argument("--output", required=True)
    run.set_defaults(handler=_run)

    verify = subparsers.add_parser("verify-output")
    verify.add_argument("--output", required=True)
    _add_private_authorization_arguments(verify)
    verify.set_defaults(handler=_verify_output)

    compare = subparsers.add_parser("compare-outputs")
    compare.add_argument("--first", required=True)
    compare.add_argument("--second", required=True)
    _add_private_authorization_arguments(compare)
    compare.set_defaults(handler=_compare_outputs)

    anonymous = subparsers.add_parser("build-anonymous")
    anonymous.add_argument("--canonical-output", required=True)
    anonymous.add_argument("--output", required=True)
    _add_private_authorization_arguments(anonymous)
    anonymous.set_defaults(handler=_build_anonymous)

    verify_anonymous = subparsers.add_parser("verify-anonymous")
    verify_anonymous.add_argument("--canonical-output", required=True)
    verify_anonymous.add_argument("--bundle", required=True)
    _add_private_authorization_arguments(verify_anonymous)
    verify_anonymous.set_defaults(handler=_verify_anonymous)
    return parser


def _add_private_authorization_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--review-snapshot", required=True)
    parser.add_argument("--review-report", required=True)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--expected-authorization-sha256", required=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command with a stable, privacy-safe success/failure boundary."""

    try:
        parser = _parser()
        args = parser.parse_args(argv)
        return _emit(args.handler(args))
    except AuditError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    except (OSError, ValueError, KeyError, TypeError):
        sys.stderr.write(
            "[CLI_UNEXPECTED_SAFE_FAILURE] The command failed without a publishable traceback.\n"
        )
        return 3

"""Verification of the reviewed source tree and normalized-input lineage."""

from __future__ import annotations

import stat
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from .canonical import canonical_json_bytes, sha256_bytes
from .contract import load_strict_json_bytes, validate_json_schema
from .errors import InputValidationError
from .input_builder import _scorer_fingerprint
from .io import resolve_declared_path


@dataclass(frozen=True, slots=True)
class VerifiedSourceTree:
    manifest: Mapping[str, Any]
    manifest_sha256: str
    entry_sha256_by_path: Mapping[str, str]
    entry_payload_by_path: Mapping[str, bytes]


_EXECUTION_BEARING_ROOTS = ("src", "tests")


def validate_reviewed_execution_closure(
    *,
    release_root: Path,
    reviewed_logical_paths: tuple[str, ...],
) -> None:
    """Reject every unreviewed node below Python source and test roots."""

    expected_files = {
        path
        for path in reviewed_logical_paths
        if any(path == root or path.startswith(f"{root}/") for root in _EXECUTION_BEARING_ROOTS)
    }
    expected_directories = set(_EXECUTION_BEARING_ROOTS)
    for logical_path in expected_files:
        parts = PurePosixPath(logical_path).parts
        for length in range(1, len(parts)):
            expected_directories.add(PurePosixPath(*parts[:length]).as_posix())

    actual_files: set[str] = set()
    for logical_root in _EXECUTION_BEARING_ROOTS:
        physical_root = release_root / logical_root
        try:
            root_mode = physical_root.lstat().st_mode
        except OSError as exc:
            raise InputValidationError(
                "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                "A reviewed execution-bearing root cannot be inspected.",
            ) from exc
        if stat.S_ISLNK(root_mode) or not stat.S_ISDIR(root_mode):
            raise InputValidationError(
                "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                "A reviewed execution-bearing root is not a real directory.",
            )
        pending = [physical_root]
        while pending:
            directory = pending.pop()
            try:
                children = tuple(directory.iterdir())
            except OSError as exc:
                raise InputValidationError(
                    "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                    "A reviewed execution-bearing directory cannot be inspected.",
                ) from exc
            for child in children:
                logical_path = child.relative_to(release_root).as_posix()
                try:
                    mode = child.lstat().st_mode
                except OSError as exc:
                    raise InputValidationError(
                        "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                        "An execution-bearing node cannot be inspected.",
                    ) from exc
                if stat.S_ISLNK(mode):
                    raise InputValidationError(
                        "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                        "An unreviewed or symbolic execution-bearing node is present.",
                    )
                if stat.S_ISDIR(mode):
                    if logical_path not in expected_directories:
                        raise InputValidationError(
                            "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                            "An unreviewed execution-bearing directory is present.",
                        )
                    pending.append(child)
                elif stat.S_ISREG(mode):
                    if logical_path not in expected_files:
                        raise InputValidationError(
                            "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                            "An unreviewed execution-bearing file is present.",
                        )
                    actual_files.add(logical_path)
                else:
                    raise InputValidationError(
                        "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
                        "A special execution-bearing filesystem node is present.",
                    )
    if actual_files != expected_files:
        raise InputValidationError(
            "REVIEWED_EXECUTION_CLOSURE_MISMATCH",
            "The execution-bearing tree differs from the exact reviewed path set.",
        )


def validate_executed_package_against_reviewed_tree(
    *,
    release_root: Path,
    reviewed_source_tree: VerifiedSourceTree,
) -> tuple[str, ...]:
    """Prove every currently loaded package module comes from reviewed bytes."""

    try:
        resolved_root = release_root.resolve(strict=True)
        expected_package_root = (
            resolved_root / "src" / "routing_oracle_audit"
        ).resolve(strict=True)
    except OSError as exc:
        raise InputValidationError(
            "EXECUTED_SOURCE_TREE_MISMATCH",
            "The reviewed runtime package root cannot be resolved.",
        ) from exc

    checked: set[str] = set()
    for module_name, module in tuple(sys.modules.items()):
        spec = getattr(module, "__spec__", None)
        spec_name = getattr(spec, "name", "")
        if not (
            module_name == "routing_oracle_audit"
            or module_name.startswith("routing_oracle_audit.")
            or spec_name == "routing_oracle_audit"
            or str(spec_name).startswith("routing_oracle_audit.")
        ):
            continue
        raw_path = getattr(module, "__file__", None)
        if not isinstance(raw_path, str):
            raise InputValidationError(
                "EXECUTED_SOURCE_TREE_MISMATCH",
                "A loaded audit module has no regular reviewed source file.",
            )
        try:
            module_path = Path(raw_path).resolve(strict=True)
            module_path.relative_to(expected_package_root)
            logical_path = module_path.relative_to(resolved_root).as_posix()
            payload = module_path.read_bytes()
        except (OSError, ValueError) as exc:
            raise InputValidationError(
                "EXECUTED_SOURCE_TREE_MISMATCH",
                "A loaded audit module is outside the reviewed source tree.",
            ) from exc
        if (
            module_path.suffix != ".py"
            or reviewed_source_tree.entry_payload_by_path.get(logical_path) != payload
        ):
            raise InputValidationError(
                "EXECUTED_SOURCE_TREE_MISMATCH",
                "A loaded audit module differs from its reviewed source bytes.",
            )
        checked.add(logical_path)
    if not checked:
        raise InputValidationError(
            "EXECUTED_SOURCE_TREE_MISMATCH",
            "No loaded audit module could be bound to the reviewed source tree.",
        )
    return tuple(sorted(checked))


def _read_regular_bytes(path: Path, *, code: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise InputValidationError(code, "A reviewed source entry is not a regular file.")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputValidationError(
            code, "A reviewed source entry cannot be read."
        ) from exc


def load_and_verify_source_manifest(
    *,
    release_root: Path,
    contract: Mapping[str, Any],
    manifest_payload: bytes,
    manifest_schema_path: Path,
    reviewed_paths_schema_logical_path: str,
) -> VerifiedSourceTree:
    """Load the declared manifest and verify every reviewed file byte-for-byte."""

    manifest_logical_path = str(contract["source_manifest"]["logical_path"])
    manifest_bytes = bytes(manifest_payload)
    schema_bytes = _read_regular_bytes(
        manifest_schema_path, code="SOURCE_MANIFEST_SCHEMA_READ_ERROR"
    )
    manifest = load_strict_json_bytes(
        manifest_bytes,
        error_type=InputValidationError,
        error_code="SOURCE_MANIFEST_JSON_INVALID",
    )
    if canonical_json_bytes(manifest) != manifest_bytes:
        raise InputValidationError(
            "SOURCE_MANIFEST_CANONICAL_ENCODING_INVALID",
            "The source manifest is not encoded as canonical JSON.",
        )
    schema = load_strict_json_bytes(
        schema_bytes,
        error_type=InputValidationError,
        error_code="SOURCE_MANIFEST_SCHEMA_JSON_INVALID",
    )
    validate_json_schema(
        manifest,
        schema,
        error_type=InputValidationError,
        error_code="SOURCE_MANIFEST_SCHEMA_INVALID",
    )
    if not isinstance(manifest, Mapping):
        raise InputValidationError(
            "SOURCE_MANIFEST_ROOT_INVALID",
            "The source manifest must be a JSON object.",
        )
    if manifest["manifest_id"] != contract["source_manifest"]["manifest_id"]:
        raise InputValidationError(
            "SOURCE_MANIFEST_ID_MISMATCH",
            "The source manifest ID differs from the analysis contract.",
        )
    entries = tuple(manifest["entries"])
    logical_paths = tuple(entry["logical_path"] for entry in entries)
    if logical_paths != tuple(sorted(logical_paths)) or len(logical_paths) != len(
        set(logical_paths)
    ):
        raise InputValidationError(
            "SOURCE_MANIFEST_ORDER_OR_DUPLICATE_INVALID",
            "Reviewed source entries must be unique and lexicographically ordered.",
        )
    if manifest_logical_path in logical_paths:
        raise InputValidationError(
            "SOURCE_MANIFEST_SELF_REFERENCE_FORBIDDEN",
            "A source manifest may not include itself.",
        )

    verified: dict[str, str] = {}
    payloads: dict[str, bytes] = {}
    for entry in entries:
        logical_path = str(entry["logical_path"])
        candidate = resolve_declared_path(release_root, logical_path)
        payload = _read_regular_bytes(candidate, code="SOURCE_ENTRY_READ_ERROR")
        if len(payload) != int(entry["size_bytes"]):
            raise InputValidationError(
                "SOURCE_ENTRY_SIZE_MISMATCH",
                "A reviewed source entry has changed size.",
            )
        digest = sha256_bytes(payload)
        if digest != entry["sha256"]:
            raise InputValidationError(
                "SOURCE_ENTRY_HASH_MISMATCH",
                "A reviewed source entry differs from its source manifest.",
            )
        verified[logical_path] = digest
        payloads[logical_path] = payload

    reviewed_paths_logical_path = str(
        contract["source_manifest"]["reviewed_paths_logical_path"]
    )
    try:
        reviewed_paths_payload = payloads[reviewed_paths_logical_path]
        reviewed_paths_schema_payload = payloads[reviewed_paths_schema_logical_path]
    except KeyError as exc:
        raise InputValidationError(
            "REVIEWED_SOURCE_PATH_CONTROL_MISSING",
            "The reviewed source manifest omits its exact path-set control files.",
        ) from exc
    reviewed_paths = load_strict_json_bytes(
        reviewed_paths_payload,
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_JSON_INVALID",
    )
    reviewed_paths_schema = load_strict_json_bytes(
        reviewed_paths_schema_payload,
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_SCHEMA_JSON_INVALID",
    )
    validate_json_schema(
        reviewed_paths,
        reviewed_paths_schema,
        error_type=InputValidationError,
        error_code="REVIEWED_SOURCE_PATHS_SCHEMA_INVALID",
    )
    if not isinstance(reviewed_paths, Mapping):
        raise InputValidationError(
            "REVIEWED_SOURCE_PATHS_ROOT_INVALID",
            "The reviewed source path set must be a JSON object.",
        )
    expected_pairs = tuple(
        (str(entry["logical_path"]), str(entry["role"]))
        for entry in reviewed_paths["entries"]
    )
    actual_pairs = tuple(
        (str(entry["logical_path"]), str(entry["role"])) for entry in entries
    )
    if (
        expected_pairs != tuple(sorted(expected_pairs))
        or len(expected_pairs) != len(set(expected_pairs))
        or actual_pairs != expected_pairs
    ):
        raise InputValidationError(
            "REVIEWED_SOURCE_CLOSURE_MISMATCH",
            "The source manifest is not the exact contract-declared reviewed path set.",
        )
    validate_reviewed_execution_closure(
        release_root=release_root,
        reviewed_logical_paths=logical_paths,
    )
    return VerifiedSourceTree(
        manifest=manifest,
        manifest_sha256=sha256_bytes(manifest_bytes),
        entry_sha256_by_path=MappingProxyType(verified),
        entry_payload_by_path=MappingProxyType(payloads),
    )


def validate_input_lineage_against_bindings(
    *,
    input_manifest: Mapping[str, Any],
    contract: Mapping[str, Any],
    source_bindings: Mapping[str, Any],
    reviewed_source_tree: VerifiedSourceTree,
) -> None:
    """Cross-check every normalized-view provenance field against reviewed code."""

    builder_logical_path = "src/routing_oracle_audit/input_builder.py"
    try:
        builder_sha256 = reviewed_source_tree.entry_sha256_by_path[
            builder_logical_path
        ]
    except KeyError as exc:
        raise InputValidationError(
            "SOURCE_MANIFEST_BUILDER_MISSING",
            "The reviewed source manifest does not bind the input builder.",
        ) from exc

    input_root = PurePosixPath(contract["input_manifest"]["logical_path"]).parent
    views = tuple(input_manifest["views"])
    sources = tuple(source_bindings["sources"])
    if len(views) != len(sources):
        raise InputValidationError(
            "INPUT_LINEAGE_VIEW_COUNT_MISMATCH",
            "Input views and archived source bindings differ in count.",
        )
    for view, source in zip(views, sources, strict=True):
        expected_path = (
            input_root / PurePosixPath(source["output_path_relative_to_input_root"])
        ).as_posix()
        if (
            view["benchmark_id"] != source["benchmark_id"]
            or view["view_id"] != source["output_view_id"]
            or view["logical_path"] != expected_path
        ):
            raise InputValidationError(
                "INPUT_LINEAGE_VIEW_BINDING_MISMATCH",
                "A normalized view differs from its reviewed source binding.",
            )
        expected_lineage = [
            {
                "logical_source_id": source["logical_source_id"],
                "sha256": source["expected_file_sha256"],
                "role": "source_score_tensor",
            },
            {
                "logical_source_id": f"{source['logical_source_id']}.evidence",
                "sha256": source["evidence_summary_sha256"],
                "role": "scorer_receipt",
            },
        ]
        if view["source_lineage"] != expected_lineage:
            raise InputValidationError(
                "INPUT_LINEAGE_SOURCE_MISMATCH",
                "Normalized input lineage differs from the reviewed binding.",
            )
        derivation = view["derivation"]
        if derivation["script_sha256"] != builder_sha256:
            raise InputValidationError(
                "INPUT_LINEAGE_BUILDER_HASH_MISMATCH",
                "Normalized input was not produced by the reviewed builder bytes.",
            )
        expected_channels = []
        for source_channel in source["channels"]:
            expected_channels.append(
                {
                    "channel_id": source_channel["channel_id"],
                    "array_name": source_channel["output_array_name"],
                    "scorer_policy_id": source_channel["scorer_policy_id"],
                    "scorer_fingerprint_sha256": _scorer_fingerprint(
                        str(source_channel["scorer_policy_id"]),
                        source_channel["fingerprint_components"],
                    ),
                    "raw_response_source_sha256": source[
                        "raw_response_source_sha256"
                    ],
                    "selection_basis": source_channel["selection_basis"],
                    "audit_status": source_channel["audit_status"],
                }
            )
        observed_channels = [
            {
                key: channel[key]
                for key in (
                    "channel_id",
                    "array_name",
                    "scorer_policy_id",
                    "scorer_fingerprint_sha256",
                    "raw_response_source_sha256",
                    "selection_basis",
                    "audit_status",
                )
            }
            for channel in view["channel_arrays"]
        ]
        if observed_channels != expected_channels:
            raise InputValidationError(
                "INPUT_LINEAGE_CHANNEL_MISMATCH",
                "Normalized scorer metadata differs from the reviewed binding.",
            )

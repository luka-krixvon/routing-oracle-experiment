"""Build identity-bound canonical views from explicitly supplied archives.

The builder is the only component allowed to perform the two source-layout
normalizations declared in ``source_bindings_v1.json``.  It never discovers a
source path, never reads gold/completion payloads, and never computes a
scientific metric.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from .atomic import publish_directory_noreplace
from .canonical import (
    canonical_json_bytes,
    canonical_ndarray_sha256,
    canonical_sequence_sha256,
    compact_canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from .contract import (
    load_contract,
    load_strict_json,
    load_strict_json_bytes,
    validate_json_schema,
    validate_manifest_schema,
)
from .errors import ContractValidationError, InputValidationError
from .io import load_input_view, validate_manifest_against_contract
from .serialization import deterministic_npz_bytes


_BENCHMARK_ORDER = ("gsm8k", "math500", "gpqa_diamond")
_SUPPORTED_SOURCE_AXES = {
    ("model", "query", "draw"),
    ("query", "model", "draw"),
}


def load_source_bindings(
    binding_path: Path,
    schema_path: Path,
    contract: Mapping[str, Any],
    *,
    binding_payload: bytes | None = None,
    schema_payload: bytes | None = None,
) -> Mapping[str, Any]:
    """Load and cross-bind the archived-source normalization declaration."""

    binding = (
        load_strict_json(
            binding_path,
            error_type=ContractValidationError,
            error_code="SOURCE_BINDINGS_READ_ERROR",
        )
        if binding_payload is None
        else load_strict_json_bytes(
            binding_payload,
            error_type=ContractValidationError,
            error_code="SOURCE_BINDINGS_READ_ERROR",
        )
    )
    schema = (
        load_strict_json(
            schema_path,
            error_type=ContractValidationError,
            error_code="SOURCE_BINDINGS_SCHEMA_READ_ERROR",
        )
        if schema_payload is None
        else load_strict_json_bytes(
            schema_payload,
            error_type=ContractValidationError,
            error_code="SOURCE_BINDINGS_SCHEMA_READ_ERROR",
        )
    )
    validate_json_schema(
        binding,
        schema,
        error_type=ContractValidationError,
        error_code="SOURCE_BINDINGS_SCHEMA_INVALID",
    )
    if not isinstance(binding, Mapping):
        raise ContractValidationError(
            "SOURCE_BINDINGS_ROOT_INVALID",
            "The source-binding document must be a JSON object.",
        )
    if binding["analysis_contract_id"] != contract["contract_id"]:
        raise ContractValidationError(
            "SOURCE_BINDINGS_CONTRACT_MISMATCH",
            "The source bindings name a different analysis contract.",
        )
    benchmark_ids = tuple(item["benchmark_id"] for item in binding["sources"])
    if benchmark_ids != _BENCHMARK_ORDER:
        raise ContractValidationError(
            "SOURCE_BINDINGS_BENCHMARK_ORDER_MISMATCH",
            "Source bindings must follow the canonical benchmark order.",
        )

    output_paths = tuple(
        item["output_path_relative_to_input_root"] for item in binding["sources"]
    )
    if len(output_paths) != len(set(output_paths)):
        raise ContractValidationError(
            "SOURCE_BINDINGS_OUTPUT_PATH_COLLISION",
            "Every normalized benchmark view must have a unique output path.",
        )
    benchmarks = tuple(contract["benchmarks"])
    for source, benchmark in zip(binding["sources"], benchmarks, strict=True):
        if source["benchmark_id"] != benchmark["benchmark_id"]:
            raise ContractValidationError(
                "SOURCE_BINDINGS_BENCHMARK_MISMATCH",
                "A source binding does not match its benchmark declaration.",
            )
        if source["output_view_id"] != benchmark["input_view_id"]:
            raise ContractValidationError(
                "SOURCE_BINDINGS_VIEW_MISMATCH",
                "A source binding names a different output view.",
            )
        axes = tuple(source["source_axis_order"])
        if axes not in _SUPPORTED_SOURCE_AXES:
            raise ContractValidationError(
                "SOURCE_BINDINGS_AXIS_ORDER_UNSUPPORTED",
                "Only the two predeclared archived source layouts are supported.",
            )
        expected_channels = tuple(
            (item["channel_id"], item["array_name"], item["scorer_policy_id"])
            for item in benchmark["retained_scorer_channels"]
        )
        actual_channels = tuple(
            (
                item["channel_id"],
                item["output_array_name"],
                item["scorer_policy_id"],
            )
            for item in source["channels"]
        )
        if actual_channels != expected_channels:
            raise ContractValidationError(
                "SOURCE_BINDINGS_CHANNEL_MISMATCH",
                "Source channels do not match the retained scorer contract.",
            )
        for source_channel, contract_channel in zip(
            source["channels"], benchmark["retained_scorer_channels"], strict=True
        ):
            if contract_channel["role"] == "sensitivity":
                expected_metadata = (
                    "retained_sensitivity_channel",
                    "retained_sensitivity",
                )
            else:
                expected_metadata = (
                    (
                        "documented_symbolic_scorer_semantics"
                        if benchmark["benchmark_id"] == "math500"
                        else "documented_scorer_audit_post_output_developed"
                    ),
                    "retained_with_disclosure",
                )
            actual_metadata = (
                source_channel["selection_basis"],
                source_channel["audit_status"],
            )
            if actual_metadata != expected_metadata:
                raise ContractValidationError(
                    "SOURCE_BINDINGS_CHANNEL_ROLE_MISMATCH",
                    "Scorer provenance metadata conflicts with its contract role.",
                )
    return binding


def _validate_source_archive_members(payload: bytes, required: Sequence[str]) -> None:
    """Reject malformed or ambiguous NPZ containers without reading payloads."""

    try:
        with zipfile.ZipFile(io.BytesIO(payload), mode="r") as archive:
            names = tuple(item.filename for item in archive.infolist())
    except (OSError, zipfile.BadZipFile) as exc:
        raise InputValidationError(
            "SOURCE_NPZ_INVALID",
            "A declared archived source is not a readable NPZ file.",
        ) from exc
    if any(
        name.endswith("/")
        or "/" in name
        or "\\" in name
        or not name.endswith(".npy")
        for name in names
    ):
        raise InputValidationError(
            "SOURCE_NPZ_MEMBER_INVALID",
            "Archived source NPZ members must be flat NPY arrays.",
        )
    members = tuple(name[:-4] for name in names)
    if len(members) != len(set(members)):
        raise InputValidationError(
            "SOURCE_NPZ_DUPLICATE_MEMBER",
            "An archived source NPZ contains duplicate array members.",
        )
    if not set(required).issubset(members):
        raise InputValidationError(
            "SOURCE_NPZ_REQUIRED_ARRAY_MISSING",
            "An archived source is missing a required identity or scorer array.",
        )


def _unicode_identity(array: np.ndarray, *, count: int, axis: str) -> tuple[str, ...]:
    if array.dtype.kind != "U" or array.shape != (count,):
        raise InputValidationError(
            f"SOURCE_{axis.upper()}_IDENTITY_INVALID",
            f"The archived {axis} IDs must be an exact one-dimensional Unicode array.",
        )
    values = tuple(str(value) for value in array.tolist())
    if any(not value for value in values) or len(values) != len(set(values)):
        raise InputValidationError(
            f"SOURCE_{axis.upper()}_IDENTITY_INVALID",
            f"The archived {axis} IDs must be complete, nonempty, and unique.",
        )
    return values


def _minimal_unicode_array(values: Sequence[str]) -> np.ndarray:
    width = max(len(value) for value in values)
    return np.asarray(tuple(values), dtype=f"<U{width}")


def _scorer_fingerprint(
    scorer_policy_id: str,
    components: Mapping[str, Any],
) -> str:
    """Hash the declared scorer components with an explicit domain prefix."""

    payload = (
        b"routing-oracle.scorer-fingerprint.v1\x00"
        + compact_canonical_json_bytes(
            {
                "scorer_policy_id": scorer_policy_id,
                "fingerprint_components": dict(components),
            }
        )
    )
    return sha256_bytes(payload)


def _read_regular_file_once(
    path: Path,
    *,
    expected_sha256: str,
    invalid_code: str,
    hash_mismatch_code: str,
) -> bytes:
    """Read one immutable payload and verify the hash over those same bytes."""

    if path.is_symlink() or not path.is_file():
        raise InputValidationError(
            invalid_code,
            "An explicitly supplied provenance file is not a regular file.",
        )
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise InputValidationError(
            invalid_code,
            "An explicitly supplied provenance file cannot be read.",
        ) from exc
    if sha256_bytes(payload) != expected_sha256:
        raise InputValidationError(
            hash_mismatch_code,
            "An explicitly supplied provenance file has the wrong SHA-256.",
        )
    return payload


def _verify_large_regular_file_once(
    path: Path,
    *,
    expected_sha256: str,
) -> None:
    """Hash a potentially large raw-response artifact through one open FD."""

    if path.is_symlink() or not path.is_file():
        raise InputValidationError(
            "RAW_RESPONSE_SOURCE_INVALID",
            "An explicitly supplied raw-response artifact is not a regular file.",
        )
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise InputValidationError(
            "RAW_RESPONSE_SOURCE_READ_ERROR",
            "An explicitly supplied raw-response artifact cannot be read.",
        ) from exc
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise InputValidationError(
            "RAW_RESPONSE_SOURCE_CHANGED_DURING_HASH",
            "A raw-response artifact changed while its identity was verified.",
        )
    if digest.hexdigest() != expected_sha256:
        raise InputValidationError(
            "RAW_RESPONSE_SOURCE_HASH_MISMATCH",
            "A raw-response artifact has the wrong predeclared SHA-256.",
        )


def _normalize_one_source(
    *,
    source_path: Path,
    evidence_path: Path,
    raw_response_path: Path,
    source_spec: Mapping[str, Any],
    benchmark_spec: Mapping[str, Any],
    canonical_model_ids: tuple[str, ...],
    derivation_script_sha256: str,
    frozen_input_root_logical: PurePosixPath,
) -> tuple[dict[str, Any], bytes]:
    source_payload = _read_regular_file_once(
        source_path,
        expected_sha256=source_spec["expected_file_sha256"],
        invalid_code="SOURCE_FILE_INVALID",
        hash_mismatch_code="SOURCE_FILE_HASH_MISMATCH",
    )
    _read_regular_file_once(
        evidence_path,
        expected_sha256=source_spec["evidence_summary_sha256"],
        invalid_code="SOURCE_EVIDENCE_INVALID",
        hash_mismatch_code="SOURCE_EVIDENCE_HASH_MISMATCH",
    )
    _verify_large_regular_file_once(
        raw_response_path,
        expected_sha256=source_spec["raw_response_source_sha256"],
    )

    channel_specs = tuple(source_spec["channels"])
    required_names = (
        str(source_spec["source_model_ids_array"]),
        str(source_spec["source_query_ids_array"]),
        *(str(item["source_array_name"]) for item in channel_specs),
    )
    if len(required_names) != len(set(required_names)):
        raise ContractValidationError(
            "SOURCE_BINDINGS_ARRAY_NAME_COLLISION",
            "Source identity and scorer array names must be distinct.",
        )
    _validate_source_archive_members(source_payload, required_names)
    try:
        with np.load(io.BytesIO(source_payload), allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in required_names}
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise InputValidationError(
            "SOURCE_ARRAY_READ_ERROR",
            "A required source array cannot be read with pickle disabled.",
        ) from exc

    query_count = int(benchmark_spec["query_count"])
    draw_count = int(benchmark_spec["draw_count"])
    source_models = _unicode_identity(
        arrays[str(source_spec["source_model_ids_array"])],
        count=len(canonical_model_ids),
        axis="model",
    )
    query_ids = _unicode_identity(
        arrays[str(source_spec["source_query_ids_array"])],
        count=query_count,
        axis="query",
    )
    if set(source_models) != set(canonical_model_ids):
        raise InputValidationError(
            "SOURCE_MODEL_ID_SET_MISMATCH",
            "Archived source model IDs do not equal the canonical model set.",
        )
    source_index = {model_id: index for index, model_id in enumerate(source_models)}
    canonical_indices = np.asarray(
        [source_index[model_id] for model_id in canonical_model_ids], dtype=np.int64
    )

    source_axes = tuple(source_spec["source_axis_order"])
    source_dimensions = {
        "model": len(canonical_model_ids),
        "query": query_count,
        "draw": draw_count,
    }
    expected_source_shape = tuple(source_dimensions[axis] for axis in source_axes)
    transpose_axes = tuple(source_axes.index(axis) for axis in ("model", "query", "draw"))
    output_arrays: dict[str, np.ndarray] = {
        "model_ids": _minimal_unicode_array(canonical_model_ids),
        "query_ids": _minimal_unicode_array(query_ids),
        "draw_ids": np.arange(draw_count, dtype=np.int64),
    }
    channel_manifest: list[dict[str, Any]] = []
    for channel in channel_specs:
        raw = arrays[str(channel["source_array_name"])]
        if raw.dtype != np.dtype(np.uint8):
            raise InputValidationError(
                "SOURCE_TENSOR_DTYPE_MISMATCH",
                "Archived correctness tensors must have exact uint8 dtype.",
            )
        if raw.shape != expected_source_shape:
            raise InputValidationError(
                "SOURCE_TENSOR_SHAPE_MISMATCH",
                "An archived correctness tensor does not match its declared axes.",
            )
        if np.any((raw != 0) & (raw != 1)):
            raise InputValidationError(
                "SOURCE_TENSOR_VALUE_DOMAIN_INVALID",
                "Archived correctness tensors must contain only zero and one.",
            )
        canonical_layout = np.transpose(raw, axes=transpose_axes)
        canonical_layout = np.take(canonical_layout, canonical_indices, axis=0)
        canonical_layout = np.ascontiguousarray(canonical_layout)
        expected_output_shape = (len(canonical_model_ids), query_count, draw_count)
        if canonical_layout.shape != expected_output_shape:
            raise InputValidationError(
                "SOURCE_NORMALIZATION_SHAPE_MISMATCH",
                "Explicit source normalization did not produce canonical dimensions.",
            )
        output_name = str(channel["output_array_name"])
        output_arrays[output_name] = canonical_layout
        channel_manifest.append(
            {
                "channel_id": channel["channel_id"],
                "array_name": output_name,
                "array_sha256": canonical_ndarray_sha256(canonical_layout),
                "dtype": "uint8",
                "shape": list(expected_output_shape),
                "scorer_policy_id": channel["scorer_policy_id"],
                "scorer_fingerprint_sha256": _scorer_fingerprint(
                    str(channel["scorer_policy_id"]),
                    channel["fingerprint_components"]
                ),
                "raw_response_source_sha256": source_spec[
                    "raw_response_source_sha256"
                ],
                "selection_basis": channel["selection_basis"],
                "audit_status": channel["audit_status"],
            }
        )

    payload = deterministic_npz_bytes(output_arrays)
    relative_output = PurePosixPath(
        str(source_spec["output_path_relative_to_input_root"])
    )
    logical_path = (frozen_input_root_logical / relative_output).as_posix()
    operation = (
        "identity_preserving_normalization"
        if source_axes == ("model", "query", "draw")
        and source_models == canonical_model_ids
        else "id_bound_axis_normalization"
    )
    view = {
        "view_id": source_spec["output_view_id"],
        "benchmark_id": source_spec["benchmark_id"],
        "logical_path": logical_path,
        "file_sha256": sha256_bytes(payload),
        "size_bytes": len(payload),
        "format": "npz_no_pickle",
        "axis_order": ["model", "query", "draw"],
        "shape": [len(canonical_model_ids), query_count, draw_count],
        "ordered_model_ids": list(canonical_model_ids),
        "ordered_model_ids_sha256": canonical_sequence_sha256(canonical_model_ids),
        "ordered_query_ids_sha256": canonical_sequence_sha256(query_ids),
        "ordered_draw_ids": list(range(draw_count)),
        "ordered_draw_ids_sha256": canonical_sequence_sha256(range(draw_count)),
        "identity_arrays": {
            "model_ids": "model_ids",
            "query_ids": "query_ids",
            "draw_ids": "draw_ids",
        },
        "channel_arrays": channel_manifest,
        "source_lineage": [
            {
                "logical_source_id": source_spec["logical_source_id"],
                "sha256": source_spec["expected_file_sha256"],
                "role": "source_score_tensor",
            },
            {
                "logical_source_id": f"{source_spec['logical_source_id']}.evidence",
                "sha256": source_spec["evidence_summary_sha256"],
                "role": "scorer_receipt",
            },
        ],
        "derivation": {
            "derivation_id": "routing-oracle.explicit-input-normalization.v1",
            "script_sha256": derivation_script_sha256,
            "operation": operation,
            "automatic_axis_guessing": False,
            "outcome_dependent_filtering": False,
        },
    }

    return view, payload


def build_frozen_input_views(
    *,
    release_root: Path,
    contract_path: Path,
    contract_schema_path: Path,
    bindings_path: Path,
    bindings_schema_path: Path,
    manifest_schema_path: Path,
    source_paths: Mapping[str, Path],
    evidence_paths: Mapping[str, Path],
    raw_response_paths: Mapping[str, Path],
    status: str = "CANDIDATE",
) -> Mapping[str, Any]:
    """Create a new atomic frozen-input directory from three explicit sources.

    Input identity may be frozen before formal-result authorization because this
    operation computes no headline quantity. Existing output directories are
    never merged with or overwritten; only the runner is review-gated.
    """

    if status not in {"CANDIDATE", "FROZEN"}:
        raise InputValidationError(
            "INPUT_BUILD_STATUS_INVALID",
            "Input build status must be CANDIDATE or FROZEN.",
        )
    contract = load_contract(contract_path, contract_schema_path)
    bindings = load_source_bindings(bindings_path, bindings_schema_path, contract)
    supplied_ids = tuple(source_paths)
    if set(supplied_ids) != set(_BENCHMARK_ORDER) or len(supplied_ids) != 3:
        raise InputValidationError(
            "SOURCE_PATH_SET_MISMATCH",
            "Exactly one explicit source path is required for every benchmark.",
        )
    if set(evidence_paths) != set(_BENCHMARK_ORDER) or len(evidence_paths) != 3:
        raise InputValidationError(
            "SOURCE_EVIDENCE_PATH_SET_MISMATCH",
            "Exactly one explicit evidence path is required for every benchmark.",
        )
    if (
        set(raw_response_paths) != set(_BENCHMARK_ORDER)
        or len(raw_response_paths) != 3
    ):
        raise InputValidationError(
            "RAW_RESPONSE_PATH_SET_MISMATCH",
            "Exactly one explicit raw-response artifact is required per benchmark.",
        )

    if release_root.is_symlink():
        raise InputValidationError(
            "RELEASE_ROOT_INVALID",
            "The release root must not be a symlink.",
        )
    resolved_root = release_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise InputValidationError(
            "RELEASE_ROOT_INVALID",
            "The release root must be a real existing directory.",
        )
    manifest_logical = PurePosixPath(contract["input_manifest"]["logical_path"])
    frozen_input_root_logical = manifest_logical.parent
    destination = resolved_root.joinpath(*frozen_input_root_logical.parts)
    if destination.exists():
        raise InputValidationError(
            "INPUT_OUTPUT_ALREADY_EXISTS",
            "The frozen-input output directory must be new.",
        )
    destination_parent = destination.parent
    destination_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination_parent)
    )
    derivation_script_sha256 = sha256_file(Path(__file__))
    canonical_models = tuple(contract["model_pool"]["canonical_model_ids"])
    views: list[dict[str, Any]] = []
    try:
        for source_spec, benchmark_spec in zip(
            bindings["sources"], contract["benchmarks"], strict=True
        ):
            benchmark_id = str(source_spec["benchmark_id"])
            view, payload = _normalize_one_source(
                source_path=Path(source_paths[benchmark_id]),
                evidence_path=Path(evidence_paths[benchmark_id]),
                raw_response_path=Path(raw_response_paths[benchmark_id]),
                source_spec=source_spec,
                benchmark_spec=benchmark_spec,
                canonical_model_ids=canonical_models,
                derivation_script_sha256=derivation_script_sha256,
                frozen_input_root_logical=frozen_input_root_logical,
            )
            relative_inside = PurePosixPath(view["logical_path"]).relative_to(
                frozen_input_root_logical
            )
            output_path = staging.joinpath(*relative_inside.parts)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(payload)
            os.chmod(output_path, 0o644)
            views.append(view)

        manifest: dict[str, Any] = {
            "$schema": "../../schemas/frozen_input_manifest_v1.schema.json",
            "schema_version": "routing-oracle.frozen-input-manifest.v1",
            "manifest_id": contract["input_manifest"]["manifest_id"],
            "status": status,
            "analysis_contract_id": contract["contract_id"],
            "views": views,
            "global_guards": {
                "auto_discovery": False,
                "extra_files_are_fatal": True,
                "allow_pickle": False,
                "silent_axis_reorder": False,
                "cross_channel_identity_required": True,
                "absolute_source_paths_in_manifest": False,
                "raw_gold_or_completion_payloads_in_release_view": False,
            },
        }
        manifest_schema = load_strict_json(
            manifest_schema_path,
            error_type=InputValidationError,
            error_code="INPUT_MANIFEST_SCHEMA_READ_ERROR",
        )
        validate_manifest_schema(manifest, manifest_schema)
        validate_manifest_against_contract(
            manifest,
            contract,
            require_frozen=status == "FROZEN",
        )
        manifest_path = staging / manifest_logical.name
        manifest_path.write_bytes(canonical_json_bytes(manifest))
        os.chmod(manifest_path, 0o644)

        expected_staging_files = {manifest_path.resolve()}
        for view in views:
            relative_inside = PurePosixPath(view["logical_path"]).relative_to(
                frozen_input_root_logical
            )
            candidate = staging.joinpath(*relative_inside.parts)
            expected_staging_files.add(candidate.resolve())
            benchmark = next(
                item
                for item in contract["benchmarks"]
                if item["benchmark_id"] == view["benchmark_id"]
            )
            load_input_view(
                candidate,
                view_spec=view,
                benchmark_spec=benchmark,
                canonical_model_ids=canonical_models,
            )
        actual_staging_files = {
            item.resolve()
            for item in staging.rglob("*")
            if item.is_file() or item.is_symlink()
        }
        if actual_staging_files != expected_staging_files:
            raise InputValidationError(
                "INPUT_STAGING_ALLOWLIST_MISMATCH",
                "Candidate frozen-input contents differ from their exact allowlist.",
            )
        publish_directory_noreplace(staging, destination)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

"""Fail-closed loading for explicitly declared fixed correctness tensors."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import numpy as np

from .canonical import (
    canonical_json_bytes,
    canonical_ndarray_sha256,
    canonical_sequence_sha256,
    sha256_bytes,
)
from .contract import (
    load_contract,
    load_strict_json,
    load_strict_json_bytes,
    validate_contract,
    validate_manifest_schema,
)
from .errors import InputValidationError


@dataclass(frozen=True)
class InputView:
    """A validated, canonical ``(model, query, draw)`` input view.

    Channel arrays are read-only and keyed by scorer-channel ID.  The object
    intentionally carries no source path, preventing accidental serialization
    of author or VM filesystem identity into scientific outputs.
    """

    view_id: str
    benchmark_id: str
    file_sha256: str
    model_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    draw_ids: tuple[int, ...]
    channels: Mapping[str, np.ndarray]
    channel_array_names: Mapping[str, str]

    @property
    def shape(self) -> tuple[int, int, int]:
        first = next(iter(self.channels.values()))
        return tuple(first.shape)  # type: ignore[return-value]

    def channel(self, channel_id: str) -> np.ndarray:
        try:
            return self.channels[channel_id]
        except KeyError as exc:
            raise InputValidationError(
                "INPUT_CHANNEL_NOT_DECLARED",
                "The requested scorer channel is not declared for this view.",
            ) from exc


def resolve_declared_path(release_root: Path, logical_path: str) -> Path:
    """Resolve one manifest-declared POSIX path without discovery or escape."""

    if (
        not isinstance(logical_path, str)
        or not logical_path
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in logical_path
        )
    ):
        raise InputValidationError(
            "INPUT_LOGICAL_PATH_INVALID",
            "A declared input path must be a non-empty relative POSIX path.",
        )
    if "\\" in logical_path:
        raise InputValidationError(
            "INPUT_LOGICAL_PATH_INVALID",
            "A declared input path must use relative POSIX syntax.",
        )
    pure_path = PurePosixPath(logical_path)
    if (
        pure_path.is_absolute()
        or ".." in pure_path.parts
        or "." in pure_path.parts
        or pure_path.as_posix() != logical_path
    ):
        raise InputValidationError(
            "INPUT_PATH_ESCAPE_FORBIDDEN",
            "A declared input path must remain within the release root.",
        )
    try:
        if release_root.is_symlink():
            raise ValueError("release root symlink")
        resolved_root = release_root.resolve(strict=True)
        unresolved_candidate = resolved_root / Path(*pure_path.parts)
        current = resolved_root
        for part in pure_path.parts:
            current = current / part
            if current.exists() and current.is_symlink():
                raise ValueError("symlink path component")
        candidate = unresolved_candidate.resolve(strict=False)
        candidate.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise InputValidationError(
            "INPUT_PATH_ESCAPE_FORBIDDEN",
            "A declared input path cannot be resolved within the release root.",
        ) from exc
    return candidate


def _unique_mapping_item(
    items: Sequence[Mapping[str, Any]],
    *,
    field: str,
    value: str,
    missing_code: str,
    duplicate_code: str,
) -> Mapping[str, Any]:
    matches = tuple(item for item in items if item.get(field) == value)
    if not matches:
        raise InputValidationError(missing_code, "A required declaration is missing.")
    if len(matches) != 1:
        raise InputValidationError(
            duplicate_code,
            "A declaration that must be unique appears more than once.",
        )
    return matches[0]


def validate_manifest_against_contract(
    manifest: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    require_frozen: bool = False,
) -> None:
    """Validate all ID, ordering, shape, and scorer bindings across documents."""

    if manifest["manifest_id"] != contract["input_manifest"]["manifest_id"]:
        raise InputValidationError(
            "INPUT_MANIFEST_ID_MISMATCH",
            "The input manifest ID does not match the analysis contract.",
        )
    if manifest["analysis_contract_id"] != contract["contract_id"]:
        raise InputValidationError(
            "INPUT_CONTRACT_ID_MISMATCH",
            "The input manifest names a different analysis contract.",
        )
    if require_frozen and manifest["status"] != "FROZEN":
        raise InputValidationError(
            "INPUT_MANIFEST_NOT_FROZEN",
            "Formal execution requires a frozen input manifest.",
        )

    benchmarks = tuple(contract["benchmarks"])
    views = tuple(manifest["views"])
    expected_benchmark_ids = tuple(item["benchmark_id"] for item in benchmarks)
    actual_benchmark_ids = tuple(item["benchmark_id"] for item in views)
    if actual_benchmark_ids != expected_benchmark_ids:
        raise InputValidationError(
            "INPUT_VIEW_BENCHMARK_ORDER_MISMATCH",
            "Manifest views must match the contract benchmark order exactly.",
        )

    logical_paths = tuple(item["logical_path"] for item in views)
    if len(logical_paths) != len(set(logical_paths)):
        raise InputValidationError(
            "INPUT_DUPLICATE_LOGICAL_PATH",
            "Each frozen input view must have a unique logical path.",
        )

    canonical_models = tuple(contract["model_pool"]["canonical_model_ids"])
    for benchmark, view in zip(benchmarks, views, strict=True):
        if view["view_id"] != benchmark["input_view_id"]:
            raise InputValidationError(
                "INPUT_VIEW_ID_MISMATCH",
                "A manifest view ID does not match its benchmark contract.",
            )
        expected_shape = (
            len(canonical_models),
            int(benchmark["query_count"]),
            int(benchmark["draw_count"]),
        )
        if tuple(view["shape"]) != expected_shape:
            raise InputValidationError(
                "INPUT_DECLARED_SHAPE_MISMATCH",
                "A manifest shape does not match contract model/query/draw counts.",
            )
        if tuple(view["ordered_model_ids"]) != canonical_models:
            raise InputValidationError(
                "INPUT_MODEL_ORDER_MISMATCH",
                "Manifest model IDs must equal the canonical model order.",
            )
        if view["ordered_model_ids_sha256"] != canonical_sequence_sha256(
            canonical_models
        ):
            raise InputValidationError(
                "INPUT_MODEL_ID_HASH_MISMATCH",
                "Manifest model identity hash does not match its ordered IDs.",
            )
        expected_draw_ids = tuple(range(expected_shape[2]))
        if tuple(view["ordered_draw_ids"]) != expected_draw_ids:
            raise InputValidationError(
                "INPUT_DRAW_ORDER_MISMATCH",
                "Draw IDs must be the complete canonical ordered range.",
            )
        if view["ordered_draw_ids_sha256"] != canonical_sequence_sha256(
            expected_draw_ids
        ):
            raise InputValidationError(
                "INPUT_DRAW_ID_HASH_MISMATCH",
                "Manifest draw identity hash does not match its ordered IDs.",
            )

        contract_channels = tuple(benchmark["retained_scorer_channels"])
        manifest_channels = tuple(view["channel_arrays"])
        expected_channel_binding = tuple(
            (item["channel_id"], item["array_name"], item["scorer_policy_id"])
            for item in contract_channels
        )
        actual_channel_binding = tuple(
            (item["channel_id"], item["array_name"], item["scorer_policy_id"])
            for item in manifest_channels
        )
        if actual_channel_binding != expected_channel_binding:
            raise InputValidationError(
                "INPUT_CHANNEL_BINDING_MISMATCH",
                "Manifest scorer channels must exactly match contract order and IDs.",
            )
        for channel in manifest_channels:
            if tuple(channel["shape"]) != expected_shape:
                raise InputValidationError(
                    "INPUT_CHANNEL_DECLARED_SHAPE_MISMATCH",
                    "A scorer channel shape does not match its input view.",
                )
        if benchmark["same_raw_response_identity_required"]:
            raw_sources = {
                item["raw_response_source_sha256"] for item in manifest_channels
            }
            if len(raw_sources) != 1:
                raise InputValidationError(
                    "INPUT_CROSS_CHANNEL_IDENTITY_MISMATCH",
                    "Retained scorer channels do not bind to the same raw responses.",
                )


def load_manifest(
    manifest_path: Path,
    schema_path: Path,
    contract: Mapping[str, Any],
    *,
    require_frozen: bool = False,
) -> Mapping[str, Any]:
    """Load, schema-check, and contract-bind an explicit manifest path."""

    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise InputValidationError(
            "INPUT_MANIFEST_READ_ERROR",
            "The declared input manifest is missing or is a symlink.",
        )
    try:
        manifest_payload = manifest_path.read_bytes()
    except OSError as exc:
        raise InputValidationError(
            "INPUT_MANIFEST_READ_ERROR",
            "The declared input manifest cannot be read.",
        ) from exc
    manifest = load_strict_json_bytes(
        manifest_payload,
        error_type=InputValidationError,
        error_code="INPUT_MANIFEST_READ_ERROR",
    )
    schema = load_strict_json(
        schema_path,
        error_type=InputValidationError,
        error_code="INPUT_MANIFEST_SCHEMA_READ_ERROR",
    )
    checked = validate_manifest_schema(manifest, schema)
    if manifest_payload != canonical_json_bytes(checked):
        raise InputValidationError(
            "INPUT_MANIFEST_NOT_CANONICAL",
            "The frozen input manifest is not in canonical JSON encoding.",
        )
    validate_manifest_against_contract(
        checked,
        contract,
        require_frozen=require_frozen,
    )
    return checked


def _declared_npz_members(payload: bytes) -> tuple[str, ...]:
    try:
        with zipfile.ZipFile(io.BytesIO(payload), mode="r") as archive:
            names = tuple(item.filename for item in archive.infolist())
    except (OSError, zipfile.BadZipFile) as exc:
        raise InputValidationError(
            "INPUT_NPZ_INVALID",
            "A declared input is not a readable NPZ archive.",
        ) from exc

    if any(
        name.endswith("/")
        or "/" in name
        or "\\" in name
        or not name.endswith(".npy")
        for name in names
    ):
        raise InputValidationError(
            "INPUT_NPZ_MEMBER_INVALID",
            "NPZ members must be flat, named NPY arrays.",
        )
    members = tuple(name[:-4] for name in names)
    if len(members) != len(set(members)):
        raise InputValidationError(
            "INPUT_NPZ_DUPLICATE_MEMBER",
            "A declared NPZ contains duplicate array members.",
        )
    return members


def _read_npz_arrays(
    payload: bytes, expected_members: tuple[str, ...]
) -> dict[str, np.ndarray]:
    actual_members = _declared_npz_members(payload)
    if set(actual_members) != set(expected_members):
        missing = set(expected_members) - set(actual_members)
        code = "INPUT_NPZ_MISSING_ARRAY" if missing else "INPUT_NPZ_EXTRA_ARRAY"
        raise InputValidationError(
            code,
            "NPZ members do not exactly match the manifest declaration.",
        )
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in expected_members}
    except ValueError as exc:
        message = str(exc).lower()
        code = (
            "INPUT_PICKLE_FORBIDDEN"
            if "object arrays" in message or "allow_pickle" in message
            else "INPUT_NPZ_ARRAY_INVALID"
        )
        raise InputValidationError(
            code,
            "A declared NPZ array cannot be loaded with pickle disabled.",
        ) from exc
    except (OSError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise InputValidationError(
            "INPUT_NPZ_ARRAY_INVALID",
            "A declared NPZ array is missing or malformed.",
        ) from exc
    return arrays


def _validate_unicode_ids(
    array: np.ndarray,
    *,
    count: int,
    axis: str,
) -> tuple[str, ...]:
    prefix = axis.upper()
    if array.dtype.kind != "U":
        raise InputValidationError(
            f"INPUT_{prefix}_ID_DTYPE_MISMATCH",
            f"The {axis} identity array must use NumPy Unicode dtype.",
        )
    if array.shape != (count,):
        raise InputValidationError(
            f"INPUT_{prefix}_ID_SHAPE_MISMATCH",
            f"The {axis} identity array is incomplete or has the wrong rank.",
        )
    values = tuple(str(value) for value in array.tolist())
    if any(not value for value in values):
        raise InputValidationError(
            f"INPUT_{prefix}_ID_EMPTY",
            f"The {axis} identity array contains an empty identifier.",
        )
    if len(values) != len(set(values)):
        raise InputValidationError(
            f"INPUT_{prefix}_ID_DUPLICATE",
            f"The {axis} identity array contains duplicate identifiers.",
        )
    return values


def _validate_draw_ids(array: np.ndarray, *, count: int) -> tuple[int, ...]:
    if array.dtype != np.dtype("int64"):
        raise InputValidationError(
            "INPUT_DRAW_ID_DTYPE_MISMATCH",
            "The draw identity array must have exact int64 dtype.",
        )
    if array.shape != (count,):
        raise InputValidationError(
            "INPUT_DRAW_ID_SHAPE_MISMATCH",
            "The draw identity array is incomplete or has the wrong rank.",
        )
    values = tuple(int(value) for value in array.tolist())
    if len(values) != len(set(values)):
        raise InputValidationError(
            "INPUT_DRAW_ID_DUPLICATE",
            "The draw identity array contains duplicate identifiers.",
        )
    return values


def load_input_view(
    view_path: Path,
    *,
    view_spec: Mapping[str, Any],
    benchmark_spec: Mapping[str, Any],
    canonical_model_ids: Sequence[str],
) -> InputView:
    """Load one explicitly selected NPZ without cast, transpose, or discovery."""

    if view_spec["benchmark_id"] != benchmark_spec["benchmark_id"]:
        raise InputValidationError(
            "INPUT_VIEW_BENCHMARK_MISMATCH",
            "The selected input view belongs to a different benchmark.",
        )
    if view_spec.get("format") != "npz_no_pickle":
        raise InputValidationError(
            "INPUT_FORMAT_UNSUPPORTED",
            "Only explicitly declared no-pickle NPZ input views are supported.",
        )
    expected_shape = (
        len(canonical_model_ids),
        int(benchmark_spec["query_count"]),
        int(benchmark_spec["draw_count"]),
    )
    if tuple(view_spec["shape"]) != expected_shape:
        raise InputValidationError(
            "INPUT_DECLARED_SHAPE_MISMATCH",
            "The declared view shape does not match contract dimensions.",
        )
    if tuple(view_spec["axis_order"]) != ("model", "query", "draw"):
        raise InputValidationError(
            "INPUT_AXIS_ORDER_MISMATCH",
            "Only the canonical model-query-draw axis order is accepted.",
        )

    if view_path.is_symlink() or not view_path.is_file():
        raise InputValidationError(
            "INPUT_FILE_READ_ERROR",
            "A declared input file is missing, unreadable, or a symlink.",
        )
    try:
        payload = view_path.read_bytes()
    except OSError as exc:
        raise InputValidationError(
            "INPUT_FILE_READ_ERROR",
            "A declared input file is missing or unreadable.",
        ) from exc
    if len(payload) != int(view_spec["size_bytes"]):
        raise InputValidationError(
            "INPUT_FILE_SIZE_MISMATCH",
            "A declared input file size does not match the frozen manifest.",
        )
    payload_sha256 = sha256_bytes(payload)
    if payload_sha256 != view_spec["file_sha256"]:
        raise InputValidationError(
            "INPUT_FILE_HASH_MISMATCH",
            "A declared input file does not match its frozen SHA-256.",
        )

    identity_names = view_spec["identity_arrays"]
    channel_specs = tuple(view_spec["channel_arrays"])
    if not channel_specs:
        raise InputValidationError(
            "INPUT_CHANNEL_SET_EMPTY",
            "An input view must declare at least one scorer channel.",
        )
    if "retained_scorer_channels" in benchmark_spec:
        expected_binding = tuple(
            (item["channel_id"], item["array_name"], item["scorer_policy_id"])
            for item in benchmark_spec["retained_scorer_channels"]
        )
        actual_binding = tuple(
            (item["channel_id"], item["array_name"], item["scorer_policy_id"])
            for item in channel_specs
        )
        if actual_binding != expected_binding:
            raise InputValidationError(
                "INPUT_CHANNEL_BINDING_MISMATCH",
                "Input scorer channels do not exactly match the benchmark contract.",
            )
    if benchmark_spec.get("same_raw_response_identity_required"):
        raw_sources = {
            item["raw_response_source_sha256"] for item in channel_specs
        }
        if len(raw_sources) != 1:
            raise InputValidationError(
                "INPUT_CROSS_CHANNEL_IDENTITY_MISMATCH",
                "Retained scorer channels do not bind to the same raw responses.",
            )
    expected_members = (
        identity_names["model_ids"],
        identity_names["query_ids"],
        identity_names["draw_ids"],
        *(item["array_name"] for item in channel_specs),
    )
    if len(expected_members) != len(set(expected_members)):
        raise InputValidationError(
            "INPUT_DECLARED_ARRAY_NAME_DUPLICATE",
            "Identity and scorer arrays must have distinct declared names.",
        )
    arrays = _read_npz_arrays(payload, expected_members)

    model_ids = _validate_unicode_ids(
        arrays[identity_names["model_ids"]],
        count=expected_shape[0],
        axis="model",
    )
    query_ids = _validate_unicode_ids(
        arrays[identity_names["query_ids"]],
        count=expected_shape[1],
        axis="query",
    )
    draw_ids = _validate_draw_ids(
        arrays[identity_names["draw_ids"]],
        count=expected_shape[2],
    )

    canonical_models = tuple(canonical_model_ids)
    if model_ids != canonical_models or model_ids != tuple(
        view_spec["ordered_model_ids"]
    ):
        raise InputValidationError(
            "INPUT_MODEL_ORDER_MISMATCH",
            "Stored model IDs do not match the frozen canonical order.",
        )
    if canonical_sequence_sha256(model_ids) != view_spec["ordered_model_ids_sha256"]:
        raise InputValidationError(
            "INPUT_MODEL_ID_HASH_MISMATCH",
            "Stored model IDs do not match the frozen identity hash.",
        )
    if canonical_sequence_sha256(query_ids) != view_spec["ordered_query_ids_sha256"]:
        raise InputValidationError(
            "INPUT_QUERY_ID_HASH_MISMATCH",
            "Stored query IDs do not match the frozen identity hash.",
        )
    expected_draw_ids = tuple(range(expected_shape[2]))
    if draw_ids != expected_draw_ids or draw_ids != tuple(
        view_spec["ordered_draw_ids"]
    ):
        raise InputValidationError(
            "INPUT_DRAW_ORDER_MISMATCH",
            "Stored draw IDs do not match the complete canonical order.",
        )
    if canonical_sequence_sha256(draw_ids) != view_spec["ordered_draw_ids_sha256"]:
        raise InputValidationError(
            "INPUT_DRAW_ID_HASH_MISMATCH",
            "Stored draw IDs do not match the frozen identity hash.",
        )

    channels: dict[str, np.ndarray] = {}
    channel_array_names: dict[str, str] = {}
    for channel_spec in channel_specs:
        array = arrays[channel_spec["array_name"]]
        if channel_spec.get("dtype") != "uint8":
            raise InputValidationError(
                "INPUT_CHANNEL_DECLARED_DTYPE_MISMATCH",
                "A scorer channel is not declared as exact uint8.",
            )
        if array.dtype != np.dtype("uint8"):
            raise InputValidationError(
                "INPUT_TENSOR_DTYPE_MISMATCH",
                "Correctness tensors must have exact uint8 dtype; casting is forbidden.",
            )
        if array.shape != expected_shape:
            raise InputValidationError(
                "INPUT_TENSOR_SHAPE_MISMATCH",
                "A correctness tensor is not in canonical model-query-draw shape.",
            )
        if tuple(channel_spec["shape"]) != expected_shape:
            raise InputValidationError(
                "INPUT_CHANNEL_DECLARED_SHAPE_MISMATCH",
                "A channel manifest shape does not match contract dimensions.",
            )
        if np.any((array != 0) & (array != 1)):
            raise InputValidationError(
                "INPUT_TENSOR_VALUE_DOMAIN_INVALID",
                "Correctness tensors may contain only binary values zero and one.",
            )
        if canonical_ndarray_sha256(array) != channel_spec["array_sha256"]:
            raise InputValidationError(
                "INPUT_ARRAY_HASH_MISMATCH",
                "A correctness tensor does not match its canonical array hash.",
            )
        array.setflags(write=False)
        channels[channel_spec["channel_id"]] = array
        channel_array_names[channel_spec["channel_id"]] = channel_spec["array_name"]

    return InputView(
        view_id=str(view_spec["view_id"]),
        benchmark_id=str(view_spec["benchmark_id"]),
        file_sha256=payload_sha256,
        model_ids=model_ids,
        query_ids=query_ids,
        draw_ids=draw_ids,
        channels=MappingProxyType(channels),
        channel_array_names=MappingProxyType(channel_array_names),
    )


def _validate_input_directory_allowlist(
    release_root: Path,
    contract: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    """Reject extra files beside the manifest; never treat them as inputs."""

    manifest_path = resolve_declared_path(
        release_root, contract["input_manifest"]["logical_path"]
    )
    input_root = manifest_path.parent
    expected = {manifest_path}
    expected.update(
        resolve_declared_path(release_root, item["logical_path"])
        for item in manifest["views"]
    )
    try:
        actual = {
            item.resolve(strict=False)
            for item in input_root.rglob("*")
            if item.is_file() or item.is_symlink()
        }
    except OSError as exc:
        raise InputValidationError(
            "INPUT_DIRECTORY_READ_ERROR",
            "The declared frozen-input directory cannot be inspected.",
        ) from exc
    if actual != expected:
        raise InputValidationError(
            "INPUT_DIRECTORY_ALLOWLIST_MISMATCH",
            "Frozen-input directory contents differ from the explicit allowlist.",
        )


def load_all_input_views(
    release_root: Path,
    contract: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    require_frozen: bool = False,
) -> Mapping[str, InputView]:
    """Load every contract-declared view after its independent gate is checked."""

    validate_manifest_against_contract(
        manifest,
        contract,
        require_frozen=require_frozen,
    )
    _validate_input_directory_allowlist(release_root, contract, manifest)

    result: dict[str, InputView] = {}
    canonical_models = tuple(contract["model_pool"]["canonical_model_ids"])
    for benchmark in contract["benchmarks"]:
        benchmark_id = benchmark["benchmark_id"]
        view_spec = _unique_mapping_item(
            manifest["views"],
            field="benchmark_id",
            value=benchmark_id,
            missing_code="INPUT_VIEW_MISSING",
            duplicate_code="INPUT_VIEW_DUPLICATE",
        )
        view_path = resolve_declared_path(release_root, view_spec["logical_path"])
        result[benchmark_id] = load_input_view(
            view_path,
            view_spec=view_spec,
            benchmark_spec=benchmark,
            canonical_model_ids=canonical_models,
        )
    return MappingProxyType(result)


def load_input_bundle(
    release_root: Path,
    *,
    contract_logical_path: str,
    contract_schema_logical_path: str,
    manifest_schema_logical_path: str,
    require_frozen: bool = False,
    contract_payload: bytes | None = None,
    manifest_payload: bytes | None = None,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, InputView]]:
    """Load a bundle from paths or caller-provided read-once document bytes.

    This loader validates data identity but does not authorize a scientific
    run. The sole canonical formal runner verifies the external trust chain
    internally and passes the exact verified contract/input-manifest bytes.
    """

    contract_path = resolve_declared_path(release_root, contract_logical_path)
    contract_schema_path = resolve_declared_path(
        release_root, contract_schema_logical_path
    )
    manifest_schema_path = resolve_declared_path(
        release_root, manifest_schema_logical_path
    )
    if contract_payload is None:
        contract = load_contract(contract_path, contract_schema_path)
    else:
        contract_document = load_strict_json_bytes(
            contract_payload,
            error_type=InputValidationError,
            error_code="CONTRACT_READ_ERROR",
        )
        contract_schema = load_strict_json(
            contract_schema_path,
            error_type=InputValidationError,
            error_code="CONTRACT_SCHEMA_READ_ERROR",
        )
        contract = validate_contract(contract_document, contract_schema)
    manifest_path = resolve_declared_path(
        release_root, contract["input_manifest"]["logical_path"]
    )
    if manifest_payload is None:
        manifest = load_manifest(
            manifest_path,
            manifest_schema_path,
            contract,
            require_frozen=require_frozen,
        )
    else:
        manifest_document = load_strict_json_bytes(
            manifest_payload,
            error_type=InputValidationError,
            error_code="INPUT_MANIFEST_READ_ERROR",
        )
        manifest_schema = load_strict_json(
            manifest_schema_path,
            error_type=InputValidationError,
            error_code="INPUT_MANIFEST_SCHEMA_READ_ERROR",
        )
        manifest = validate_manifest_schema(manifest_document, manifest_schema)
        if manifest_payload != canonical_json_bytes(manifest):
            raise InputValidationError(
                "INPUT_MANIFEST_NOT_CANONICAL",
                "The frozen input manifest is not in canonical JSON encoding.",
            )
        validate_manifest_against_contract(
            manifest,
            contract,
            require_frozen=require_frozen,
        )
    views = load_all_input_views(
        release_root,
        contract,
        manifest,
        require_frozen=require_frozen,
    )
    return contract, manifest, views

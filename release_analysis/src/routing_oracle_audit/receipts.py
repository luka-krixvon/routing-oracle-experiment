"""Deterministic, identity-free manifests and scientific receipts.

The objects produced here intentionally contain no wall-clock time, host name,
working directory, user name, or environment dump.  A receipt identifies its
scientific inputs by logical IDs and complete SHA-256 digests.  The digest of
the receipt file itself belongs in an outer snapshot or bundle manifest; it is
never embedded in the receipt (which would create a self-hash cycle).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .canonical import canonical_json_bytes as release_canonical_json_bytes
from .errors import AuditError


SOURCE_MANIFEST_SCHEMA = "routing-oracle.source-manifest.v1"
ANALYSIS_RECEIPT_SCHEMA = "routing-oracle.analysis-receipt.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMAIL_VALUE_RE = re.compile(
    r"(?i)(?<![\w.+-])[\w.+-]{1,64}@[a-z0-9-]+(?:\.[a-z0-9-]+)+"
)
_ABSOLUTE_VALUE_RE = re.compile(
    r"(?<![\w.])/(?:Users|home|root|private|Volumes|mnt|workspace|var/folders|tmp)(?:/[^\s]+)+|"
    r"\b[A-Za-z]:\\(?:Users|Documents)\\[^\s]+"
)
_IPV4_VALUE_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_ISO_TIME_VALUE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\b")
_VOLATILE_KEYS = frozenset(
    {
        "absolute_path",
        "cwd",
        "ended_at",
        "env",
        "environment",
        "executed_at",
        "home",
        "host",
        "hostname",
        "machine",
        "started_at",
        "timestamp",
        "user",
        "username",
        "wall_clock",
        "working_directory",
    }
)


class ReceiptError(AuditError):
    """Raised when a receipt would be unstable or identity-bearing."""

    default_error_code = "RECEIPT_ERROR"


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize canonical indent-2 JSON without its conventional final LF."""

    return release_canonical_json_bytes(value)[:-1]


def stable_json_bytes(value: Any) -> bytes:
    """Return canonical JSON with one conventional trailing newline."""

    return release_canonical_json_bytes(value)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_path(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ReceiptError("logical paths must be non-empty POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ReceiptError(f"unsafe logical path: {value!r}")
    normalized = path.as_posix()
    if normalized != value:
        raise ReceiptError(f"non-canonical logical path: {value!r}")
    return normalized


def _sha256(value: str, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ReceiptError(f"{label} must be a lowercase 64-character SHA-256")
    return value


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", value):
        raise ReceiptError(f"{label} is not a stable identifier")
    return value


def _reject_volatile_keys(value: Any, location: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ReceiptError(f"non-string JSON key at {location}")
            folded_key = key.casefold().replace("-", "_")
            key_tokens = set(folded_key.split("_"))
            if folded_key in _VOLATILE_KEYS or key_tokens.intersection(_VOLATILE_KEYS):
                raise ReceiptError(f"volatile or identifying key {key!r} at {location}")
            _reject_volatile_keys(child, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_volatile_keys(child, f"{location}[{index}]")
    elif isinstance(value, str):
        patterns = (_EMAIL_VALUE_RE, _ABSOLUTE_VALUE_RE, _IPV4_VALUE_RE, _ISO_TIME_VALUE_RE)
        if any(pattern.search(value) is not None for pattern in patterns):
            raise ReceiptError(f"volatile or identifying string value at {location}")


def _reference(
    value: Mapping[str, Any],
    *,
    id_key: str,
    label: str,
    path_base: str,
) -> dict[str, Any]:
    expected = {id_key, "logical_path", "sha256"}
    extra = set(value) - expected
    missing = expected - set(value)
    if missing or extra:
        raise ReceiptError(
            f"{label} reference fields mismatch; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    return {
        id_key: _identifier(str(value[id_key]), f"{label}.{id_key}"),
        "logical_path": _logical_path(str(value["logical_path"])),
        "path_base": path_base,
        "sha256": _sha256(str(value["sha256"]), f"{label}.sha256"),
    }


def build_source_manifest(
    *,
    root: Path | str,
    manifest_id: str,
    logical_paths: Iterable[str],
    manifest_logical_path: str,
    roles: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Hash an explicit set of regular source files under ``root``.

    The returned manifest has no self digest.  Callers hash the serialized
    manifest and record that digest in the outer review snapshot or receipt.
    """

    root_path = Path(root)
    if root_path.is_symlink() or not root_path.is_dir():
        raise ReceiptError("source root must be a real directory, not a symlink")
    role_map = dict(roles or {})
    self_path = _logical_path(manifest_logical_path)
    supplied = [_logical_path(path) for path in logical_paths]
    if len(set(supplied)) != len(supplied):
        raise ReceiptError("source manifest contains duplicate logical paths")
    normalized = sorted(supplied)
    if not normalized:
        raise ReceiptError("source manifest may not be empty")
    if self_path in normalized:
        raise ReceiptError("source manifest may not include itself")
    if set(role_map) - set(normalized):
        raise ReceiptError("roles contain paths absent from the source manifest")

    entries: list[dict[str, Any]] = []
    for logical_path in normalized:
        candidate = root_path.joinpath(*PurePosixPath(logical_path).parts)
        _reject_symlink_components(root_path, candidate)
        if not candidate.is_file():
            raise ReceiptError(f"source entry is not a regular file: {logical_path}")
        role = role_map.get(logical_path, "source")
        _identifier(role, f"role for {logical_path}")
        try:
            payload = candidate.read_bytes()
        except OSError as exc:
            raise ReceiptError(
                f"cannot read source entry: {logical_path}"
            ) from exc
        entries.append(
            {
                "logical_path": logical_path,
                "role": role,
                "sha256": sha256_bytes(payload),
                "size_bytes": len(payload),
            }
        )

    return {
        "schema_version": SOURCE_MANIFEST_SCHEMA,
        "manifest_id": _identifier(manifest_id, "manifest_id"),
        "entries": entries,
    }


def build_analysis_receipt(
    *,
    receipt_id: str,
    analysis_id: str,
    contract: Mapping[str, Any],
    input_manifest: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    scientific_results: Sequence[Mapping[str, Any]],
    deterministic_parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a deterministic scientific receipt with full external hashes.

    ``contract`` uses ``contract_id``; the two manifests use ``manifest_id``;
    each scientific result uses ``result_id``.  Every reference also carries a
    complete SHA-256.  No execution-machine metadata is accepted.
    """

    results = [
        _reference(
            item,
            id_key="result_id",
            label=f"scientific_results[{index}]",
            path_base="receipt_directory",
        )
        for index, item in enumerate(scientific_results)
    ]
    results.sort(key=lambda item: (item["result_id"], item["logical_path"]))
    if not results:
        raise ReceiptError("at least one scientific result reference is required")
    if any(
        PurePosixPath(item["logical_path"]).name == "analysis_receipt.json"
        for item in results
    ):
        raise ReceiptError("analysis receipt may not list itself as a result")
    result_ids = [item["result_id"] for item in results]
    result_paths = [item["logical_path"] for item in results]
    if len(set(result_ids)) != len(result_ids) or len(set(result_paths)) != len(result_paths):
        raise ReceiptError("scientific result IDs and paths must be unique")

    parameters = dict(deterministic_parameters or {})
    _reject_volatile_keys(parameters, "$.deterministic_parameters")
    canonical_json_bytes(parameters)

    receipt: dict[str, Any] = {
        "schema_version": ANALYSIS_RECEIPT_SCHEMA,
        "receipt_id": _identifier(receipt_id, "receipt_id"),
        "analysis_id": _identifier(analysis_id, "analysis_id"),
        "contract": _reference(
            contract,
            id_key="contract_id",
            label="contract",
            path_base="release_root",
        ),
        "input_manifest": _reference(
            input_manifest,
            id_key="manifest_id",
            label="input_manifest",
            path_base="release_root",
        ),
        "source_manifest": _reference(
            source_manifest,
            id_key="manifest_id",
            label="source_manifest",
            path_base="release_root",
        ),
        "scientific_results": results,
        "deterministic_parameters": parameters,
    }
    _reject_volatile_keys(receipt)
    canonical_json_bytes(receipt)
    return receipt


def write_stable_json(path: Path | str, value: Any) -> None:
    """Atomically write stable JSON without following a destination symlink."""

    output_path = Path(path)
    if output_path.exists() and output_path.is_symlink():
        raise ReceiptError("refusing to replace a symlink destination")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = stable_json_bytes(value)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", dir=output_path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o644)
        os.replace(temporary_name, output_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _reject_symlink_components(root: Path, candidate: Path) -> None:
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise ReceiptError("path escapes source root") from exc
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ReceiptError(f"symlink component is forbidden: {relative.as_posix()}")

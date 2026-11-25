"""Fail-closed construction of a deterministic anonymous supplement ZIP."""

from __future__ import annotations

import ast
import hashlib
import io
import ipaddress
import json
import os
import re
import stat
import struct
import tempfile
import unicodedata
import zipfile
import zlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

import numpy as np

from .errors import PackagingError
from .contract import load_strict_json_bytes, validate_json_schema
from .receipts import stable_json_bytes


ALLOWLIST_SCHEMA = "routing-oracle.anonymous-allowlist.v1"
POLICY_SCHEMA = "routing-oracle.release-policy.v1"
BUNDLE_MANIFEST_SCHEMA = "routing-oracle.anonymous-bundle-manifest.v1"
MANIFEST_PATH = "anonymous_bundle_manifest.json"
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SUPPORTED_DECODERS = frozenset(
    {
        "utf8_text_v1",
        "json_utf8_v1",
        "numeric_npz_v1",
        "frozen_input_npz_v1",
        "static_svg_v1",
        "png_no_text_v1",
    }
)
_RESERVED_CONTROL_PATHS = frozenset(
    {
        MANIFEST_PATH,
        "release/anonymous_allowlist_v1.json",
        "release/release_policy_v1.json",
        "release/source_manifest_v1.json",
    }
)
_IDENTITY_METADATA_NAMES = frozenset(
    {"authors", "citation.cff", "codemeta.json", "maintainers", ".zenodo.json"}
)
_MAX_NPZ_MEMBER_BYTES = 1024 * 1024 * 1024
_MAX_NPZ_TOTAL_BYTES = 2 * 1024 * 1024 * 1024


@dataclass(frozen=True, order=True)
class LeakFinding:
    logical_path: str
    category: str
    evidence: str


@dataclass(frozen=True, slots=True)
class ExactJsonDocument:
    """One read-once JSON document and the exact bytes that bind it."""

    document: Mapping[str, Any]
    payload: bytes


def _separator_normalized(value: str) -> str:
    """Normalize case and interchangeable separators for policy matching."""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    characters = (
        " "
        if character == "_"
        or character.isspace()
        or unicodedata.category(character) == "Pd"
        else character
        for character in normalized
    )
    return re.sub(r" +", " ", "".join(characters))


def _contains_policy_phrase(surface: str, phrase: str) -> bool:
    """Match an exact phrase modulo case and separator spelling only."""

    return _separator_normalized(phrase) in _separator_normalized(surface)


def load_json_document(path: Path | str) -> dict[str, Any]:
    file_path = Path(path)
    try:
        def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, child in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = child
            return result

        value = json.loads(
            file_path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"forbidden numeric token {token}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise PackagingError(f"cannot load JSON policy {file_path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise PackagingError(f"JSON policy {file_path.name} must be an object")
    return value


def _document_and_exact_bytes(
    value: ExactJsonDocument | Mapping[str, Any] | Path | str,
    *,
    label: str,
) -> tuple[dict[str, Any], bytes]:
    """Return one strict document and the exact bytes bound into the bundle."""

    if isinstance(value, ExactJsonDocument):
        payload = bytes(value.payload)
        parsed = load_strict_json_bytes(
            payload,
            error_type=PackagingError,
            error_code="PACKAGING_CONTROL_JSON_INVALID",
        )
        if not isinstance(parsed, Mapping) or dict(parsed) != dict(value.document):
            raise PackagingError(f"{label} bytes differ from the read-once document")
        return dict(parsed), payload
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.is_symlink() or not path.is_file():
            raise PackagingError(f"{label} must be a regular JSON file")
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise PackagingError(f"{label} cannot be read") from exc
        parsed = load_strict_json_bytes(
            payload,
            error_type=PackagingError,
            error_code="PACKAGING_CONTROL_JSON_INVALID",
        )
        if not isinstance(parsed, Mapping):
            raise PackagingError(f"{label} must be a JSON object")
        return dict(parsed), payload
    document = dict(value)
    return document, stable_json_bytes(document)


def _deterministic_zip_bytes(entries: Mapping[str, bytes]) -> bytes:
    destination = io.BytesIO()
    with zipfile.ZipFile(
        destination, mode="w", compression=zipfile.ZIP_STORED
    ) as archive:
        for logical_path in sorted(entries):
            info = zipfile.ZipInfo(logical_path, date_time=_FIXED_ZIP_TIME)
            info.create_system = 3
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.internal_attr = 0
            info.flag_bits = 0
            info.extra = b""
            info.comment = b""
            archive.writestr(info, entries[logical_path])
        archive.comment = b""
    return destination.getvalue()


def scan_text(
    text: str,
    *,
    logical_path: str,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    """Scan decoded text for identity, machine, credential, and review traces."""

    path = _logical_path(logical_path)
    text = "\n".join(
        (
            text,
            unicodedata.normalize("NFC", text),
            unicodedata.normalize("NFKC", text),
        )
    )
    findings = list(scan_path(path, policy=policy))

    for literal in _string_list(policy, "forbidden_literals"):
        if _contains_policy_phrase(text, literal):
            findings.append(LeakFinding(path, "forbidden_literal", literal))

    for marker in _string_list(policy, "private_review_markers"):
        if _contains_policy_phrase(text, marker):
            findings.append(LeakFinding(path, "private_review_material", marker))
    findings.extend(
        _regex_findings(path, text, "private_review_material", _review_material_pattern())
    )

    findings.extend(_regex_findings(path, text, "email", _email_pattern()))
    findings.extend(_regex_findings(path, text, "orcid", _orcid_pattern()))
    findings.extend(_regex_findings(path, text, "absolute_path", _absolute_path_pattern()))
    findings.extend(_regex_findings(path, text, "git_remote", _git_remote_pattern()))
    findings.extend(
        _regex_findings(path, text, "git_metadata_reference", _git_metadata_pattern())
    )
    findings.extend(_regex_findings(path, text, "ssh_material", _ssh_pattern()))
    findings.extend(_regex_findings(path, text, "credential", _credential_pattern()))
    findings.extend(_regex_findings(path, text, "private_hostname", _hostname_pattern()))

    for candidate in _ip_candidates(text):
        try:
            ipaddress.ip_address(candidate.strip("[]"))
        except ValueError:
            continue
        findings.append(LeakFinding(path, "ip_address", candidate[:160]))

    declared_identity = _declared_author(text)
    if declared_identity is not None:
        findings.append(LeakFinding(path, "declared_author", declared_identity[:160]))

    return sorted(set(findings))


def scan_path(
    logical_path: str,
    *,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    path = _logical_path(logical_path)
    pure = PurePosixPath(path)
    findings: list[LeakFinding] = []
    forbidden_components = {item.casefold() for item in _string_list(policy, "forbidden_path_components")}
    forbidden_components.update({".git", ".ds_store"})
    for component in pure.parts:
        if component.casefold() in forbidden_components:
            findings.append(LeakFinding(path, "forbidden_path_component", component))
    for fragment in _string_list(policy, "forbidden_path_fragments"):
        if _contains_policy_phrase(path, fragment):
            findings.append(LeakFinding(path, "private_review_path", fragment))
    for literal in _string_list(policy, "forbidden_literals"):
        if _contains_policy_phrase(path, literal):
            findings.append(LeakFinding(path, "forbidden_literal_path", literal))
    if re.search(r"(?i)(?:^|/)[^/]*(?:claude|review|adjudicat|rebuttal)[^/]*(?:/|$)", path):
        findings.append(LeakFinding(path, "private_review_path", pure.name))
    if path in _RESERVED_CONTROL_PATHS:
        findings.append(LeakFinding(path, "private_control_file", path))
    if pure.name.casefold() in _IDENTITY_METADATA_NAMES:
        findings.append(LeakFinding(path, "identity_metadata_file", pure.name))
    for category, pattern in (
        ("email", _email_pattern()),
        ("orcid", _orcid_pattern()),
        ("git_remote", _git_remote_pattern()),
        ("git_metadata_reference", _git_metadata_pattern()),
        ("ssh_material", _ssh_pattern()),
        ("credential", _credential_pattern()),
        ("private_hostname", _hostname_pattern()),
    ):
        findings.extend(_regex_findings(path, path, category, pattern))
    for candidate in _ip_candidates(path):
        try:
            ipaddress.ip_address(candidate.strip("[]"))
        except ValueError:
            continue
        findings.append(LeakFinding(path, "ip_address", candidate[:160]))
    return sorted(set(findings))


def validate_release_inputs(
    *,
    source_root: Path | str,
    allowlist: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[LeakFinding]]:
    """Validate and scan every exact allowlist entry without writing output."""

    root = Path(source_root)
    if root.is_symlink() or not root.is_dir():
        raise PackagingError("source root must be a real directory, not a symlink")
    _validate_policy(policy)
    entries = _validate_allowlist(allowlist)

    validated: list[dict[str, Any]] = []
    findings: list[LeakFinding] = []
    for entry in entries:
        logical_path = entry["logical_path"]
        candidate = root.joinpath(*PurePosixPath(logical_path).parts)
        _reject_symlink_components(root, candidate)
        if not candidate.is_file():
            raise PackagingError(f"allowlisted path is not a regular file: {logical_path}")
        try:
            data = candidate.read_bytes()
        except OSError as exc:
            raise PackagingError(
                f"cannot read allowlisted path: {logical_path}"
            ) from exc
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != entry["sha256"]:
            raise PackagingError(
                f"SHA-256 mismatch for {logical_path}: expected {entry['sha256']}, got {actual_sha}"
            )
        findings.extend(scan_path(logical_path, policy=policy))
        findings.extend(
            _decode_and_scan(
                data,
                logical_path=logical_path,
                decoder=entry["decoder"],
                policy=policy,
            )
        )
        validated.append(
            {
                "logical_path": logical_path,
                "decoder": entry["decoder"],
                "sha256": actual_sha,
                "size_bytes": len(data),
                "data": data,
            }
        )
    return validated, sorted(set(findings))


def build_anonymous_zip(
    *,
    source_root: Path | str,
    output_path: Path | str,
    allowlist: ExactJsonDocument | Mapping[str, Any] | Path | str,
    policy: ExactJsonDocument | Mapping[str, Any] | Path | str,
    manifest_schema: Mapping[str, Any] | Path | str | None = None,
) -> dict[str, Any]:
    """Build a byte-stable ZIP from an exact, hash-pinned allowlist.

    The archive is uncompressed deliberately: fixed order, timestamp, mode,
    and stored bytes avoid zlib-version variation.  The generated in-archive
    manifest lists entry hashes but never attempts to include the ZIP's own
    hash, avoiding a circular digest.
    """

    allowlist_document, allowlist_bytes = _document_and_exact_bytes(
        allowlist,
        label="anonymous allowlist",
    )
    policy_document, policy_bytes = _document_and_exact_bytes(
        policy,
        label="release policy",
    )
    validated, findings = validate_release_inputs(
        source_root=source_root,
        allowlist=allowlist_document,
        policy=policy_document,
    )
    if findings:
        categories = ",".join(sorted({item.category for item in findings}))
        raise PackagingError(
            f"anonymous release scan failed with {len(findings)} finding(s): {categories}"
        )

    manifest = {
        "schema_version": BUNDLE_MANIFEST_SCHEMA,
        "bundle_id": _stable_identifier(allowlist_document.get("bundle_id"), "bundle_id"),
        "release_policy": {
            "policy_id": _stable_identifier(
                policy_document.get("policy_id"), "policy_id"
            ),
            "logical_path": "release/release_policy_v1.json",
        },
        "frozen_allowlist": {
            "bundle_id": _stable_identifier(
                allowlist_document.get("bundle_id"), "bundle_id"
            ),
            "logical_path": "release/anonymous_allowlist_v1.json",
            "sha256": hashlib.sha256(allowlist_bytes).hexdigest(),
        },
        "archive_format": {
            "compression": "stored",
            "entry_mode": "0644",
            "entry_timestamp": "1980-01-01T00:00:00Z",
            "ordering": "lexicographic_posix_path",
        },
        "entries": [
            {
                "logical_path": entry["logical_path"],
                "decoder": entry["decoder"],
                "sha256": entry["sha256"],
                "size_bytes": entry["size_bytes"],
            }
            for entry in validated
        ],
    }
    manifest["entries"].sort(key=lambda item: item["logical_path"])
    metadata_findings = scan_text(
        f"{manifest['bundle_id']}\n{manifest['release_policy']['policy_id']}",
        logical_path="bundle_metadata.txt",
        policy=policy_document,
    )
    if metadata_findings:
        first = metadata_findings[0]
        raise PackagingError(
            f"anonymous bundle metadata contains {first.category}"
        )
    if manifest_schema is not None:
        schema_document = (
            load_json_document(manifest_schema)
            if isinstance(manifest_schema, (str, Path))
            else dict(manifest_schema)
        )
        validate_json_schema(
            manifest,
            schema_document,
            error_type=PackagingError,
            error_code="ANONYMOUS_MANIFEST_SCHEMA_INVALID",
        )
    manifest_bytes = stable_json_bytes(manifest)

    archive_entries = {
        item["logical_path"]: item["data"] for item in validated
    }
    archive_entries[MANIFEST_PATH] = manifest_bytes

    destination = Path(output_path)
    if destination.exists():
        raise PackagingError("anonymous bundle output path must be new")
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive_payload = _deterministic_zip_bytes(archive_entries)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(archive_payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o644)
        try:
            os.link(temporary_name, destination)
        except FileExistsError as exc:
            raise PackagingError("anonymous bundle output path must remain new") from exc
        os.unlink(temporary_name)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return manifest


def verify_anonymous_zip(
    *,
    bundle_path: Path | str,
    policy: ExactJsonDocument | Mapping[str, Any] | Path | str,
    allowlist: ExactJsonDocument | Mapping[str, Any] | Path | str,
    manifest_schema: Mapping[str, Any] | Path | str,
    bundle_payload: bytes | None = None,
) -> dict[str, Any]:
    """Re-open a bundle and independently verify bytes, ZIP metadata, and scans."""

    policy_document, policy_bytes = _document_and_exact_bytes(
        policy,
        label="release policy",
    )
    allowlist_document, allowlist_bytes = _document_and_exact_bytes(
        allowlist,
        label="anonymous allowlist",
    )
    schema_document = (
        load_json_document(manifest_schema)
        if isinstance(manifest_schema, (str, Path))
        else dict(manifest_schema)
    )
    _validate_policy(policy_document)
    normalized_allowlist = _validate_allowlist(allowlist_document)
    if bundle_payload is None:
        path = Path(bundle_path)
        if path.is_symlink() or not path.is_file():
            raise PackagingError("anonymous bundle must be a regular ZIP file")
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise PackagingError("anonymous bundle cannot be read") from exc
    else:
        payload = bytes(bundle_payload)
    try:
        with zipfile.ZipFile(io.BytesIO(payload), mode="r") as archive:
            if archive.comment:
                raise PackagingError("anonymous ZIP comment is forbidden")
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or names != sorted(names):
                raise PackagingError("anonymous ZIP entries must be unique and ordered")
            if MANIFEST_PATH not in names:
                raise PackagingError("anonymous ZIP manifest is missing")
            extracted: dict[str, bytes] = {}
            expected_mode = stat.S_IFREG | 0o644
            for info in infos:
                logical_path = _logical_path(info.filename)
                if (
                    info.date_time != _FIXED_ZIP_TIME
                    or info.create_system != 3
                    or info.compress_type != zipfile.ZIP_STORED
                    or info.compress_size != info.file_size
                    or info.flag_bits & 0x1
                    or info.extra
                    or info.comment
                    or (info.external_attr >> 16) != expected_mode
                ):
                    raise PackagingError(
                        f"anonymous ZIP metadata is noncanonical: {logical_path}"
                    )
                extracted[logical_path] = archive.read(info)
    except (OSError, EOFError, zipfile.BadZipFile) as exc:
        raise PackagingError("anonymous bundle is not a valid deterministic ZIP") from exc

    manifest_bytes = extracted[MANIFEST_PATH]
    manifest = load_strict_json_bytes(
        manifest_bytes,
        error_type=PackagingError,
        error_code="ANONYMOUS_MANIFEST_JSON_INVALID",
    )
    if not isinstance(manifest, Mapping):
        raise PackagingError("anonymous bundle manifest must be an object")
    if stable_json_bytes(manifest) != manifest_bytes:
        raise PackagingError("anonymous bundle manifest is not canonically encoded")
    validate_json_schema(
        manifest,
        schema_document,
        error_type=PackagingError,
        error_code="ANONYMOUS_MANIFEST_SCHEMA_INVALID",
    )
    expected_policy = {
        "policy_id": policy_document["policy_id"],
        "logical_path": "release/release_policy_v1.json",
    }
    expected_allowlist = {
        "bundle_id": allowlist_document["bundle_id"],
        "logical_path": "release/anonymous_allowlist_v1.json",
        "sha256": hashlib.sha256(allowlist_bytes).hexdigest(),
    }
    if (
        manifest["bundle_id"] != allowlist_document["bundle_id"]
        or manifest["release_policy"] != expected_policy
        or manifest["frozen_allowlist"] != expected_allowlist
    ):
        raise PackagingError(
            "anonymous bundle does not bind the reviewed policy and frozen allowlist"
        )
    entries = tuple(manifest["entries"])
    entry_paths = tuple(str(item["logical_path"]) for item in entries)
    if entry_paths != tuple(sorted(entry_paths)) or len(entry_paths) != len(
        set(entry_paths)
    ):
        raise PackagingError(
            "anonymous bundle manifest entries must be unique and ordered"
        )
    expected_names = sorted([MANIFEST_PATH, *entry_paths])
    if sorted(extracted) != expected_names:
        raise PackagingError("anonymous ZIP contents differ from its manifest")
    allowlist_projection = [
        {
            "logical_path": str(item["logical_path"]),
            "decoder": str(item["decoder"]),
            "sha256": str(item["sha256"]),
        }
        for item in entries
    ]
    if allowlist_projection != normalized_allowlist:
        raise PackagingError(
            "anonymous bundle entries differ from the frozen allowlist"
        )
    findings: list[LeakFinding] = []
    for entry in entries:
        logical_path = _logical_path(entry["logical_path"])
        data = extracted[logical_path]
        if len(data) != int(entry["size_bytes"]) or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise PackagingError(f"anonymous bundle entry hash mismatch: {logical_path}")
        decoder = entry["decoder"]
        if decoder not in _SUPPORTED_DECODERS:
            raise PackagingError(f"anonymous bundle decoder is unsupported: {logical_path}")
        findings.extend(
            _decode_and_scan(
                data,
                logical_path=logical_path,
                decoder=decoder,
                policy=policy_document,
            )
        )
    if findings:
        first = sorted(set(findings))[0]
        raise PackagingError(
            f"anonymous bundle verification found {first.category} in {first.logical_path}"
        )
    if _deterministic_zip_bytes(extracted) != payload:
        raise PackagingError("anonymous bundle bytes are not canonical")
    return dict(manifest)


def _validate_policy(policy: Mapping[str, Any]) -> None:
    if policy.get("schema_version") != POLICY_SCHEMA:
        raise PackagingError("release policy schema_version mismatch")
    allowed = {
        "schema_version",
        "policy_id",
        "forbidden_literals",
        "forbidden_path_components",
        "forbidden_path_fragments",
        "private_review_markers",
    }
    extra = set(policy) - allowed
    if extra:
        raise PackagingError(f"unknown release policy fields: {sorted(extra)}")
    _stable_identifier(policy.get("policy_id"), "policy_id")
    for field in allowed - {"schema_version", "policy_id"}:
        _string_list(policy, field)


def _validate_allowlist(allowlist: Mapping[str, Any]) -> list[dict[str, str]]:
    if allowlist.get("schema_version") != ALLOWLIST_SCHEMA:
        raise PackagingError("anonymous allowlist schema_version mismatch")
    if allowlist.get("status") != "FROZEN":
        raise PackagingError("anonymous allowlist must have status FROZEN")
    _stable_identifier(allowlist.get("bundle_id"), "bundle_id")
    allowed_top = {"schema_version", "bundle_id", "status", "entries"}
    extra_top = set(allowlist) - allowed_top
    if extra_top:
        raise PackagingError(f"unknown anonymous allowlist fields: {sorted(extra_top)}")
    raw_entries = allowlist.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise PackagingError("anonymous allowlist must contain at least one entry")

    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping):
            raise PackagingError(f"allowlist entry {index} must be an object")
        expected = {"logical_path", "decoder", "sha256"}
        if set(raw) != expected:
            raise PackagingError(f"allowlist entry {index} must have exactly {sorted(expected)}")
        logical_path = _logical_path(raw["logical_path"])
        if logical_path in seen:
            raise PackagingError(f"duplicate allowlist path: {logical_path}")
        seen.add(logical_path)
        decoder = raw["decoder"]
        if decoder not in _SUPPORTED_DECODERS:
            raise PackagingError(f"unsupported decoder for {logical_path}: {decoder!r}")
        sha = raw["sha256"]
        if not isinstance(sha, str) or _SHA256_RE.fullmatch(sha) is None:
            raise PackagingError(f"invalid pinned SHA-256 for {logical_path}")
        normalized.append(
            {"logical_path": logical_path, "decoder": decoder, "sha256": sha}
        )
    if normalized != sorted(normalized, key=lambda item: item["logical_path"]):
        raise PackagingError(
            "anonymous allowlist entries must be lexicographically ordered"
        )
    return normalized


def _decode_and_scan(
    data: bytes,
    *,
    logical_path: str,
    decoder: str,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    if decoder in {"utf8_text_v1", "json_utf8_v1"}:
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise PackagingError(f"invalid UTF-8 in {logical_path}: {exc}") from exc
        if decoder == "json_utf8_v1":
            try:
                parsed = json.loads(
                    text,
                    object_pairs_hook=_reject_duplicate_json_pairs,
                    parse_constant=lambda token: (_ for _ in ()).throw(
                        ValueError(f"forbidden numeric token {token}")
                    ),
                )
            except (json.JSONDecodeError, ValueError) as exc:
                raise PackagingError(f"invalid JSON in {logical_path}: {exc}") from exc
            findings = scan_text(text, logical_path=logical_path, policy=policy)
            findings.extend(
                _scan_decoded_json_values(
                    parsed,
                    logical_path=logical_path,
                    policy=policy,
                )
            )
            return sorted(set(findings))
        return scan_text(text, logical_path=logical_path, policy=policy)
    if decoder == "numeric_npz_v1":
        return _scan_numeric_npz(data, logical_path=logical_path, policy=policy)
    if decoder == "frozen_input_npz_v1":
        return _scan_frozen_input_npz(
            data, logical_path=logical_path, policy=policy
        )
    if decoder == "png_no_text_v1":
        _validate_metadata_free_png(data, logical_path=logical_path)
        return list(scan_path(logical_path, policy=policy))
    if decoder == "static_svg_v1":
        return _scan_static_svg(data, logical_path=logical_path, policy=policy)
    raise PackagingError(f"no implementation for decoder {decoder!r}")


def _reject_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _scan_decoded_json_values(
    value: Any,
    *,
    logical_path: str,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    findings: list[LeakFinding] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            findings.extend(
                scan_text(str(key), logical_path=logical_path, policy=policy)
            )
            findings.extend(
                _scan_decoded_json_values(
                    child, logical_path=logical_path, policy=policy
                )
            )
    elif isinstance(value, list):
        for child in value:
            findings.extend(
                _scan_decoded_json_values(
                    child, logical_path=logical_path, policy=policy
                )
            )
    elif isinstance(value, str):
        findings.extend(scan_text(value, logical_path=logical_path, policy=policy))
    return sorted(set(findings))


def _scan_frozen_input_npz(
    data: bytes,
    *,
    logical_path: str,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    """Validate the exact normalized-view shape and scan its Unicode IDs."""

    findings = list(scan_path(logical_path, policy=policy))
    try:
        with zipfile.ZipFile(io.BytesIO(data), mode="r") as container:
            infos = container.infolist()
            if container.comment or not infos:
                raise PackagingError(f"invalid frozen-input NPZ: {logical_path}")
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise PackagingError(f"duplicate frozen-input NPZ member: {logical_path}")
            total_size = 0
            for info in infos:
                member = _logical_path(info.filename)
                if "/" in member or not member.endswith(".npy"):
                    raise PackagingError(
                        f"invalid frozen-input member {member} in {logical_path}"
                    )
                if info.flag_bits & 0x1:
                    raise PackagingError(f"encrypted NPZ member is forbidden: {logical_path}")
                if info.extra or info.comment:
                    raise PackagingError(
                        f"frozen-input NPZ member metadata is forbidden: {logical_path}"
                    )
                if info.file_size > _MAX_NPZ_MEMBER_BYTES:
                    raise PackagingError(f"oversized NPZ member: {logical_path}")
                total_size += info.file_size
                if total_size > _MAX_NPZ_TOTAL_BYTES:
                    raise PackagingError(f"oversized NPZ payload: {logical_path}")
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise PackagingError(f"symlink NPZ member is forbidden: {logical_path}")
                member_path = f"{logical_path}/{member}"
                findings.extend(scan_path(member_path, policy=policy))
                findings.extend(
                    _scan_npy_header(
                        container.read(info),
                        logical_path=member_path,
                        policy=policy,
                        container=logical_path,
                        member=member,
                    )
                )
    except (OSError, zipfile.BadZipFile) as exc:
        raise PackagingError(f"invalid frozen-input NPZ {logical_path}: {exc}") from exc

    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            member_names = tuple(archive.files)
            required_ids = {"model_ids", "query_ids", "draw_ids"}
            channel_names = tuple(
                name for name in member_names if name not in required_ids
            )
            if not required_ids.issubset(member_names) or not (2 <= len(channel_names) <= 3):
                raise PackagingError(
                    f"frozen-input member set is incomplete: {logical_path}"
                )
            if any(re.fullmatch(r"b_[a-z0-9_]+", name) is None for name in channel_names):
                raise PackagingError(
                    f"unexpected frozen-input channel name: {logical_path}"
                )
            model_ids = archive["model_ids"]
            query_ids = archive["query_ids"]
            draw_ids = archive["draw_ids"]
            if (
                model_ids.dtype.kind != "U"
                or model_ids.shape != (11,)
                or query_ids.dtype.kind != "U"
                or query_ids.ndim != 1
                or query_ids.size == 0
                or draw_ids.dtype != np.dtype(np.int64)
                or draw_ids.shape != (30,)
                or not np.array_equal(draw_ids, np.arange(30, dtype=np.int64))
            ):
                raise PackagingError(
                    f"frozen-input identity arrays are invalid: {logical_path}"
                )
            model_values = tuple(str(value) for value in model_ids.tolist())
            query_values = tuple(str(value) for value in query_ids.tolist())
            if (
                any(not value for value in (*model_values, *query_values))
                or len(set(model_values)) != 11
                or len(set(query_values)) != len(query_values)
            ):
                raise PackagingError(
                    f"frozen-input identities are incomplete: {logical_path}"
                )
            expected_shape = (11, len(query_values), 30)
            for name in channel_names:
                tensor = archive[name]
                if (
                    tensor.dtype != np.dtype(np.uint8)
                    or tensor.shape != expected_shape
                    or np.any((tensor != 0) & (tensor != 1))
                ):
                    raise PackagingError(
                        f"frozen-input correctness tensor is invalid: {logical_path}"
                    )
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise PackagingError(f"cannot load frozen-input NPZ: {logical_path}") from exc

    for value in (*model_values, *query_values):
        findings.extend(scan_text(value, logical_path=logical_path, policy=policy))
    return sorted(set(findings))


def _scan_numeric_npz(
    data: bytes,
    *,
    logical_path: str,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data), mode="r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise PackagingError(f"invalid NPZ container {logical_path}: {exc}") from exc
    findings = list(scan_path(logical_path, policy=policy))
    with archive:
        if archive.comment:
            raise PackagingError(f"NPZ archive comment is forbidden: {logical_path}")
        infos = archive.infolist()
        if not infos:
            raise PackagingError(f"empty NPZ container: {logical_path}")
        seen: set[str] = set()
        total_size = 0
        for info in infos:
            member = _logical_path(info.filename)
            if member in seen:
                raise PackagingError(f"duplicate NPZ member {member} in {logical_path}")
            seen.add(member)
            if not member.endswith(".npy"):
                raise PackagingError(f"non-NPY member {member} in numeric NPZ {logical_path}")
            if info.flag_bits & 0x1:
                raise PackagingError(f"encrypted NPZ member {member} is forbidden")
            if info.extra or info.comment:
                raise PackagingError(
                    f"NPZ member metadata is forbidden in {logical_path}"
                )
            if info.file_size > _MAX_NPZ_MEMBER_BYTES:
                raise PackagingError(f"oversized NPZ member {member} in {logical_path}")
            total_size += info.file_size
            if total_size > _MAX_NPZ_TOTAL_BYTES:
                raise PackagingError(f"oversized NPZ payload in {logical_path}")
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise PackagingError(f"symlink NPZ member {member} is forbidden")
            member_path = f"{logical_path}/{member}"
            findings.extend(scan_path(member_path, policy=policy))
            payload = archive.read(info)
            findings.extend(
                _scan_npy_header(
                    payload,
                    logical_path=member_path,
                    policy=policy,
                    container=logical_path,
                    member=member,
                )
            )
            _validate_numeric_npy(payload, container=logical_path, member=member)
    return findings


def _read_npy_header(
    data: bytes, *, container: str, member: str
) -> tuple[int, int, str]:
    if not data.startswith(b"\x93NUMPY") or len(data) < 10:
        raise PackagingError(f"invalid NPY header in {container}:{member}")
    major, minor = data[6], data[7]
    if (major, minor) == (1, 0):
        header_start = 10
        header_length = struct.unpack("<H", data[8:10])[0]
    elif major in {2, 3} and minor == 0:
        if len(data) < 12:
            raise PackagingError(f"truncated NPY header in {container}:{member}")
        header_start = 12
        header_length = struct.unpack("<I", data[8:12])[0]
    else:
        raise PackagingError(f"unsupported NPY version in {container}:{member}")
    header_end = header_start + header_length
    if header_end > len(data):
        raise PackagingError(f"truncated NPY header in {container}:{member}")
    encoding = "utf-8" if major == 3 else "latin1"
    try:
        header_text = data[header_start:header_end].decode(encoding)
    except UnicodeError as exc:
        raise PackagingError(f"unreadable NPY header in {container}:{member}") from exc
    return major, header_end, header_text


def _scan_npy_header(
    data: bytes,
    *,
    logical_path: str,
    policy: Mapping[str, Any],
    container: str,
    member: str,
) -> list[LeakFinding]:
    _, _, header_text = _read_npy_header(
        data, container=container, member=member
    )
    if "#" in header_text:
        raise PackagingError(f"NPY header metadata is forbidden in {container}")
    return scan_text(header_text, logical_path=logical_path, policy=policy)


def _validate_numeric_npy(data: bytes, *, container: str, member: str) -> None:
    _, header_end, header_text = _read_npy_header(
        data, container=container, member=member
    )
    try:
        header = ast.literal_eval(header_text.strip())
    except (UnicodeError, SyntaxError, ValueError) as exc:
        raise PackagingError(f"unreadable NPY header in {container}:{member}") from exc
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise PackagingError(f"non-canonical NPY header in {container}:{member}")
    descriptor = header["descr"]
    descriptor_match = (
        re.fullmatch(r"[<>=|]?[?bBhHiIlLqQufdFD]([0-9]+)?", descriptor)
        if isinstance(descriptor, str)
        else None
    )
    if descriptor_match is None:
        raise PackagingError(f"non-numeric or object dtype in {container}:{member}")
    if not isinstance(header["fortran_order"], bool):
        raise PackagingError(f"invalid fortran_order in {container}:{member}")
    shape = header["shape"]
    if not isinstance(shape, tuple) or any(
        not isinstance(size, int) or isinstance(size, bool) or size < 0 for size in shape
    ):
        raise PackagingError(f"invalid array shape in {container}:{member}")
    size_suffix = descriptor_match.group(1)
    if size_suffix is None:
        raise PackagingError(f"numeric dtype must state an item size in {container}:{member}")
    item_size = int(size_suffix)
    if item_size <= 0:
        raise PackagingError(f"invalid dtype item size in {container}:{member}")
    element_count = 1
    for axis_size in shape:
        element_count *= axis_size
    expected_payload = element_count * item_size
    if len(data) - header_end != expected_payload:
        raise PackagingError(f"NPY payload length mismatch in {container}:{member}")


def _scan_static_svg(
    data: bytes,
    *,
    logical_path: str,
    policy: Mapping[str, Any],
) -> list[LeakFinding]:
    """Accept only the small, static SVG subset emitted by this release."""

    if len(data) > 10 * 1024 * 1024:
        raise PackagingError(f"oversized SVG payload: {logical_path}")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise PackagingError(f"invalid UTF-8 SVG: {logical_path}") from exc
    lowered = text.casefold()
    forbidden_literals = (
        "<!doctype",
        "<!entity",
        "<!--",
        "<?",
        "javascript:",
        "data:",
        "@import",
        "url(",
    )
    if any(marker in lowered for marker in forbidden_literals):
        raise PackagingError(f"active or external SVG content is forbidden: {logical_path}")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise PackagingError(f"invalid SVG XML: {logical_path}") from exc
    namespace = "{http://www.w3.org/2000/svg}"
    allowed_tags = {"svg", "style", "text", "line", "rect", "polyline", "circle"}
    if root.tag != f"{namespace}svg":
        raise PackagingError(f"SVG root namespace is invalid: {logical_path}")
    active_value_markers = (
        "javascript:",
        "data:",
        "@import",
        "url(",
        "http://",
        "https://",
        "//",
    )
    findings = list(scan_text(text, logical_path=logical_path, policy=policy))
    for element in root.iter():
        if not isinstance(element.tag, str) or not element.tag.startswith(namespace):
            raise PackagingError(f"foreign SVG namespace is forbidden: {logical_path}")
        local_tag = element.tag.removeprefix(namespace)
        if local_tag not in allowed_tags:
            raise PackagingError(f"unsupported SVG element is forbidden: {logical_path}")
        for node_text in (element.text, element.tail):
            if node_text is not None and any(
                marker in node_text.casefold() for marker in active_value_markers
            ):
                raise PackagingError(
                    f"active or external SVG text is forbidden: {logical_path}"
                )
            if node_text is not None:
                if local_tag == "style" and "\\" in node_text:
                    raise PackagingError(
                        f"escaped SVG style content is forbidden: {logical_path}"
                    )
                findings.extend(
                    scan_text(node_text, logical_path=logical_path, policy=policy)
                )
        for raw_name, raw_value in element.attrib.items():
            local_name = raw_name.rsplit("}", 1)[-1].casefold()
            value = raw_value.casefold()
            if (
                local_name.startswith("on")
                or local_name in {"href", "src"}
                or local_name == "style"
                or "\\" in raw_value
                or any(marker in value for marker in active_value_markers)
            ):
                raise PackagingError(f"active SVG attribute is forbidden: {logical_path}")
            findings.extend(
                scan_text(raw_value, logical_path=logical_path, policy=policy)
            )
    return sorted(set(findings))


def _validate_metadata_free_png(data: bytes, *, logical_path: str) -> None:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise PackagingError(f"invalid PNG signature: {logical_path}")
    position = 8
    seen_iend = False
    seen_ihdr = False
    seen_idat = False
    forbidden = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"iCCP", b"tIME"}
    allowed = {
        b"IHDR",
        b"PLTE",
        b"IDAT",
        b"IEND",
        b"tRNS",
        b"gAMA",
        b"cHRM",
        b"sRGB",
        b"pHYs",
        b"bKGD",
        b"sBIT",
    }
    while position + 12 <= len(data):
        length = struct.unpack(">I", data[position : position + 4])[0]
        chunk_type = data[position + 4 : position + 8]
        chunk_end = position + 12 + length
        if chunk_end > len(data):
            raise PackagingError(f"truncated PNG chunk: {logical_path}")
        payload = data[position + 8 : position + 8 + length]
        expected_crc = struct.unpack(">I", data[position + 8 + length : chunk_end])[0]
        if zlib.crc32(chunk_type + payload) & 0xFFFFFFFF != expected_crc:
            raise PackagingError(f"PNG CRC mismatch: {logical_path}")
        if chunk_type in forbidden:
            raise PackagingError(f"identity-bearing PNG metadata chunk is forbidden: {logical_path}")
        if chunk_type not in allowed:
            raise PackagingError(f"unrecognized PNG chunk is forbidden: {logical_path}")
        if not seen_ihdr and chunk_type != b"IHDR":
            raise PackagingError(f"PNG must begin with IHDR: {logical_path}")
        if chunk_type == b"IHDR":
            if seen_ihdr or length != 13:
                raise PackagingError(f"invalid or duplicate PNG IHDR: {logical_path}")
            seen_ihdr = True
        elif chunk_type == b"IDAT":
            seen_idat = True
        position = chunk_end
        if chunk_type == b"IEND":
            if length != 0 or not seen_idat:
                raise PackagingError(f"invalid PNG IEND or missing IDAT: {logical_path}")
            seen_iend = True
            break
    if not seen_iend or position != len(data):
        raise PackagingError(f"PNG must end exactly at IEND: {logical_path}")


def _logical_path(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise PackagingError("logical paths must be non-empty canonical POSIX paths")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise PackagingError(f"unsafe logical path: {value!r}")
    normalized = pure.as_posix()
    if normalized != value:
        raise PackagingError(f"non-canonical logical path: {value!r}")
    return normalized


def _reject_symlink_components(root: Path, candidate: Path) -> None:
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise PackagingError("allowlisted path escapes source root") from exc
    current = root
    for part in relative.parts:
        current = current / part
        try:
            status = current.lstat()
        except FileNotFoundError as exc:
            raise PackagingError(f"missing allowlisted path: {relative.as_posix()}") from exc
        if stat.S_ISLNK(status.st_mode):
            raise PackagingError(f"symlink component is forbidden: {relative.as_posix()}")


def _stable_identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9][a-z0-9._-]*", value) is None:
        raise PackagingError(f"{label} is not a stable identifier")
    return value


def _string_list(policy: Mapping[str, Any], field: str) -> list[str]:
    value = policy.get(field, [])
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise PackagingError(f"release policy field {field} must be a list of non-empty strings")
    return value


def _regex_findings(
    logical_path: str,
    text: str,
    category: str,
    pattern: re.Pattern[str],
) -> Iterable[LeakFinding]:
    for match in pattern.finditer(text):
        evidence = " ".join(match.group(0).split())[:160]
        yield LeakFinding(logical_path, category, evidence)


def _email_pattern() -> re.Pattern[str]:
    return re.compile(r"(?i)(?<![\w.+-])[\w.+-]{1,64}@[a-z0-9-]+(?:\.[a-z0-9-]+)+")


def _orcid_pattern() -> re.Pattern[str]:
    return re.compile(r"(?i)\b(?:orcid\s*[:/]?\s*)?\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")


def _absolute_path_pattern() -> re.Pattern[str]:
    roots = "Users|home|root|private|Volumes|mnt|workspace|var/folders|tmp"
    return re.compile(rf"(?<![\w.])/(?:{roots})(?:/[A-Za-z0-9_.@+ -]+)+|\b[A-Za-z]:\\(?:Users|Documents)\\[^\s]+")


def _git_remote_pattern() -> re.Pattern[str]:
    return re.compile(
        r"(?i)(?:\bgit@[a-z0-9.-]+:[^\s]+|\b(?:ssh|git)://[^\s]+|"
        r"\bhttps?://(?:www\.)?(?:github|gitlab|bitbucket)\.[^\s/]+/[^\s/]+/[^\s]+|"
        r"\bhttps?://[^\s]+\.git(?:\s|$)|\bgit\s+remote\s+add\s+\S+\s+\S+|"
        r"remote\.origin\.url|\[remote\s+[\"']origin[\"']\])"
    )


def _git_metadata_pattern() -> re.Pattern[str]:
    return re.compile(r"(?i)(?:^|[\s\"'(])\.git/(?:config|objects|refs|HEAD|logs)\b")


def _ssh_pattern() -> re.Pattern[str]:
    private_key_marker = re.escape("-" * 5 + "BEGIN " + "PRIVATE KEY" + "-" * 5)
    return re.compile(
        rf"(?im)(?:^\s*ssh(?:\s+-\S+)*\s+[^\s]+@[^\s]+|"
        rf"^\s*(?:IdentityFile|ProxyJump|HostName)\s+\S+|{private_key_marker})"
    )


def _credential_pattern() -> re.Pattern[str]:
    return re.compile(
        r"(?i)(?:\b(?:api[_-]?key|access[_-]?token|secret|password|authorization)\s*[:=]\s*[\"']?"
        r"[A-Za-z0-9_./+=-]{12,}|\bbearer\s+[A-Za-z0-9_./+=-]{12,}|"
        r"\b(?:gh[pousr]_|sk-[A-Za-z0-9]|hf_)[A-Za-z0-9_-]{16,})"
    )


def _review_material_pattern() -> re.Pattern[str]:
    return re.compile(
        r"(?im)(?:^\s*#{1,6}\s+P[012](?:\s|:)|^\s*(?:overall\s+verdict|reviewer\s+finding)\s*:)"
    )


def _hostname_pattern() -> re.Pattern[str]:
    return re.compile(
        r"(?i)(?:\b[a-z0-9][a-z0-9.-]{1,62}\.(?:local|internal|lan|home)\b|"
        r"\b(?:hostname|machine)\s*[:=]\s*[\"']?(?!anonymous\b|redacted\b)[a-z0-9][a-z0-9._-]{1,62})"
    )


def _ip_candidates(text: str) -> Iterable[str]:
    ipv4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
    ipv6 = re.compile(r"(?<![\w:])\[?(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}\]?(?![\w:])")
    yield from (match.group(0) for match in ipv4.finditer(text))
    yield from (match.group(0) for match in ipv6.finditer(text) if ":" in match.group(0))


def _declared_author(text: str) -> str | None:
    patterns = (
        re.compile(r"(?im)^\s*(?:author|authors|corresponding[_ -]?author)\s*[:=]\s*[\"'{]?\s*([^\n}\"']+)"),
        re.compile(r"(?is)\\author\s*\{\s*([^{}]+?)\s*\}"),
        re.compile(r"(?im)[\"']author(?:s)?[\"']\s*:\s*[\"']([^\"']+)[\"']"),
    )
    for pattern in patterns:
        match = pattern.search(text)
        if match is None:
            continue
        value = " ".join(match.group(1).split())
        if value.casefold() not in {"anonymous", "anonymous authors", "redacted"}:
            return value
    return None

"""Canonical encodings and hashes shared by inputs, outputs, and receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .errors import InputValidationError, ScientificInvariantError


_NDARRAY_HASH_DOMAIN = b"routing-oracle.ndarray.v1\x00"


def canonical_json_bytes(value: Any) -> bytes:
    """Encode the release's human-readable canonical JSON representation."""

    try:
        rendered = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise ScientificInvariantError(
            "CANONICAL_JSON_INVALID",
            "Value cannot be represented as finite canonical JSON.",
        ) from exc
    return (rendered + "\n").encode("utf-8")


def compact_canonical_json_bytes(value: Any) -> bytes:
    """Encode compact canonical JSON used for frozen permutation payloads."""

    try:
        rendered = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise ScientificInvariantError(
            "CANONICAL_JSON_INVALID",
            "Value cannot be represented as finite compact canonical JSON.",
        ) from exc
    return (rendered + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    """Return a lowercase SHA-256 hex digest."""

    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash a file without exposing its path in failures."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise InputValidationError(
            "INPUT_FILE_READ_ERROR",
            "A declared input file could not be read.",
        ) from exc
    return digest.hexdigest()


def canonical_sequence_sha256(values: Iterable[str | int]) -> str:
    """Hash an ordered identity sequence using canonical JSON."""

    return sha256_bytes(canonical_json_bytes(list(values)))


def canonical_ndarray_sha256(array: np.ndarray) -> str:
    """Hash ndarray semantics, including dtype, shape, and C-order payload.

    The function does not cast or transpose.  C-order serialization only
    defines traversal order for the hash; the original array's shape remains
    part of the domain-separated header.
    """

    if not isinstance(array, np.ndarray):
        raise InputValidationError(
            "INPUT_ARRAY_TYPE_INVALID",
            "Array hashing requires a NumPy ndarray.",
        )
    header = canonical_json_bytes(
        {
            "dtype": array.dtype.name,
            "order": "C",
            "shape": list(array.shape),
        }
    )
    digest = hashlib.sha256()
    digest.update(_NDARRAY_HASH_DOMAIN)
    digest.update(header)
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()

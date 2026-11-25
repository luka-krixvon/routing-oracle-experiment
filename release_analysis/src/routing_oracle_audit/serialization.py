"""Deterministic byte encodings used by frozen inputs and result artifacts.

This module contains encoders only.  It performs no filesystem discovery and
does not attach timestamps, host metadata, or compression-library state to an
artifact.
"""

from __future__ import annotations

import io
import re
import stat
import zipfile
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .canonical import compact_canonical_json_bytes
from .errors import InputValidationError, ScientificInvariantError


_ARRAY_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def canonical_jsonl_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    """Encode ordered records as compact canonical JSON Lines.

    The caller owns record ordering.  Every record receives exactly one LF,
    including the final record.  Empty scientific JSONL artifacts are rejected.
    """

    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ScientificInvariantError(
            "JSONL_RECORD_SET_INVALID",
            "Canonical JSONL input must be an ordered record sequence.",
        )
    if not records:
        raise ScientificInvariantError(
            "JSONL_RECORD_SET_EMPTY",
            "A canonical scientific JSONL artifact may not be empty.",
        )
    payload = bytearray()
    for record in records:
        if not isinstance(record, Mapping):
            raise ScientificInvariantError(
                "JSONL_RECORD_INVALID",
                "Every canonical JSONL entry must be a JSON object.",
            )
        payload.extend(compact_canonical_json_bytes(dict(record)))
    return bytes(payload)


def deterministic_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Return a byte-stable, uncompressed NPZ with fixed ZIP metadata.

    Arrays are serialized in lexicographic member order using NPY format v2.0.
    Object dtypes are forbidden, so reading never requires pickle.  The encoder
    preserves dtype and shape and only makes C-order traversal explicit.
    """

    if not isinstance(arrays, Mapping) or not arrays:
        raise InputValidationError(
            "NPZ_ARRAY_SET_INVALID",
            "A deterministic NPZ requires a nonempty mapping of arrays.",
        )
    normalized: dict[str, np.ndarray] = {}
    for name, array in arrays.items():
        if not isinstance(name, str) or _ARRAY_NAME.fullmatch(name) is None:
            raise InputValidationError(
                "NPZ_ARRAY_NAME_INVALID",
                "Every deterministic NPZ member must have a canonical array name.",
            )
        if not isinstance(array, np.ndarray):
            raise InputValidationError(
                "NPZ_ARRAY_TYPE_INVALID",
                "Every deterministic NPZ member must be a NumPy ndarray.",
            )
        if array.dtype.hasobject:
            raise InputValidationError(
                "NPZ_OBJECT_ARRAY_FORBIDDEN",
                "Object arrays are forbidden because loading would require pickle.",
            )
        normalized[name] = np.ascontiguousarray(array)

    destination = io.BytesIO()
    with zipfile.ZipFile(destination, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(normalized):
            npy_payload = io.BytesIO()
            np.lib.format.write_array(
                npy_payload,
                normalized[name],
                version=(2, 0),
                allow_pickle=False,
            )
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_FIXED_ZIP_TIME)
            info.create_system = 3
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.internal_attr = 0
            info.flag_bits = 0
            info.extra = b""
            info.comment = b""
            archive.writestr(info, npy_payload.getvalue())
        archive.comment = b""
    return destination.getvalue()

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from routing_oracle_audit.canonical import (
    canonical_ndarray_sha256,
    canonical_sequence_sha256,
    sha256_file,
)
from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.io import load_input_view, resolve_declared_path


def _case(
    tmp_path: Path,
    *,
    tensor: np.ndarray | None = None,
    model_array: np.ndarray | None = None,
    omit: str | None = None,
    extra: bool = False,
) -> tuple[Path, dict, dict, tuple[str, ...]]:
    models = ("model/a", "model/b")
    queries = ("query-0", "query-1", "query-2")
    draws = (0, 1, 2, 3)
    if tensor is None:
        tensor = np.zeros((2, 3, 4), dtype=np.uint8)
    arrays: dict[str, np.ndarray] = {
        "model_ids": (
            np.asarray(models, dtype="U16") if model_array is None else model_array
        ),
        "query_ids": np.asarray(queries, dtype="U16"),
        "draw_ids": np.asarray(draws, dtype=np.int64),
        "b_primary": tensor,
    }
    if omit is not None:
        del arrays[omit]
    if extra:
        arrays["undeclared"] = np.zeros((1,), dtype=np.uint8)
    path = tmp_path / "case.npz"
    np.savez(path, **arrays)
    view_spec = {
        "view_id": "bench_fixed_tensor_v1",
        "benchmark_id": "bench",
        "logical_path": "artifacts/frozen_inputs/case.npz",
        "file_sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "format": "npz_no_pickle",
        "axis_order": ["model", "query", "draw"],
        "shape": [2, 3, 4],
        "ordered_model_ids": list(models),
        "ordered_model_ids_sha256": canonical_sequence_sha256(models),
        "ordered_query_ids_sha256": canonical_sequence_sha256(queries),
        "ordered_draw_ids": list(draws),
        "ordered_draw_ids_sha256": canonical_sequence_sha256(draws),
        "identity_arrays": {
            "model_ids": "model_ids",
            "query_ids": "query_ids",
            "draw_ids": "draw_ids",
        },
        "channel_arrays": [
            {
                "channel_id": "bench_primary",
                "array_name": "b_primary",
                "array_sha256": canonical_ndarray_sha256(tensor),
                "dtype": "uint8",
                "shape": [2, 3, 4],
                "scorer_policy_id": "scorer-primary-v1",
                "raw_response_source_sha256": "1" * 64,
            }
        ],
    }
    benchmark_spec = {
        "benchmark_id": "bench",
        "query_count": 3,
        "draw_count": 4,
    }
    return path, view_spec, benchmark_spec, models


def _load(case: tuple[Path, dict, dict, tuple[str, ...]]) -> None:
    path, view_spec, benchmark_spec, models = case
    load_input_view(
        path,
        view_spec=view_spec,
        benchmark_spec=benchmark_spec,
        canonical_model_ids=models,
    )


def test_float_tensor_is_rejected_without_cast(tmp_path: Path) -> None:
    case = _case(tmp_path, tensor=np.zeros((2, 3, 4), dtype=np.float64))
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_TENSOR_DTYPE_MISMATCH"


def test_transposed_tensor_is_rejected_without_axis_guessing(tmp_path: Path) -> None:
    case = _case(tmp_path, tensor=np.zeros((3, 2, 4), dtype=np.uint8))
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_TENSOR_SHAPE_MISMATCH"


def test_object_identity_array_is_rejected_with_pickle_disabled(tmp_path: Path) -> None:
    case = _case(tmp_path, model_array=np.asarray(["model/a", "model/b"], dtype=object))
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_PICKLE_FORBIDDEN"


def test_missing_identity_array_is_fatal(tmp_path: Path) -> None:
    case = _case(tmp_path, omit="query_ids")
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_NPZ_MISSING_ARRAY"


def test_undeclared_array_is_fatal(tmp_path: Path) -> None:
    case = _case(tmp_path, extra=True)
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_NPZ_EXTRA_ARRAY"


def test_nonbinary_uint8_tensor_is_fatal(tmp_path: Path) -> None:
    tensor = np.zeros((2, 3, 4), dtype=np.uint8)
    tensor[0, 0, 0] = 2
    case = _case(tmp_path, tensor=tensor)
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_TENSOR_VALUE_DOMAIN_INVALID"


def test_file_hash_mismatch_is_fatal(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case[1]["file_sha256"] = "f" * 64
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_FILE_HASH_MISMATCH"


@pytest.mark.parametrize("logical_path", ["../secret.npz", "/tmp/secret.npz", "a\\b.npz"])
def test_input_paths_must_be_explicit_relative_posix(
    tmp_path: Path, logical_path: str
) -> None:
    with pytest.raises(InputValidationError):
        resolve_declared_path(tmp_path, logical_path)


def test_byte_string_identity_array_is_rejected(tmp_path: Path) -> None:
    case = _case(tmp_path, model_array=np.asarray([b"model/a", b"model/b"], dtype="S16"))
    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_MODEL_ID_DTYPE_MISMATCH"


def test_draw_identity_requires_exact_int64_dtype(tmp_path: Path) -> None:
    case = _case(tmp_path)
    path, view_spec, _, _ = case
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["draw_ids"] = arrays["draw_ids"].astype(np.int32)
    np.savez(path, **arrays)
    view_spec["file_sha256"] = sha256_file(path)
    view_spec["size_bytes"] = path.stat().st_size

    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_DRAW_ID_DTYPE_MISMATCH"


def test_nested_npz_member_is_rejected_before_numpy_load(tmp_path: Path) -> None:
    case = _case(tmp_path)
    path, view_spec, _, _ = case
    array_buffer = io.BytesIO()
    np.save(array_buffer, np.asarray([0], dtype=np.uint8), allow_pickle=False)
    with zipfile.ZipFile(path, mode="a") as archive:
        archive.writestr("nested/undeclared.npy", array_buffer.getvalue())
    view_spec["file_sha256"] = sha256_file(path)
    view_spec["size_bytes"] = path.stat().st_size

    with pytest.raises(InputValidationError) as captured:
        _load(case)
    assert captured.value.error_code == "INPUT_NPZ_MEMBER_INVALID"

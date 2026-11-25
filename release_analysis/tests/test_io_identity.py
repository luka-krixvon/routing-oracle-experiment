from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from routing_oracle_audit.canonical import (
    canonical_ndarray_sha256,
    canonical_sequence_sha256,
    sha256_file,
)
from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.io import (
    load_input_view,
    validate_manifest_against_contract,
)


def _write_valid_view(tmp_path: Path) -> tuple[Path, dict, dict, tuple[str, ...]]:
    models = ("model/a", "model/b")
    queries = ("query-0", "query-1", "query-2")
    draws = (0, 1, 2, 3)
    primary = np.array(
        [
            [[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 0]],
            [[1, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 1]],
        ],
        dtype=np.uint8,
    )
    sensitivity = 1 - primary
    path = tmp_path / "synthetic.npz"
    np.savez(
        path,
        model_ids=np.asarray(models, dtype="U16"),
        query_ids=np.asarray(queries, dtype="U16"),
        draw_ids=np.asarray(draws, dtype=np.int64),
        b_primary=primary,
        b_sensitivity=sensitivity,
    )
    channel_specs = [
        {
            "channel_id": "bench_primary",
            "array_name": "b_primary",
            "array_sha256": canonical_ndarray_sha256(primary),
            "dtype": "uint8",
            "shape": [2, 3, 4],
            "scorer_policy_id": "scorer-primary-v1",
            "raw_response_source_sha256": "1" * 64,
        },
        {
            "channel_id": "bench_sensitivity",
            "array_name": "b_sensitivity",
            "array_sha256": canonical_ndarray_sha256(sensitivity),
            "dtype": "uint8",
            "shape": [2, 3, 4],
            "scorer_policy_id": "scorer-sensitivity-v1",
            "raw_response_source_sha256": "1" * 64,
        },
    ]
    view_spec = {
        "view_id": "bench_fixed_tensor_v1",
        "benchmark_id": "bench",
        "logical_path": "artifacts/frozen_inputs/synthetic.npz",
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
        "channel_arrays": channel_specs,
    }
    benchmark_spec = {
        "benchmark_id": "bench",
        "input_view_id": "bench_fixed_tensor_v1",
        "query_count": 3,
        "draw_count": 4,
        "same_raw_response_identity_required": True,
        "retained_scorer_channels": [
            {
                "channel_id": item["channel_id"],
                "array_name": item["array_name"],
                "scorer_policy_id": item["scorer_policy_id"],
            }
            for item in channel_specs
        ],
    }
    return path, view_spec, benchmark_spec, models


def test_loads_canonical_identity_bound_view(tmp_path: Path) -> None:
    path, view_spec, benchmark_spec, models = _write_valid_view(tmp_path)
    view = load_input_view(
        path,
        view_spec=view_spec,
        benchmark_spec=benchmark_spec,
        canonical_model_ids=models,
    )

    assert view.shape == (2, 3, 4)
    assert view.model_ids == models
    assert view.query_ids == ("query-0", "query-1", "query-2")
    assert view.draw_ids == (0, 1, 2, 3)
    assert tuple(view.channels) == ("bench_primary", "bench_sensitivity")
    assert view.channel("bench_primary").flags.writeable is False


def test_model_order_is_not_silently_repaired(tmp_path: Path) -> None:
    path, view_spec, benchmark_spec, models = _write_valid_view(tmp_path)

    with pytest.raises(InputValidationError) as captured:
        load_input_view(
            path,
            view_spec=view_spec,
            benchmark_spec=benchmark_spec,
            canonical_model_ids=tuple(reversed(models)),
        )

    assert captured.value.error_code == "INPUT_MODEL_ORDER_MISMATCH"


def test_query_identity_hash_is_binding(tmp_path: Path) -> None:
    path, view_spec, benchmark_spec, models = _write_valid_view(tmp_path)
    view_spec["ordered_query_ids_sha256"] = "f" * 64

    with pytest.raises(InputValidationError) as captured:
        load_input_view(
            path,
            view_spec=view_spec,
            benchmark_spec=benchmark_spec,
            canonical_model_ids=models,
        )

    assert captured.value.error_code == "INPUT_QUERY_ID_HASH_MISMATCH"


def test_duplicate_query_ids_are_fatal(tmp_path: Path) -> None:
    path, view_spec, benchmark_spec, models = _write_valid_view(tmp_path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["query_ids"] = np.asarray(["query-0", "query-0", "query-2"], dtype="U16")
    np.savez(path, **arrays)
    view_spec["file_sha256"] = sha256_file(path)
    view_spec["size_bytes"] = path.stat().st_size
    view_spec["ordered_query_ids_sha256"] = canonical_sequence_sha256(
        ("query-0", "query-0", "query-2")
    )

    with pytest.raises(InputValidationError) as captured:
        load_input_view(
            path,
            view_spec=view_spec,
            benchmark_spec=benchmark_spec,
            canonical_model_ids=models,
        )

    assert captured.value.error_code == "INPUT_QUERY_ID_DUPLICATE"


def test_cross_channel_raw_response_identity_is_required(tmp_path: Path) -> None:
    _, view_spec, benchmark_spec, models = _write_valid_view(tmp_path)
    contract = {
        "contract_id": "contract-v1",
        "input_manifest": {"manifest_id": "manifest-v1"},
        "model_pool": {"canonical_model_ids": list(models)},
        "benchmarks": [benchmark_spec],
    }
    bad_view = deepcopy(view_spec)
    bad_view["channel_arrays"][1]["raw_response_source_sha256"] = "2" * 64
    manifest = {
        "manifest_id": "manifest-v1",
        "analysis_contract_id": "contract-v1",
        "status": "CANDIDATE",
        "views": [bad_view],
    }

    with pytest.raises(InputValidationError) as captured:
        validate_manifest_against_contract(manifest, contract)

    assert captured.value.error_code == "INPUT_CROSS_CHANNEL_IDENTITY_MISMATCH"


def test_unicode_model_and_query_ids_are_preserved_exactly(tmp_path: Path) -> None:
    path, view_spec, benchmark_spec, _ = _write_valid_view(tmp_path)
    models = ("模型/甲", "modèle/β")
    queries = ("問題-零", "question-déux", "ερώτηση-2")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["model_ids"] = np.asarray(models, dtype="U16")
    arrays["query_ids"] = np.asarray(queries, dtype="U16")
    np.savez(path, **arrays)
    view_spec["file_sha256"] = sha256_file(path)
    view_spec["size_bytes"] = path.stat().st_size
    view_spec["ordered_model_ids"] = list(models)
    view_spec["ordered_model_ids_sha256"] = canonical_sequence_sha256(models)
    view_spec["ordered_query_ids_sha256"] = canonical_sequence_sha256(queries)

    view = load_input_view(
        path,
        view_spec=view_spec,
        benchmark_spec=benchmark_spec,
        canonical_model_ids=models,
    )

    assert view.model_ids == models
    assert view.query_ids == queries


def test_contract_channel_binding_cannot_be_reordered_or_substituted(tmp_path) -> None:
    path, view_spec, benchmark_spec, models = _write_valid_view(tmp_path)
    benchmark_spec["retained_scorer_channels"] = list(
        reversed(benchmark_spec["retained_scorer_channels"])
    )

    with pytest.raises(InputValidationError) as captured:
        load_input_view(
            path,
            view_spec=view_spec,
            benchmark_spec=benchmark_spec,
            canonical_model_ids=models,
        )

    assert captured.value.error_code == "INPUT_CHANNEL_BINDING_MISMATCH"

"""Fail-closed orchestration for the authorized E0--E5/E10 analysis."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .atomic import publish_directory_noreplace
from .analysis import (
    compute_metric_block,
    compute_exact_subpool_records,
    compute_finite_k_records,
    compute_fixed_pool_results,
    resolve_contract_pools,
)
from .canonical import canonical_json_bytes, sha256_bytes
from .contract import (
    assert_run_authorized,
    load_strict_json,
    load_strict_json_bytes,
    validate_json_schema,
)
from .errors import InputValidationError, ScientificInvariantError
from .finite_k import derive_sha256_ranked_permutations
from .input_builder import load_source_bindings
from .io import load_input_bundle, resolve_declared_path
from .named_policy import (
    assert_no_named_policy_outputs,
    require_named_policy_unavailable,
)
from .receipts import build_analysis_receipt, stable_json_bytes
from .render import (
    render_core_metrics_svg,
    render_core_metrics_tex,
    render_finite_k_svg,
    render_scorer_sensitivity_tex,
)
from .review import verify_review_authorization
from .scorer_sensitivity import scorer_metric_range
from .serialization import canonical_jsonl_bytes
from .source_integrity import (
    load_and_verify_source_manifest,
    validate_executed_package_against_reviewed_tree,
    validate_input_lineage_against_bindings,
)
from .summaries import summarize_finite_k_records, summarize_subpool_records


_CONTRACT_PATH = "configs/analysis_contract_v1.json"
_CONTRACT_SCHEMA_PATH = "schemas/analysis_contract_v1.schema.json"
_INPUT_MANIFEST_SCHEMA_PATH = "schemas/frozen_input_manifest_v1.schema.json"
_SOURCE_BINDINGS_PATH = "configs/source_bindings_v1.json"
_SOURCE_BINDINGS_SCHEMA_PATH = "schemas/source_bindings_v1.schema.json"
_SOURCE_MANIFEST_SCHEMA_PATH = "schemas/source_manifest_v1.schema.json"
_SCIENTIFIC_RESULTS_SCHEMA_PATH = "schemas/scientific_results_v1.schema.json"
_SUBPOOL_SCHEMA_PATH = "schemas/subpool_record_v1.schema.json"
_FINITE_K_SCHEMA_PATH = "schemas/finite_k_record_v1.schema.json"
_RECEIPT_SCHEMA_PATH = "schemas/analysis_receipt_v1.schema.json"
_REVIEW_SNAPSHOT_SCHEMA_PATH = "schemas/review_snapshot_v1.schema.json"
_REVIEW_AUTHORIZATION_SCHEMA_PATH = "schemas/review_authorization_v1.schema.json"
_REVIEWED_PATHS_SCHEMA_PATH = "schemas/reviewed_source_paths_v1.schema.json"


def _load_schema(release_root: Path, logical_path: str) -> Mapping[str, Any]:
    value = load_strict_json(
        resolve_declared_path(release_root, logical_path),
        error_type=InputValidationError,
        error_code="RESULT_SCHEMA_READ_ERROR",
    )
    if not isinstance(value, Mapping):
        raise InputValidationError(
            "RESULT_SCHEMA_ROOT_INVALID", "A result schema must be a JSON object."
        )
    return value


def _validate_record_sequence(
    records: Sequence[Mapping[str, Any]],
    schema: Mapping[str, Any],
    *,
    error_code: str,
) -> None:
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for index, record in enumerate(records):
        try:
            validator.validate(record)
        except ValidationError as exc:
            raise ScientificInvariantError(
                error_code,
                f"Canonical record {index} violates its frozen JSON schema.",
            ) from exc


def _assert_fixed_pool_shape(
    fixed_results: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
) -> None:
    expected_fixed_ids = tuple(
        item["pool_id"] for item in contract["model_pool"]["fixed_pools"]
    )
    expected_removed = tuple(
        contract["model_pool"]["leave_one_group_out"]["group_order"]
    )
    actual_fixed_ids = tuple(
        item["metrics"]["pool_id"]
        for item in fixed_results
        if item["pool_type"] == "predeclared_fixed_pool"
    )
    actual_removed = tuple(
        item["removed_group_id"]
        for item in fixed_results
        if item["pool_type"] == "leave_one_declared_group_out"
    )
    if actual_fixed_ids != expected_fixed_ids or actual_removed != expected_removed:
        raise ScientificInvariantError(
            "FIXED_POOL_RESULT_SET_MISMATCH",
            "E4 did not emit the exact predeclared fixed-pool sequence.",
        )


def _assert_cross_path_consistency(
    *,
    full_pool: Mapping[str, Any],
    fixed_results: Sequence[Mapping[str, Any]],
    subpool_records: Sequence[Mapping[str, Any]],
    finite_k_records: Sequence[Mapping[str, Any]],
    model_count: int,
    k_grid: Sequence[int],
    permutation_count: int,
) -> None:
    fixed_full = tuple(
        item["metrics"]
        for item in fixed_results
        if item["pool_type"] == "predeclared_fixed_pool"
        and item["metrics"]["pool_id"] == "full_11"
    )
    if len(fixed_full) != 1 or fixed_full[0] != full_pool:
        raise ScientificInvariantError(
            "E1_E4_FULL_POOL_MISMATCH",
            "E1 and E4 disagree on the full-pool metric block.",
        )
    expected_mask = (1 << model_count) - 1
    full_subpool = tuple(
        record for record in subpool_records if int(record["bitmask"]) == expected_mask
    )
    if len(full_subpool) != 1:
        raise ScientificInvariantError(
            "E3_FULL_POOL_MISSING", "E3 lacks its unique full-pool record."
        )
    e3 = full_subpool[0]
    shared_fields = (
        "product_union_plugin_mean",
        "single_commit_ceiling_plugin_mean",
        "absolute_product_premium_plugin_mean",
        "frechet_union_lower_mean",
        "frechet_union_upper_mean",
        "frechet_premium_upper_mean",
        "paired_index_union_descriptive_mean",
    )
    if any(e3[field] != full_pool[field] for field in shared_fields):
        raise ScientificInvariantError(
            "E1_E3_FULL_POOL_MISMATCH",
            "E1 and E3 disagree on a shared full-pool metric.",
        )

    full_k = [record for record in finite_k_records if int(record["k"]) == max(k_grid)]
    if len(full_k) != permutation_count:
        raise ScientificInvariantError(
            "E5_FULL_K_COUNT_MISMATCH",
            "E5 does not retain every complete-draw permutation.",
        )
    e5_fields = (
        "product_union_plugin_mean",
        "single_commit_ceiling_plugin_mean",
        "absolute_product_premium_plugin_mean",
        "frechet_identification_width_mean",
        "paired_index_union_descriptive_mean",
    )
    if any(
        record[field] != full_pool[field]
        for record in full_k
        for field in e5_fields
    ):
        raise ScientificInvariantError(
            "E1_E5_FULL_K_MISMATCH",
            "E1 and E5 disagree at the complete draw count.",
        )
    k_one = [record for record in finite_k_records if int(record["k"]) == 1]
    if len(k_one) != permutation_count or any(
        record["absolute_product_premium_plugin_mean"] != 0.0
        or record["product_union_plugin_mean"]
        != record["single_commit_ceiling_plugin_mean"]
        or record["paired_index_union_descriptive_mean"]
        != record["single_commit_ceiling_plugin_mean"]
        for record in k_one
    ):
        raise ScientificInvariantError(
            "FINITE_K_ONE_STRUCTURAL_IDENTITY_FAILED",
            "The k=1 plug-in endpoint is not structurally degenerate as required.",
        )


def _assert_fixed_pools_match_subpools(
    *,
    fixed_results: Sequence[Mapping[str, Any]],
    subpool_records: Sequence[Mapping[str, Any]],
    canonical_model_ids: Sequence[str],
) -> None:
    """Cross-check every E4 pool against the independently enumerated E3 path."""

    index_by_id = {model_id: index for index, model_id in enumerate(canonical_model_ids)}
    e3_by_mask = {int(record["bitmask"]): record for record in subpool_records}
    shared_fields = (
        "product_union_plugin_mean",
        "single_commit_ceiling_plugin_mean",
        "absolute_product_premium_plugin_mean",
        "frechet_union_lower_mean",
        "frechet_union_upper_mean",
        "frechet_premium_upper_mean",
        "paired_index_union_descriptive_mean",
    )
    for fixed in fixed_results:
        metrics = fixed["metrics"]
        try:
            mask = sum(1 << index_by_id[model_id] for model_id in metrics["model_ids"])
            e3 = e3_by_mask[mask]
        except KeyError as exc:
            raise ScientificInvariantError(
                "E3_E4_POOL_IDENTITY_MISMATCH",
                "An E4 pool has no exact E3 model-membership counterpart.",
            ) from exc
        if e3["model_ids"] != metrics["model_ids"] or any(
            e3[field] != metrics[field] for field in shared_fields
        ):
            raise ScientificInvariantError(
                "E3_E4_POOL_METRIC_MISMATCH",
                "E3 and E4 disagree for a declared fixed or leave-group-out pool.",
            )


def _assert_subpool_union_monotonicity(
    records: Sequence[Mapping[str, Any]],
    *,
    model_count: int,
    tolerance: float,
) -> None:
    """Check the product-union adding-model invariant over every adjacent pair."""

    by_mask = {int(record["bitmask"]): record for record in records}
    for mask, record in by_mask.items():
        base = float(record["product_union_plugin_mean"])
        for model_index in range(model_count):
            bit = 1 << model_index
            if mask & bit:
                continue
            superset = by_mask[mask | bit]
            if float(superset["product_union_plugin_mean"]) + tolerance < base:
                raise ScientificInvariantError(
                    "SUBPOOL_PRODUCT_UNION_MONOTONICITY_FAILED",
                    "Adding a model decreased the product-coupling union.",
                )


def _parse_canonical_jsonl(payload: bytes) -> tuple[Mapping[str, Any], ...]:
    """Strictly reparse canonical JSONL bytes before rendering downstream files."""

    if not payload or not payload.endswith(b"\n"):
        raise ScientificInvariantError(
            "RENDER_JSONL_NOT_CANONICAL",
            "A canonical JSONL artifact must be nonempty and end with one LF.",
        )
    records: list[Mapping[str, Any]] = []
    for line in payload.splitlines():
        value = load_strict_json_bytes(
            line,
            error_type=ScientificInvariantError,
            error_code="RENDER_JSONL_PARSE_ERROR",
        )
        if not isinstance(value, Mapping):
            raise ScientificInvariantError(
                "RENDER_JSONL_RECORD_INVALID",
                "Every canonical JSONL line must decode to an object.",
            )
        records.append(value)
    if canonical_jsonl_bytes(records) != payload:
        raise ScientificInvariantError(
            "RENDER_JSONL_NOT_CANONICAL",
            "The JSONL bytes differ from their canonical reserialization.",
        )
    return tuple(records)


def _artifact_reference(logical_path: str, payload: bytes, row_count: int, ordering: str) -> dict[str, Any]:
    return {
        "logical_path": logical_path,
        "sha256": sha256_bytes(payload),
        "row_count": row_count,
        "ordering": ordering,
    }


def _safe_result_target(release_root: Path, output_logical_path: str) -> Path:
    pure = PurePosixPath(output_logical_path)
    if pure.is_absolute() or not pure.parts or pure.parts[0] != "results":
        raise InputValidationError(
            "RESULT_OUTPUT_PATH_INVALID",
            "Formal result output must be an explicit relative path below results/.",
        )
    return resolve_declared_path(release_root, output_logical_path)


def run_release_analysis(
    *,
    release_root: Path,
    output_logical_path: str,
    review_snapshot_path: Path,
    external_review_report_path: Path,
    authorization_path: Path,
    expected_authorization_sha256: str,
) -> Mapping[str, Any]:
    """Execute the complete authorized analysis and atomically publish outputs."""

    contract_path = resolve_declared_path(release_root, _CONTRACT_PATH)
    source_manifest_path = resolve_declared_path(
        release_root, "release/source_manifest_v1.json"
    )
    input_manifest_path = resolve_declared_path(
        release_root, "artifacts/frozen_inputs/input_manifest.json"
    )
    authorization = verify_review_authorization(
        contract_path=contract_path,
        contract_logical_path=_CONTRACT_PATH,
        source_manifest_path=source_manifest_path,
        source_manifest_logical_path="release/source_manifest_v1.json",
        input_manifest_path=input_manifest_path,
        input_manifest_logical_path="artifacts/frozen_inputs/input_manifest.json",
        review_snapshot_path=review_snapshot_path,
        review_snapshot_schema_path=resolve_declared_path(
            release_root, _REVIEW_SNAPSHOT_SCHEMA_PATH
        ),
        external_review_report_path=external_review_report_path,
        authorization_path=authorization_path,
        authorization_schema_path=resolve_declared_path(
            release_root, _REVIEW_AUTHORIZATION_SCHEMA_PATH
        ),
        expected_authorization_sha256=expected_authorization_sha256,
    )
    contract, input_manifest, views = load_input_bundle(
        release_root,
        contract_logical_path=_CONTRACT_PATH,
        contract_schema_logical_path=_CONTRACT_SCHEMA_PATH,
        manifest_schema_logical_path=_INPUT_MANIFEST_SCHEMA_PATH,
        require_frozen=True,
        contract_payload=authorization.contract_payload,
        manifest_payload=authorization.input_manifest_payload,
    )
    assert_run_authorized(contract, authorization)
    source_tree = load_and_verify_source_manifest(
        release_root=release_root,
        contract=contract,
        manifest_payload=authorization.source_manifest_payload,
        manifest_schema_path=resolve_declared_path(
            release_root, _SOURCE_MANIFEST_SCHEMA_PATH
        ),
        reviewed_paths_schema_logical_path=_REVIEWED_PATHS_SCHEMA_PATH,
    )
    if source_tree.manifest_sha256 != authorization.source_manifest_sha256:
        raise InputValidationError(
            "AUTHORIZED_SOURCE_MANIFEST_HASH_MISMATCH",
            "The current source manifest differs from the reviewed bytes.",
        )
    validate_executed_package_against_reviewed_tree(
        release_root=release_root,
        reviewed_source_tree=source_tree,
    )
    source_bindings = load_source_bindings(
        resolve_declared_path(release_root, _SOURCE_BINDINGS_PATH),
        resolve_declared_path(release_root, _SOURCE_BINDINGS_SCHEMA_PATH),
        contract,
        binding_payload=source_tree.entry_payload_by_path[_SOURCE_BINDINGS_PATH],
        schema_payload=source_tree.entry_payload_by_path[_SOURCE_BINDINGS_SCHEMA_PATH],
    )
    validate_input_lineage_against_bindings(
        input_manifest=input_manifest,
        contract=contract,
        source_bindings=source_bindings,
        reviewed_source_tree=source_tree,
    )

    forbidden_policy_fields = require_named_policy_unavailable(contract)
    subpool_schema = _load_schema(release_root, _SUBPOOL_SCHEMA_PATH)
    finite_k_schema = _load_schema(release_root, _FINITE_K_SCHEMA_PATH)
    canonical_models = tuple(contract["model_pool"]["canonical_model_ids"])
    k_grid = tuple(int(value) for value in contract["finite_k"]["k_grid"])
    permutation_count = int(contract["finite_k"]["permutation_count_per_benchmark"])
    scientific_tolerance = float(
        contract["numeric_policy"]["scientific_invariant_tolerance"]
    )
    benchmark_results: list[dict[str, Any]] = []
    all_subpool_records: list[dict[str, Any]] = []
    all_finite_k_records: list[dict[str, Any]] = []

    for benchmark in contract["benchmarks"]:
        benchmark_id = str(benchmark["benchmark_id"])
        view = views[benchmark_id]
        declared_permutations = np.asarray(
            contract["finite_k"]["permutations"][benchmark_id], dtype=np.int64
        )
        derived_permutations = derive_sha256_ranked_permutations(
            benchmark_id,
            permutation_count=permutation_count,
            draw_count=int(benchmark["draw_count"]),
        )
        if not np.array_equal(declared_permutations, derived_permutations):
            raise ScientificInvariantError(
                "FINITE_K_DERIVATION_MISMATCH",
                "Frozen finite-k permutations do not match their declared derivation.",
            )
        manifest_view = next(
            item
            for item in input_manifest["views"]
            if item["benchmark_id"] == benchmark_id
        )
        manifest_channels = {
            item["channel_id"]: item for item in manifest_view["channel_arrays"]
        }
        scorer_results: list[dict[str, Any]] = []
        range_inputs: list[tuple[str, Mapping[str, object]]] = []
        for channel in benchmark["retained_scorer_channels"]:
            channel_id = str(channel["channel_id"])
            outcomes = view.channel(channel_id)
            fixed_pools, _ = resolve_contract_pools(contract["model_pool"])
            if not fixed_pools or fixed_pools[0].pool_id != "full_11":
                raise ScientificInvariantError(
                    "FULL_POOL_DECLARATION_MISSING",
                    "The first fixed pool must be the canonical full_11 pool.",
                )
            full_pool = compute_metric_block(
                outcomes,
                canonical_models,
                fixed_pools[0],
                tolerance=scientific_tolerance,
            )
            fixed_results = compute_fixed_pool_results(
                outcomes,
                contract["model_pool"],
                tolerance=scientific_tolerance,
            )
            _assert_fixed_pool_shape(fixed_results, contract)
            subpool_records = compute_exact_subpool_records(
                benchmark_id,
                channel_id,
                outcomes,
                canonical_models,
                tolerance=scientific_tolerance,
            )
            finite_k_records = compute_finite_k_records(
                benchmark_id,
                channel_id,
                outcomes,
                canonical_models,
                declared_permutations,
                k_grid,
                tolerance=scientific_tolerance,
            )
            _validate_record_sequence(
                subpool_records,
                subpool_schema,
                error_code="SUBPOOL_RECORD_SCHEMA_INVALID",
            )
            _validate_record_sequence(
                finite_k_records,
                finite_k_schema,
                error_code="FINITE_K_RECORD_SCHEMA_INVALID",
            )
            _assert_cross_path_consistency(
                full_pool=full_pool,
                fixed_results=fixed_results,
                subpool_records=subpool_records,
                finite_k_records=finite_k_records,
                model_count=len(canonical_models),
                k_grid=k_grid,
                permutation_count=permutation_count,
            )
            _assert_fixed_pools_match_subpools(
                fixed_results=fixed_results,
                subpool_records=subpool_records,
                canonical_model_ids=canonical_models,
            )
            _assert_subpool_union_monotonicity(
                subpool_records,
                model_count=len(canonical_models),
                tolerance=float(
                    contract["numeric_policy"]["scientific_invariant_tolerance"]
                ),
            )
            assert_no_named_policy_outputs(subpool_records, forbidden_policy_fields)
            assert_no_named_policy_outputs(finite_k_records, forbidden_policy_fields)
            scorer_result = {
                "channel_id": channel_id,
                "scorer_policy_id": channel["scorer_policy_id"],
                "scorer_fingerprint_sha256": manifest_channels[channel_id][
                    "scorer_fingerprint_sha256"
                ],
                "channel_role": channel["role"],
                "full_pool": full_pool,
                "fixed_pool_results": list(fixed_results),
                "subpool_size_summary": list(
                    summarize_subpool_records(
                        subpool_records, model_count=len(canonical_models)
                    )
                ),
                "finite_k_summary": list(
                    summarize_finite_k_records(
                        finite_k_records,
                        k_grid=k_grid,
                        permutation_count=permutation_count,
                    )
                ),
            }
            scorer_results.append(scorer_result)
            range_inputs.append((channel_id, full_pool))
            all_subpool_records.extend(subpool_records)
            all_finite_k_records.extend(finite_k_records)

        if tuple(item["channel_id"] for item in scorer_results) != tuple(
            item["channel_id"] for item in benchmark["retained_scorer_channels"]
        ):
            raise ScientificInvariantError(
                "SCORER_RESULT_ORDER_MISMATCH",
                "Retained scorer results differ from the contract order.",
            )
        scorer_range = scorer_metric_range(
            tuple(range_inputs), "absolute_product_premium_plugin_mean"
        ).as_result_dict()
        benchmark_results.append(
            {
                "benchmark_id": benchmark_id,
                "input_view_id": benchmark["input_view_id"],
                "query_count": int(benchmark["query_count"]),
                "draw_count": int(benchmark["draw_count"]),
                "query_weight_policy": "equal",
                "display_channel_id": benchmark["display_channel_id"],
                "scorer_results": scorer_results,
                "scorer_range": scorer_range,
            }
        )

    expected_subpool_rows = sum(
        len(item["retained_scorer_channels"]) for item in contract["benchmarks"]
    ) * ((1 << len(canonical_models)) - 1)
    expected_finite_k_rows = sum(
        len(item["retained_scorer_channels"]) for item in contract["benchmarks"]
    ) * permutation_count * len(k_grid)
    if len(all_subpool_records) != expected_subpool_rows or len(
        all_finite_k_records
    ) != expected_finite_k_rows:
        raise ScientificInvariantError(
            "GLOBAL_RESULT_ROW_COUNT_MISMATCH",
            "The global E3 or E5 result count is incomplete.",
        )
    subpool_bytes = canonical_jsonl_bytes(all_subpool_records)
    finite_k_bytes = canonical_jsonl_bytes(all_finite_k_records)
    input_manifest_sha256 = authorization.input_manifest_sha256
    scientific_results: dict[str, Any] = {
        "schema_version": "routing-oracle.scientific-results.v1",
        "result_id": "routing-oracle-canonical-analysis-v1",
        "contract_id": contract["contract_id"],
        "analysis_contract_sha256": authorization.contract_sha256,
        "frozen_input_manifest_sha256": input_manifest_sha256,
        "source_manifest_sha256": source_tree.manifest_sha256,
        "design_type": contract["study_design"]["design_type"],
        "formal_status": "CANONICAL_ANALYSIS_OUTPUT",
        "named_policy_status": "UNAVAILABLE",
        "benchmark_results": benchmark_results,
        "subpool_results": _artifact_reference(
            "subpool_results.jsonl",
            subpool_bytes,
            len(all_subpool_records),
            "benchmark_then_contract_channel_then_ascending_nonzero_bitmask",
        ),
        "finite_k_results": _artifact_reference(
            "finite_k_results.jsonl",
            finite_k_bytes,
            len(all_finite_k_records),
            "benchmark_then_contract_channel_then_replicate_then_k_grid",
        ),
        "invariants": [
            {"invariant_id": value, "status": "PASS"}
            for value in (
                "product_inside_frechet",
                "paired_inside_frechet",
                "singleton_premium_zero",
                "exact_subpool_enumeration_complete",
                "finite_k_full_draw_identity",
                "cross_path_full_pool_identity",
                "all_fixed_pools_match_exact_subpool_path",
                "product_union_adding_model_monotonicity",
                "all_retained_scorers_reported",
                "named_policy_outputs_absent",
                "cross_benchmark_aggregation_absent",
            )
        ],
    }
    assert_no_named_policy_outputs(scientific_results, forbidden_policy_fields)
    scientific_schema = _load_schema(release_root, _SCIENTIFIC_RESULTS_SCHEMA_PATH)
    validate_json_schema(
        scientific_results,
        scientific_schema,
        error_type=ScientificInvariantError,
        error_code="SCIENTIFIC_RESULTS_SCHEMA_INVALID",
    )
    scientific_bytes = canonical_json_bytes(scientific_results)
    rendered_scientific_results = load_strict_json_bytes(
        scientific_bytes,
        error_type=ScientificInvariantError,
        error_code="RENDER_SCIENTIFIC_JSON_PARSE_ERROR",
    )
    if not isinstance(rendered_scientific_results, Mapping):
        raise ScientificInvariantError(
            "RENDER_SCIENTIFIC_JSON_INVALID",
            "The canonical scientific result must decode to an object.",
        )
    rendered_finite_k_records = _parse_canonical_jsonl(finite_k_bytes)
    display_channels = {
        item["benchmark_id"]: item["display_channel_id"]
        for item in contract["benchmarks"]
    }
    artifacts: dict[str, bytes] = {
        "scientific_results.json": scientific_bytes,
        "subpool_results.jsonl": subpool_bytes,
        "finite_k_results.jsonl": finite_k_bytes,
        "tables/core_metrics.tex": render_core_metrics_tex(rendered_scientific_results).encode(
            "utf-8"
        ),
        "tables/scorer_sensitivity.tex": render_scorer_sensitivity_tex(
            rendered_scientific_results
        ).encode("utf-8"),
        "figures/core_metrics.svg": render_core_metrics_svg(rendered_scientific_results).encode(
            "utf-8"
        ),
        "figures/robustness.svg": render_finite_k_svg(
            rendered_finite_k_records, display_channels
        ).encode("utf-8"),
    }
    result_ids = {
        "scientific_results.json": "routing-oracle.scientific-results.v1",
        "subpool_results.jsonl": "routing-oracle.subpool-results.v1",
        "finite_k_results.jsonl": "routing-oracle.finite-k-results.v1",
        "tables/core_metrics.tex": "routing-oracle.core-metrics-table.v1",
        "tables/scorer_sensitivity.tex": "routing-oracle.scorer-sensitivity-table.v1",
        "figures/core_metrics.svg": "routing-oracle.core-metrics-figure.v1",
        "figures/robustness.svg": "routing-oracle.robustness-figure.v1",
    }
    receipt = build_analysis_receipt(
        receipt_id="routing-oracle.analysis-receipt.v1",
        analysis_id="routing-oracle.fixed-tensor-audit.v1",
        contract={
            "contract_id": contract["contract_id"],
            "logical_path": _CONTRACT_PATH,
            "sha256": authorization.contract_sha256,
        },
        input_manifest={
            "manifest_id": input_manifest["manifest_id"],
            "logical_path": contract["input_manifest"]["logical_path"],
            "sha256": input_manifest_sha256,
        },
        source_manifest={
            "manifest_id": source_tree.manifest["manifest_id"],
            "logical_path": contract["source_manifest"]["logical_path"],
            "sha256": source_tree.manifest_sha256,
        },
        scientific_results=[
            {
                "result_id": result_ids[path],
                "logical_path": path,
                "sha256": sha256_bytes(payload),
            }
            for path, payload in artifacts.items()
        ],
        deterministic_parameters={
            "finite_k_permutation_payload_sha256": contract["finite_k"][
                "permutation_payload_sha256"
            ],
            "json_encoding": "utf8_sort_keys_indent2_trailing_lf_allow_nan_false",
            "jsonl_encoding": "utf8_sort_keys_compact_one_lf_per_record",
            "query_weight_policy": "equal_within_each_benchmark",
        },
    )
    receipt_schema = _load_schema(release_root, _RECEIPT_SCHEMA_PATH)
    validate_json_schema(
        receipt,
        receipt_schema,
        error_type=ScientificInvariantError,
        error_code="ANALYSIS_RECEIPT_SCHEMA_INVALID",
    )
    artifacts["analysis_receipt.json"] = stable_json_bytes(receipt)
    expected_outputs = tuple(contract["output_contract"]["canonical_outputs"])
    if tuple(artifacts) != expected_outputs or set(artifacts) != set(expected_outputs):
        raise ScientificInvariantError(
            "CANONICAL_OUTPUT_SET_MISMATCH",
            "Generated outputs differ from the exact contract allowlist.",
        )

    destination = _safe_result_target(release_root, output_logical_path)
    if destination.exists():
        raise InputValidationError(
            "RESULT_OUTPUT_ALREADY_EXISTS",
            "The formal result directory must be new and empty.",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        for logical_path, payload in artifacts.items():
            relative = PurePosixPath(logical_path)
            target = staging.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            os.chmod(target, 0o644)
            if target.read_bytes() != payload:
                raise ScientificInvariantError(
                    "STAGED_OUTPUT_BYTE_MISMATCH",
                    "A staged result differs from its in-memory canonical bytes.",
                )
        actual = {
            item.relative_to(staging).as_posix()
            for item in staging.rglob("*")
            if item.is_file() or item.is_symlink()
        }
        if actual != set(expected_outputs):
            raise ScientificInvariantError(
                "STAGED_OUTPUT_ALLOWLIST_MISMATCH",
                "Staged formal outputs differ from the contract allowlist.",
            )
        publish_directory_noreplace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return scientific_results

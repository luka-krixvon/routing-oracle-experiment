"""Pure recomputation of every canonical result artifact for verification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .analysis import (
    compute_exact_subpool_records,
    compute_finite_k_records,
    compute_fixed_pool_results,
    compute_metric_block,
    resolve_contract_pools,
)
from .canonical import canonical_json_bytes, sha256_bytes
from .contract import load_strict_json_bytes, validate_json_schema
from .errors import ScientificInvariantError
from .finite_k import derive_sha256_ranked_permutations
from .io import InputView
from .named_policy import assert_no_named_policy_outputs, require_named_policy_unavailable
from .receipts import build_analysis_receipt, stable_json_bytes
from .render import (
    render_core_metrics_svg,
    render_core_metrics_tex,
    render_finite_k_svg,
    render_scorer_sensitivity_tex,
)
from .runner import (
    _assert_cross_path_consistency,
    _assert_fixed_pool_shape,
    _assert_fixed_pools_match_subpools,
    _assert_subpool_union_monotonicity,
)
from .scorer_sensitivity import scorer_metric_range
from .serialization import canonical_jsonl_bytes
from .source_integrity import VerifiedSourceTree
from .summaries import summarize_finite_k_records, summarize_subpool_records


_SUBPOOL_SCHEMA_PATH = "schemas/subpool_record_v1.schema.json"
_FINITE_K_SCHEMA_PATH = "schemas/finite_k_record_v1.schema.json"
_SCIENTIFIC_RESULTS_SCHEMA_PATH = "schemas/scientific_results_v1.schema.json"
_RECEIPT_SCHEMA_PATH = "schemas/analysis_receipt_v1.schema.json"


def _reviewed_schema(
    source_tree: VerifiedSourceTree,
    logical_path: str,
) -> Mapping[str, Any]:
    try:
        payload = source_tree.entry_payload_by_path[logical_path]
    except KeyError as exc:
        raise ScientificInvariantError(
            "RECOMPUTE_SCHEMA_NOT_REVIEWED",
            "A recomputation schema is absent from the reviewed source closure.",
        ) from exc
    value = load_strict_json_bytes(
        payload,
        error_type=ScientificInvariantError,
        error_code="RECOMPUTE_SCHEMA_JSON_INVALID",
    )
    if not isinstance(value, Mapping):
        raise ScientificInvariantError(
            "RECOMPUTE_SCHEMA_ROOT_INVALID",
            "A recomputation schema must be a JSON object.",
        )
    return value


def _validate_records(
    records: list[dict[str, Any]],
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
                f"Recomputed canonical record {index} violates its reviewed schema.",
            ) from exc


def _artifact_reference(
    logical_path: str,
    payload: bytes,
    row_count: int,
    ordering: str,
) -> dict[str, Any]:
    return {
        "logical_path": logical_path,
        "sha256": sha256_bytes(payload),
        "row_count": row_count,
        "ordering": ordering,
    }


def recompute_expected_artifacts(
    *,
    contract: Mapping[str, Any],
    input_manifest: Mapping[str, Any],
    views: Mapping[str, InputView],
    source_tree: VerifiedSourceTree,
    contract_sha256: str,
    input_manifest_sha256: str,
) -> dict[str, bytes]:
    """Recompute JSON, JSONL, TeX, SVG, and receipt bytes from frozen tensors."""

    forbidden_fields = require_named_policy_unavailable(contract)
    subpool_schema = _reviewed_schema(source_tree, _SUBPOOL_SCHEMA_PATH)
    finite_k_schema = _reviewed_schema(source_tree, _FINITE_K_SCHEMA_PATH)
    canonical_models = tuple(contract["model_pool"]["canonical_model_ids"])
    k_grid = tuple(int(value) for value in contract["finite_k"]["k_grid"])
    permutation_count = int(contract["finite_k"]["permutation_count_per_benchmark"])
    tolerance = float(contract["numeric_policy"]["scientific_invariant_tolerance"])
    benchmark_results: list[dict[str, Any]] = []
    all_subpool_records: list[dict[str, Any]] = []
    all_finite_k_records: list[dict[str, Any]] = []

    for benchmark in contract["benchmarks"]:
        benchmark_id = str(benchmark["benchmark_id"])
        view = views[benchmark_id]
        declared_permutations = np.asarray(
            contract["finite_k"]["permutations"][benchmark_id],
            dtype=np.int64,
        )
        derived_permutations = derive_sha256_ranked_permutations(
            benchmark_id,
            permutation_count=permutation_count,
            draw_count=int(benchmark["draw_count"]),
        )
        if not np.array_equal(declared_permutations, derived_permutations):
            raise ScientificInvariantError(
                "RECOMPUTE_FINITE_K_DERIVATION_MISMATCH",
                "Frozen finite-k permutations differ from their derivation.",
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
                    "RECOMPUTE_FULL_POOL_DECLARATION_MISSING",
                    "The first fixed pool must be the canonical full_11 pool.",
                )
            full_pool = compute_metric_block(
                outcomes,
                canonical_models,
                fixed_pools[0],
                tolerance=tolerance,
            )
            fixed_results = list(
                compute_fixed_pool_results(
                    outcomes,
                    contract["model_pool"],
                    tolerance=tolerance,
                )
            )
            _assert_fixed_pool_shape(fixed_results, contract)
            subpool_records = list(
                compute_exact_subpool_records(
                    benchmark_id,
                    channel_id,
                    outcomes,
                    canonical_models,
                    tolerance=tolerance,
                )
            )
            finite_k_records = list(
                compute_finite_k_records(
                    benchmark_id,
                    channel_id,
                    outcomes,
                    canonical_models,
                    declared_permutations,
                    k_grid,
                    tolerance=tolerance,
                )
            )
            _validate_records(
                subpool_records,
                subpool_schema,
                error_code="RECOMPUTE_SUBPOOL_SCHEMA_INVALID",
            )
            _validate_records(
                finite_k_records,
                finite_k_schema,
                error_code="RECOMPUTE_FINITE_K_SCHEMA_INVALID",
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
                tolerance=tolerance,
            )
            assert_no_named_policy_outputs(subpool_records, forbidden_fields)
            assert_no_named_policy_outputs(finite_k_records, forbidden_fields)
            scorer_result = {
                "channel_id": channel_id,
                "scorer_policy_id": channel["scorer_policy_id"],
                "scorer_fingerprint_sha256": manifest_channels[channel_id][
                    "scorer_fingerprint_sha256"
                ],
                "channel_role": channel["role"],
                "full_pool": full_pool,
                "fixed_pool_results": fixed_results,
                "subpool_size_summary": list(
                    summarize_subpool_records(
                        subpool_records,
                        model_count=len(canonical_models),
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
                "RECOMPUTE_SCORER_ORDER_MISMATCH",
                "Recomputed scorer outputs differ from contract order.",
            )
        benchmark_results.append(
            {
                "benchmark_id": benchmark_id,
                "input_view_id": benchmark["input_view_id"],
                "query_count": int(benchmark["query_count"]),
                "draw_count": int(benchmark["draw_count"]),
                "query_weight_policy": "equal",
                "display_channel_id": benchmark["display_channel_id"],
                "scorer_results": scorer_results,
                "scorer_range": scorer_metric_range(
                    tuple(range_inputs),
                    "absolute_product_premium_plugin_mean",
                ).as_result_dict(),
            }
        )

    expected_subpool_rows = sum(
        len(item["retained_scorer_channels"]) for item in contract["benchmarks"]
    ) * ((1 << len(canonical_models)) - 1)
    expected_finite_rows = sum(
        len(item["retained_scorer_channels"]) for item in contract["benchmarks"]
    ) * permutation_count * len(k_grid)
    if (
        len(all_subpool_records) != expected_subpool_rows
        or len(all_finite_k_records) != expected_finite_rows
    ):
        raise ScientificInvariantError(
            "RECOMPUTE_ROW_COUNT_MISMATCH",
            "Recomputed E3 or E5 rows are incomplete.",
        )

    subpool_bytes = canonical_jsonl_bytes(all_subpool_records)
    finite_k_bytes = canonical_jsonl_bytes(all_finite_k_records)
    scientific_results: dict[str, Any] = {
        "schema_version": "routing-oracle.scientific-results.v1",
        "result_id": "routing-oracle-canonical-analysis-v1",
        "contract_id": contract["contract_id"],
        "analysis_contract_sha256": contract_sha256,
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
    assert_no_named_policy_outputs(scientific_results, forbidden_fields)
    validate_json_schema(
        scientific_results,
        _reviewed_schema(source_tree, _SCIENTIFIC_RESULTS_SCHEMA_PATH),
        error_type=ScientificInvariantError,
        error_code="RECOMPUTE_SCIENTIFIC_SCHEMA_INVALID",
    )
    scientific_bytes = canonical_json_bytes(scientific_results)
    rendered_scientific = load_strict_json_bytes(
        scientific_bytes,
        error_type=ScientificInvariantError,
        error_code="RECOMPUTE_SCIENTIFIC_JSON_INVALID",
    )
    rendered_finite_k = tuple(
        load_strict_json_bytes(
            line,
            error_type=ScientificInvariantError,
            error_code="RECOMPUTE_FINITE_K_JSONL_INVALID",
        )
        for line in finite_k_bytes.splitlines()
    )
    display_channels = {
        item["benchmark_id"]: item["display_channel_id"]
        for item in contract["benchmarks"]
    }
    artifacts: dict[str, bytes] = {
        "scientific_results.json": scientific_bytes,
        "subpool_results.jsonl": subpool_bytes,
        "finite_k_results.jsonl": finite_k_bytes,
        "tables/core_metrics.tex": render_core_metrics_tex(rendered_scientific).encode(
            "utf-8"
        ),
        "tables/scorer_sensitivity.tex": render_scorer_sensitivity_tex(
            rendered_scientific
        ).encode("utf-8"),
        "figures/core_metrics.svg": render_core_metrics_svg(rendered_scientific).encode(
            "utf-8"
        ),
        "figures/robustness.svg": render_finite_k_svg(
            rendered_finite_k,
            display_channels,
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
            "logical_path": "configs/analysis_contract_v1.json",
            "sha256": contract_sha256,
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
    validate_json_schema(
        receipt,
        _reviewed_schema(source_tree, _RECEIPT_SCHEMA_PATH),
        error_type=ScientificInvariantError,
        error_code="RECOMPUTE_RECEIPT_SCHEMA_INVALID",
    )
    artifacts["analysis_receipt.json"] = stable_json_bytes(receipt)
    expected_outputs = tuple(contract["output_contract"]["canonical_outputs"])
    if tuple(artifacts) != expected_outputs:
        raise ScientificInvariantError(
            "RECOMPUTE_OUTPUT_SET_MISMATCH",
            "Recomputed outputs differ from the contract allowlist.",
        )
    return artifacts

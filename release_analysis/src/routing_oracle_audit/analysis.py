"""Pure experiment kernels for E1--E5.

The module receives already validated canonical arrays. It performs no file
discovery, policy evaluation, scorer selection, randomness, or output writes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .coupling import (
    assert_product_inside_frechet,
    assert_union_inside_frechet,
    frechet_premium_bounds,
    frechet_union_bounds,
    paired_index_union,
    product_coupling_union,
)
from .errors import InputValidationError, ScientificInvariantError
from .estimands import (
    _require_binary_tensor,
    _require_probability_matrix,
    absolute_premium,
    empirical_cell_marginals,
    equal_weight_mean,
    per_model_equal_weight_accuracy,
    single_commit_ceiling,
)
from .finite_k import finite_k_cell_marginals, validate_k_grid, validate_permutations
from .pool_sensitivity import (
    ModelPool,
    enumerate_nonempty_subpools,
    leave_one_group_out_pools,
    resolve_fixed_pool,
)


PRODUCT_COUPLING_ID = "independent_product_of_empirical_marginals"
PAIRED_COUPLING_ID = "archived_same_draw_index_engineering_pairing"


def _require_model_identity(
    model_ids: Sequence[str],
    expected_count: int,
) -> tuple[str, ...]:
    if isinstance(model_ids, (str, bytes)) or not isinstance(model_ids, Sequence):
        raise InputValidationError(
            "MODEL_IDENTITY_MISMATCH",
            "model_ids must be an ordered sequence.",
        )
    values = tuple(model_ids)
    if (
        len(values) != expected_count
        or len(set(values)) != expected_count
        or any(not isinstance(value, str) or not value for value in values)
    ):
        raise InputValidationError(
            "MODEL_IDENTITY_MISMATCH",
            "model_ids do not match the model axis.",
        )
    return values


def _metric_block_from_arrays(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    model_ids: tuple[str, ...],
    pool_id: str,
    *,
    tolerance: float,
) -> dict[str, Any]:
    _require_probability_matrix(probabilities)
    assert_product_inside_frechet(probabilities, tolerance=tolerance)
    product = product_coupling_union(probabilities)
    ceiling = single_commit_ceiling(probabilities)
    premium = absolute_premium(product, ceiling, tolerance=tolerance)
    lower, upper = frechet_union_bounds(probabilities)
    premium_lower, premium_upper = frechet_premium_bounds(probabilities)
    paired = paired_index_union(outcomes)
    assert_union_inside_frechet(
        probabilities,
        paired,
        union_label="paired-index engineering union",
        tolerance=tolerance,
    )
    model_accuracy = per_model_equal_weight_accuracy(probabilities)

    if len(model_ids) == 1 and np.any(premium != 0.0):
        raise ScientificInvariantError(
            "SINGLETON_PREMIUM_NONZERO",
            "A singleton model pool produced nonzero product premium.",
        )
    identification_width = absolute_premium(upper, lower, tolerance=tolerance)
    if not np.array_equal(identification_width, premium_upper):
        raise ScientificInvariantError(
            "FRECHET_WIDTH_MISMATCH",
            "Fréchet width and premium upper endpoint differ.",
        )

    return {
        "pool_id": pool_id,
        "model_ids": list(model_ids),
        "query_count": int(outcomes.shape[1]),
        "draw_count": int(outcomes.shape[2]),
        "product_coupling_id": PRODUCT_COUPLING_ID,
        "product_union_plugin_mean": equal_weight_mean(product),
        "single_commit_ceiling_plugin_mean": equal_weight_mean(ceiling),
        "absolute_product_premium_plugin_mean": equal_weight_mean(premium),
        "frechet_union_lower_mean": equal_weight_mean(lower),
        "frechet_union_upper_mean": equal_weight_mean(upper),
        "frechet_premium_lower_mean": equal_weight_mean(premium_lower),
        "frechet_premium_upper_mean": equal_weight_mean(premium_upper),
        "frechet_identification_width_mean": equal_weight_mean(identification_width),
        "paired_index_coupling_id": PAIRED_COUPLING_ID,
        "paired_index_union_descriptive_mean": equal_weight_mean(paired),
        "paired_minus_product_mean": equal_weight_mean(paired - product),
        "model_accuracies": [
            {"model_id": model_id, "empirical_accuracy": float(value)}
            for model_id, value in zip(model_ids, model_accuracy, strict=True)
        ],
    }


def compute_metric_block(
    outcomes: np.ndarray,
    canonical_model_ids: Sequence[str],
    pool: ModelPool,
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compute the complete E1/E2 metric block for one declared pool."""

    tensor = _require_binary_tensor(outcomes)
    canonical = _require_model_identity(canonical_model_ids, tensor.shape[0])
    if any(index < 0 or index >= tensor.shape[0] for index in pool.model_indices):
        raise InputValidationError(
            "POOL_MODEL_INDEX_INVALID",
            "A declared pool index is outside the canonical model axis.",
        )
    expected_ids = tuple(canonical[index] for index in pool.model_indices)
    if expected_ids != pool.model_ids:
        raise InputValidationError(
            "POOL_MODEL_IDENTITY_MISMATCH",
            "A declared pool's IDs do not match its canonical indices.",
        )
    selected = np.take(tensor, np.asarray(pool.model_indices, dtype=np.int64), axis=0)
    probabilities = empirical_cell_marginals(selected)
    return _metric_block_from_arrays(
        selected,
        probabilities,
        pool.model_ids,
        pool.pool_id,
        tolerance=tolerance,
    )


def resolve_contract_pools(
    model_pool_contract: Mapping[str, Any],
) -> tuple[tuple[ModelPool, ...], tuple[ModelPool, ...]]:
    """Resolve fixed and leave-group-out pools without outcome access."""

    canonical = tuple(model_pool_contract["canonical_model_ids"])
    fixed = tuple(
        resolve_fixed_pool(
            str(entry["pool_id"]),
            canonical,
            tuple(entry["model_ids"]),
        )
        for entry in model_pool_contract["fixed_pools"]
    )
    groups = tuple(
        (str(entry["group_id"]), tuple(entry["model_ids"]))
        for entry in model_pool_contract["declared_provenance_groups"]
    )
    leave_out = leave_one_group_out_pools(canonical, groups)
    expected_order = tuple(model_pool_contract["leave_one_group_out"]["group_order"])
    actual_order = tuple(pool.pool_id.removeprefix("leave_group_out__") for pool in leave_out)
    if actual_order != expected_order:
        raise InputValidationError(
            "PROVENANCE_GROUP_ORDER_MISMATCH",
            "Leave-group-out order differs from the analysis contract.",
        )
    return fixed, leave_out


def compute_fixed_pool_results(
    outcomes: np.ndarray,
    model_pool_contract: Mapping[str, Any],
    *,
    tolerance: float = 1e-12,
) -> tuple[dict[str, Any], ...]:
    """Run E4 for every predeclared fixed and leave-group-out pool."""

    canonical = tuple(model_pool_contract["canonical_model_ids"])
    fixed, leave_out = resolve_contract_pools(model_pool_contract)
    result: list[dict[str, Any]] = []
    for pool in fixed:
        result.append(
            {
                "pool_type": "predeclared_fixed_pool",
                "metrics": compute_metric_block(
                    outcomes, canonical, pool, tolerance=tolerance
                ),
            }
        )
    for pool in leave_out:
        result.append(
            {
                "pool_type": "leave_one_declared_group_out",
                "removed_group_id": pool.pool_id.removeprefix("leave_group_out__"),
                "metrics": compute_metric_block(
                    outcomes, canonical, pool, tolerance=tolerance
                ),
            }
        )
    return tuple(result)


def compute_exact_subpool_records(
    benchmark_id: str,
    channel_id: str,
    outcomes: np.ndarray,
    canonical_model_ids: Sequence[str],
    *,
    tolerance: float = 1e-12,
) -> tuple[dict[str, Any], ...]:
    """Run E3 for every nonempty subset using an exact bitmask recurrence."""

    tensor = _require_binary_tensor(outcomes)
    canonical = _require_model_identity(canonical_model_ids, tensor.shape[0])
    pools = enumerate_nonempty_subpools(canonical)
    expected_count = (1 << tensor.shape[0]) - 1
    if len(pools) != expected_count:
        raise ScientificInvariantError(
            "SUBPOOL_COUNT_MISMATCH",
            "Exact subpool enumeration did not produce 2^M-1 records.",
        )

    probabilities = empirical_cell_marginals(tensor)
    state_count = expected_count + 1
    query_count, draw_count = tensor.shape[1], tensor.shape[2]
    paired_any = np.zeros((state_count, query_count, draw_count), dtype=np.uint8)
    records: list[dict[str, Any]] = []

    for pool in pools:
        mask = pool.bitmask
        least_significant_bit = mask & -mask
        model_index = least_significant_bit.bit_length() - 1
        previous = mask ^ least_significant_bit
        paired_any[mask] = np.maximum(paired_any[previous], tensor[model_index])

        selected_indices = np.asarray(pool.model_indices, dtype=np.int64)
        selected_probabilities = np.take(probabilities, selected_indices, axis=0)
        product = product_coupling_union(selected_probabilities)
        selected_ceiling = single_commit_ceiling(selected_probabilities)
        premium = absolute_premium(product, selected_ceiling, tolerance=tolerance)
        frechet_lower, frechet_upper = frechet_union_bounds(selected_probabilities)
        frechet_premium_upper = absolute_premium(
            frechet_upper,
            selected_ceiling,
            tolerance=tolerance,
        )
        paired = paired_any[mask].mean(axis=1, dtype=np.float64)
        assert_product_inside_frechet(selected_probabilities, tolerance=tolerance)
        assert_union_inside_frechet(
            selected_probabilities,
            paired,
            union_label="paired-index engineering union",
            tolerance=tolerance,
        )
        if pool.size == 1 and np.any(premium != 0.0):
            raise ScientificInvariantError(
                "SINGLETON_PREMIUM_NONZERO",
                "A singleton subpool produced nonzero premium.",
            )
        if np.any(product > frechet_upper + tolerance):
            raise ScientificInvariantError(
                "PRODUCT_OUTSIDE_FRECHET",
                "A subpool product union exceeds its Fréchet upper endpoint.",
            )

        records.append(
            {
                "schema_version": "routing-oracle.subpool-record.v1",
                "benchmark_id": benchmark_id,
                "channel_id": channel_id,
                "bitmask": mask,
                "pool_id": pool.pool_id,
                "pool_size": pool.size,
                "model_ids": list(pool.model_ids),
                "query_count": query_count,
                "draw_count": draw_count,
                "product_coupling_id": PRODUCT_COUPLING_ID,
                "product_union_plugin_mean": float(product.mean(dtype=np.float64)),
                "single_commit_ceiling_plugin_mean": float(
                    selected_ceiling.mean(dtype=np.float64)
                ),
                "absolute_product_premium_plugin_mean": float(
                    premium.mean(dtype=np.float64)
                ),
                "frechet_premium_upper_mean": float(
                    frechet_premium_upper.mean(dtype=np.float64)
                ),
                "frechet_union_lower_mean": float(
                    frechet_lower.mean(dtype=np.float64)
                ),
                "frechet_union_upper_mean": float(
                    frechet_upper.mean(dtype=np.float64)
                ),
                "paired_index_coupling_id": PAIRED_COUPLING_ID,
                "paired_index_union_descriptive_mean": float(
                    paired.mean(dtype=np.float64)
                ),
            }
        )
    return tuple(records)


def compute_finite_k_records(
    benchmark_id: str,
    channel_id: str,
    outcomes: np.ndarray,
    canonical_model_ids: Sequence[str],
    permutations: np.ndarray,
    k_grid: Sequence[int],
    *,
    tolerance: float = 1e-12,
) -> tuple[dict[str, Any], ...]:
    """Run E5 on every frozen nested-prefix replicate for the full pool."""

    tensor = _require_binary_tensor(outcomes)
    canonical = _require_model_identity(canonical_model_ids, tensor.shape[0])
    frozen_permutations = validate_permutations(permutations, tensor.shape[2])
    k_values = validate_k_grid(k_grid, tensor.shape[2])
    marginals = finite_k_cell_marginals(tensor, frozen_permutations, k_values)
    records: list[dict[str, Any]] = []
    full_k_reference: tuple[float, float, float, float, float] | None = None

    for replicate_index, permutation in enumerate(frozen_permutations):
        for k_index, k in enumerate(k_values):
            probabilities = marginals[replicate_index, k_index]
            assert_product_inside_frechet(probabilities, tolerance=tolerance)
            product = product_coupling_union(probabilities)
            ceiling = single_commit_ceiling(probabilities)
            premium = absolute_premium(product, ceiling, tolerance=tolerance)
            _, frechet_upper = frechet_union_bounds(probabilities)
            frechet_width = absolute_premium(
                frechet_upper, ceiling, tolerance=tolerance
            )
            prefix = permutation[:k]
            selected = np.take(tensor, prefix, axis=2)
            paired = paired_index_union(selected)
            assert_union_inside_frechet(
                probabilities,
                paired,
                union_label="paired-index engineering union",
                tolerance=tolerance,
            )
            width_mean = equal_weight_mean(frechet_width)
            values = (
                equal_weight_mean(product),
                equal_weight_mean(ceiling),
                equal_weight_mean(premium),
                equal_weight_mean(paired),
                width_mean,
            )
            if k == tensor.shape[2]:
                if full_k_reference is None:
                    full_k_reference = values
                elif values != full_k_reference:
                    raise ScientificInvariantError(
                        "FINITE_K_FULL_DRAW_MISMATCH",
                        "Full-k metrics differ across complete permutations.",
                    )
            records.append(
                {
                    "schema_version": "routing-oracle.finite-k-record.v1",
                    "benchmark_id": benchmark_id,
                    "channel_id": channel_id,
                    "permutation_index": replicate_index,
                    "k": k,
                    "model_count": len(canonical),
                    "query_count": int(tensor.shape[1]),
                    "product_coupling_id": PRODUCT_COUPLING_ID,
                    "product_union_plugin_mean": values[0],
                    "single_commit_ceiling_plugin_mean": values[1],
                    "absolute_product_premium_plugin_mean": values[2],
                    "frechet_identification_width_mean": width_mean,
                    "paired_index_coupling_id": PAIRED_COUPLING_ID,
                    "paired_index_union_descriptive_mean": values[3],
                }
            )
    return tuple(records)

"""Deterministic descriptive summaries for E3 and E5 raw records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np

from .errors import ScientificInvariantError


_PREMIUM_FIELD = "absolute_product_premium_plugin_mean"


def _finite_probability(record: Mapping[str, Any]) -> float:
    value = record.get(_PREMIUM_FIELD)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScientificInvariantError(
            "SUMMARY_PREMIUM_INVALID",
            "A descriptive-summary record lacks a numeric premium.",
        )
    result = float(value)
    if not np.isfinite(result) or result < 0.0 or result > 1.0:
        raise ScientificInvariantError(
            "SUMMARY_PREMIUM_INVALID",
            "A descriptive-summary premium lies outside [0,1].",
        )
    return result


def _describe(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ScientificInvariantError(
            "SUMMARY_GROUP_EMPTY",
            "Every declared descriptive-summary group must be nonempty.",
        )
    array = np.asarray(tuple(values), dtype=np.float64)
    return {
        "minimum": float(np.min(array)),
        "median": float(median(values)),
        "mean": float(np.mean(array, dtype=np.float64)),
        "maximum": float(np.max(array)),
    }


def summarize_subpool_records(
    records: Sequence[Mapping[str, Any]],
    *,
    model_count: int,
) -> tuple[dict[str, Any], ...]:
    """Summarize all exact subpools by size without treating them as iid."""

    expected_total = (1 << model_count) - 1
    if len(records) != expected_total:
        raise ScientificInvariantError(
            "SUBPOOL_SUMMARY_RECORD_COUNT_MISMATCH",
            "Subpool summarization requires the complete nonempty power set.",
        )
    observed_masks = tuple(int(record["bitmask"]) for record in records)
    if observed_masks != tuple(range(1, expected_total + 1)):
        raise ScientificInvariantError(
            "SUBPOOL_SUMMARY_ORDER_MISMATCH",
            "Subpool records must be in complete ascending bitmask order.",
        )
    summaries: list[dict[str, Any]] = []
    for pool_size in range(1, model_count + 1):
        selected = [
            _finite_probability(record)
            for record in records
            if int(record["pool_size"]) == pool_size
        ]
        expected_count = math.comb(model_count, pool_size)
        if len(selected) != expected_count:
            raise ScientificInvariantError(
                "SUBPOOL_SIZE_STRATUM_COUNT_MISMATCH",
                "A subpool-size stratum has the wrong combinatorial count.",
            )
        summary: dict[str, Any] = {
            "pool_size": pool_size,
            "subpool_count": expected_count,
        }
        summary.update(_describe(selected))
        summaries.append(summary)
    return tuple(summaries)


def summarize_finite_k_records(
    records: Sequence[Mapping[str, Any]],
    *,
    k_grid: Sequence[int],
    permutation_count: int,
) -> tuple[dict[str, Any], ...]:
    """Summarize every frozen-prefix replicate by k with no interval claim."""

    expected_pairs = tuple(
        (replicate, int(k))
        for replicate in range(permutation_count)
        for k in k_grid
    )
    actual_pairs = tuple(
        (int(record["permutation_index"]), int(record["k"]))
        for record in records
    )
    if actual_pairs != expected_pairs:
        raise ScientificInvariantError(
            "FINITE_K_SUMMARY_ORDER_MISMATCH",
            "Finite-k records are incomplete or not in replicate-major order.",
        )
    summaries: list[dict[str, Any]] = []
    for k in k_grid:
        selected = [
            _finite_probability(record)
            for record in records
            if int(record["k"]) == int(k)
        ]
        if len(selected) != permutation_count:
            raise ScientificInvariantError(
                "FINITE_K_REPLICATE_COUNT_MISMATCH",
                "A finite-k stratum does not retain every frozen replicate.",
            )
        summary: dict[str, Any] = {
            "k": int(k),
            "replicate_count": permutation_count,
        }
        summary.update(_describe(selected))
        summaries.append(summary)
    return tuple(summaries)

"""Finite-draw sensitivity on externally frozen, nested draw prefixes.

This module intentionally contains no RNG and no permutation derivation.  A
caller must provide the complete, explicitly recorded permutations from the
reviewed analysis contract.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from .errors import InputValidationError, ScientificInvariantError
from .estimands import _require_binary_tensor


def derive_sha256_ranked_permutations(
    benchmark_id: str,
    *,
    permutation_count: int,
    draw_count: int,
) -> np.ndarray:
    """Derive the frozen outcome-independent draw ordering mechanically.

    Draw indices are ranked by the lowercase SHA-256 digest of the exact UTF-8
    payload ``routing-oracle-fixed-tensor-v1|finite-k|benchmark|replicate|draw``.
    The integer draw index is the explicit collision tie-break.
    """

    if not isinstance(benchmark_id, str) or not benchmark_id:
        raise InputValidationError("benchmark_id must be a nonempty string")
    if (
        isinstance(permutation_count, bool)
        or not isinstance(permutation_count, int)
        or permutation_count <= 0
    ):
        raise InputValidationError("permutation_count must be a positive integer")
    if isinstance(draw_count, bool) or not isinstance(draw_count, int) or draw_count <= 0:
        raise InputValidationError("draw_count must be a positive integer")
    result = np.empty((permutation_count, draw_count), dtype=np.int64)
    for replicate in range(permutation_count):
        ranked = sorted(
            range(draw_count),
            key=lambda draw_index: (
                hashlib.sha256(
                    (
                        "routing-oracle-fixed-tensor-v1|finite-k|"
                        f"{benchmark_id}|{replicate}|{draw_index}"
                    ).encode("utf-8")
                ).hexdigest(),
                draw_index,
            ),
        )
        result[replicate] = np.asarray(ranked, dtype=np.int64)
    return result


def validate_k_grid(k_grid: Sequence[int], draw_count: int) -> tuple[int, ...]:
    """Validate a strictly increasing nested-prefix grid ending at full ``K``."""

    if isinstance(draw_count, bool) or not isinstance(draw_count, int):
        raise InputValidationError("draw_count must be an integer")
    if draw_count <= 0:
        raise InputValidationError("draw_count must be positive")
    if isinstance(k_grid, (str, bytes)) or not isinstance(k_grid, Sequence):
        raise InputValidationError("k_grid must be an ordered sequence")
    values = tuple(k_grid)
    if not values:
        raise InputValidationError("k_grid must be nonempty")
    if any(isinstance(k, bool) or not isinstance(k, int) for k in values):
        raise InputValidationError("every k value must be an integer")
    if any(k <= 0 or k > draw_count for k in values):
        raise InputValidationError("every k value must lie in [1, draw_count]")
    if tuple(sorted(set(values))) != values:
        raise InputValidationError("k_grid must be unique and strictly increasing")
    if values[-1] != draw_count:
        raise InputValidationError("k_grid must end at the full draw_count")
    return values


def validate_permutations(
    permutations: np.ndarray,
    draw_count: int,
) -> np.ndarray:
    """Validate explicitly listed zero-based full draw permutations.

    The exact required representation is a two-dimensional ``int64`` array
    with one complete permutation per row.  Inputs are never cast.
    """

    if isinstance(draw_count, bool) or not isinstance(draw_count, int):
        raise InputValidationError("draw_count must be an integer")
    if draw_count <= 0:
        raise InputValidationError("draw_count must be positive")
    if not isinstance(permutations, np.ndarray):
        raise InputValidationError("permutations must be a numpy.ndarray")
    if permutations.dtype != np.dtype(np.int64):
        raise InputValidationError("permutations must have dtype int64")
    if permutations.ndim != 2:
        raise InputValidationError(
            "permutations must have shape (replicate, draw_count)"
        )
    if permutations.shape[0] <= 0 or permutations.shape[1] != draw_count:
        raise InputValidationError(
            "permutations must have shape (positive_replicate_count, draw_count)"
        )

    expected = np.arange(draw_count, dtype=np.int64)
    for replicate_index, permutation in enumerate(permutations):
        if not np.array_equal(np.sort(permutation), expected):
            raise InputValidationError(
                f"permutation row {replicate_index} is not exactly 0..draw_count-1"
            )
    return permutations


def nested_prefixes(
    permutation: np.ndarray,
    k_grid: Sequence[int],
) -> tuple[tuple[int, ...], ...]:
    """Return immutable nested prefixes from one explicit full permutation."""

    if not isinstance(permutation, np.ndarray):
        raise InputValidationError("permutation must be a numpy.ndarray")
    if permutation.dtype != np.dtype(np.int64):
        raise InputValidationError("permutation must have dtype int64")
    if permutation.ndim != 1 or permutation.size == 0:
        raise InputValidationError(
            "permutation must be a nonempty one-dimensional array"
        )
    validated = validate_permutations(permutation[np.newaxis, :], permutation.size)
    values = validate_k_grid(k_grid, permutation.size)
    row = validated[0]
    return tuple(tuple(int(index) for index in row[:k]) for k in values)


def finite_k_cell_marginals(
    outcomes: np.ndarray,
    permutations: np.ndarray,
    k_grid: Sequence[int],
) -> np.ndarray:
    """Compute empirical cell marginals for every frozen prefix.

    Returns a ``float64`` array with shape
    ``(replicate, k_grid_index, model, query)``.  Each ``k`` slice uses the
    first ``k`` entries of the corresponding full permutation, so the samples
    are nested by construction.
    """

    tensor = _require_binary_tensor(outcomes)
    draw_count = tensor.shape[2]
    frozen_permutations = validate_permutations(permutations, draw_count)
    values = validate_k_grid(k_grid, draw_count)

    result = np.empty(
        (
            frozen_permutations.shape[0],
            len(values),
            tensor.shape[0],
            tensor.shape[1],
        ),
        dtype=np.float64,
    )
    for replicate_index, permutation in enumerate(frozen_permutations):
        prefixes = nested_prefixes(permutation, values)
        for k_index, prefix in enumerate(prefixes):
            selected = np.take(
                tensor,
                np.asarray(prefix, dtype=np.int64),
                axis=2,
            )
            result[replicate_index, k_index] = selected.mean(
                axis=2,
                dtype=np.float64,
            )

    full_draw_reference = tensor.mean(axis=2, dtype=np.float64)
    for replicate_index in range(result.shape[0]):
        if not np.array_equal(result[replicate_index, -1], full_draw_reference):
            raise ScientificInvariantError(
                "full-k marginal differs across complete draw permutations"
            )
    return result

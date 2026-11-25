"""Core empirical estimands for the fixed-tensor audit.

All public functions are pure: they neither mutate inputs nor read global or
filesystem state.  The canonical outcome layout is ``(model, query, draw)``.
No function in this module guesses an axis, casts an input, or clips a result.
"""

from __future__ import annotations

import numpy as np

from .errors import InputValidationError, ScientificInvariantError


def _require_binary_tensor(outcomes: np.ndarray) -> np.ndarray:
    """Validate and return a canonical ``uint8`` binary outcome tensor."""

    if not isinstance(outcomes, np.ndarray):
        raise InputValidationError("outcomes must be a numpy.ndarray")
    if outcomes.dtype != np.dtype(np.uint8):
        raise InputValidationError("outcomes must have dtype uint8")
    if outcomes.ndim != 3:
        raise InputValidationError(
            "outcomes must have shape (model, query, draw)"
        )
    if any(size <= 0 for size in outcomes.shape):
        raise InputValidationError("every outcome axis must be nonempty")
    if not np.logical_or(outcomes == 0, outcomes == 1).all():
        raise InputValidationError("outcomes must contain only binary values 0 and 1")
    return outcomes


def _require_probability_matrix(probabilities: np.ndarray) -> np.ndarray:
    """Validate and return a ``float64`` matrix with shape ``(model, query)``."""

    if not isinstance(probabilities, np.ndarray):
        raise InputValidationError("probabilities must be a numpy.ndarray")
    if probabilities.dtype != np.dtype(np.float64):
        raise InputValidationError("probabilities must have dtype float64")
    if probabilities.ndim != 2:
        raise InputValidationError(
            "probabilities must have shape (model, query)"
        )
    if any(size <= 0 for size in probabilities.shape):
        raise InputValidationError("every probability axis must be nonempty")
    if not np.isfinite(probabilities).all():
        raise InputValidationError("probabilities must all be finite")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise InputValidationError("probabilities must lie in [0, 1]")
    return probabilities


def _require_probability_vector(values: np.ndarray, *, name: str) -> np.ndarray:
    """Validate and return a nonempty one-dimensional probability vector."""

    if not isinstance(values, np.ndarray):
        raise InputValidationError(f"{name} must be a numpy.ndarray")
    if values.dtype != np.dtype(np.float64):
        raise InputValidationError(f"{name} must have dtype float64")
    if values.ndim != 1 or values.size == 0:
        raise InputValidationError(f"{name} must be a nonempty one-dimensional array")
    if not np.isfinite(values).all():
        raise InputValidationError(f"{name} must contain only finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise InputValidationError(f"{name} must lie in [0, 1]")
    return values


def empirical_cell_marginals(outcomes: np.ndarray) -> np.ndarray:
    """Return empirical correctness for every model-query cell.

    Parameters
    ----------
    outcomes:
        A binary ``uint8`` tensor with canonical shape ``(M, N, K)``.

    Returns
    -------
    numpy.ndarray
        A newly allocated ``float64`` array with shape ``(M, N)``.
    """

    tensor = _require_binary_tensor(outcomes)
    return tensor.mean(axis=2, dtype=np.float64)


def single_commit_ceiling(probabilities: np.ndarray) -> np.ndarray:
    """Return the per-query clairvoyant single-commit ceiling ``max_m p_im``."""

    matrix = _require_probability_matrix(probabilities)
    return np.max(matrix, axis=0).astype(np.float64, copy=False)


def per_model_equal_weight_accuracy(probabilities: np.ndarray) -> np.ndarray:
    """Return the equal-query-weight mean marginal for each model."""

    matrix = _require_probability_matrix(probabilities)
    return matrix.mean(axis=1, dtype=np.float64)


def equal_weight_mean(query_values: np.ndarray) -> float:
    """Aggregate a fixed benchmark's query-level values with equal weights."""

    if not isinstance(query_values, np.ndarray):
        raise InputValidationError("query_values must be a numpy.ndarray")
    if query_values.dtype != np.dtype(np.float64):
        raise InputValidationError("query_values must have dtype float64")
    if query_values.ndim != 1 or query_values.size == 0:
        raise InputValidationError(
            "query_values must be a nonempty one-dimensional array"
        )
    if not np.isfinite(query_values).all():
        raise InputValidationError("query_values must contain only finite values")
    return float(query_values.mean(dtype=np.float64))


def absolute_premium(
    union: np.ndarray,
    ceiling: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Return ``union - ceiling`` with narrow roundoff canonicalization.

    Values in ``[-tolerance, 0)`` are canonicalized to exactly zero.  Any more
    negative value is a scientific invariant failure, rather than something
    that may be silently clipped.
    """

    union_values = _require_probability_vector(union, name="union")
    ceiling_values = _require_probability_vector(ceiling, name="ceiling")
    if union_values.shape != ceiling_values.shape:
        raise InputValidationError("union and ceiling must have identical shapes")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (float, int)):
        raise InputValidationError("tolerance must be a finite nonnegative number")
    tolerance_value = float(tolerance)
    if not np.isfinite(tolerance_value) or tolerance_value < 0.0:
        raise InputValidationError("tolerance must be a finite nonnegative number")

    difference = union_values - ceiling_values
    if np.any(difference < -tolerance_value):
        minimum = float(np.min(difference))
        raise ScientificInvariantError(
            f"union is below the single-commit ceiling (minimum premium {minimum})"
        )

    result = difference.copy()
    roundoff_mask = np.logical_and(result < 0.0, result >= -tolerance_value)
    result[roundoff_mask] = 0.0
    return result

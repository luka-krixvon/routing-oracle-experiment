"""Named coupling calculations for the fixed-tensor audit.

The product reference, marginally identified Fréchet interval, and archived
same-index diagnostic are deliberately separate APIs.  Calling one never
implicitly substitutes for another.
"""

from __future__ import annotations

import numpy as np

from .errors import InputValidationError, ScientificInvariantError
from .estimands import _require_binary_tensor, _require_probability_matrix


def _require_tolerance(tolerance: float) -> float:
    if isinstance(tolerance, bool) or not isinstance(tolerance, (float, int)):
        raise InputValidationError("tolerance must be a finite nonnegative number")
    value = float(tolerance)
    if not np.isfinite(value) or value < 0.0:
        raise InputValidationError("tolerance must be a finite nonnegative number")
    return value


def product_coupling_union(probabilities: np.ndarray) -> np.ndarray:
    """Return ``1 - product_m(1 - p_im)`` for every query."""

    matrix = _require_probability_matrix(probabilities)
    if matrix.shape[0] == 1:
        # This is a mathematical identity, not a numerical approximation.
        # Computing 1-(1-p) can otherwise create a positive one-ulp artifact
        # for valid K=30 marginals such as 7/30.
        return matrix[0].copy()
    union = 1.0 - np.prod(1.0 - matrix, axis=0, dtype=np.float64)
    return union.astype(np.float64, copy=False)


def frechet_union_bounds(
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return marginally identified lower and upper union bounds per query.

    The lower endpoint is ``max_m p_im`` and the upper endpoint is
    ``min(1, sum_m p_im)``.  The use of ``minimum`` here implements the
    mathematical Fréchet formula; it is not silent numerical clipping.
    """

    matrix = _require_probability_matrix(probabilities)
    lower = np.max(matrix, axis=0).astype(np.float64, copy=False)
    upper = np.minimum(1.0, np.sum(matrix, axis=0, dtype=np.float64))
    return lower, upper.astype(np.float64, copy=False)


def frechet_premium_bounds(
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-query bounds on union minus the single-commit ceiling."""

    lower_union, upper_union = frechet_union_bounds(probabilities)
    premium_lower = np.zeros_like(lower_union, dtype=np.float64)
    premium_upper = upper_union - lower_union
    return premium_lower, premium_upper.astype(np.float64, copy=False)


def paired_index_union(outcomes: np.ndarray) -> np.ndarray:
    """Return the archived same-index union for each query.

    The result is ``mean_j(max_m B_imj)``.  It is an engineering-pairing
    diagnostic only and makes no independence or natural-coupling claim.
    """

    tensor = _require_binary_tensor(outcomes)
    any_model_correct = np.max(tensor, axis=0)
    return any_model_correct.mean(axis=1, dtype=np.float64)


def assert_product_inside_frechet(
    probabilities: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> None:
    """Fail if the named product reference leaves its Fréchet interval."""

    product = product_coupling_union(probabilities)
    assert_union_inside_frechet(
        probabilities,
        product,
        union_label="product-coupling union",
        tolerance=tolerance,
    )


def assert_union_inside_frechet(
    probabilities: np.ndarray,
    union: np.ndarray,
    *,
    union_label: str,
    tolerance: float = 1e-12,
) -> None:
    """Fail unless a named per-query union lies inside its marginal bounds."""

    matrix = _require_probability_matrix(probabilities)
    if not isinstance(union_label, str) or not union_label:
        raise InputValidationError("union_label must be a nonempty string")
    if not isinstance(union, np.ndarray) or union.dtype != np.dtype(np.float64):
        raise InputValidationError("union must be a float64 numpy.ndarray")
    if union.shape != (matrix.shape[1],) or not np.isfinite(union).all():
        raise InputValidationError("union must be a finite per-query vector")
    tolerance_value = _require_tolerance(tolerance)
    lower, upper = frechet_union_bounds(matrix)
    if np.any(union < lower - tolerance_value):
        raise ScientificInvariantError(
            f"{union_label} is below the Fréchet lower endpoint"
        )
    if np.any(union > upper + tolerance_value):
        raise ScientificInvariantError(
            f"{union_label} is above the Fréchet upper endpoint"
        )

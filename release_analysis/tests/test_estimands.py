"""Synthetic tests for the fixed-tensor empirical estimands."""

from __future__ import annotations

import numpy as np
import pytest

from routing_oracle_audit.errors import InputValidationError, ScientificInvariantError
from routing_oracle_audit.estimands import (
    absolute_premium,
    empirical_cell_marginals,
    equal_weight_mean,
    per_model_equal_weight_accuracy,
    single_commit_ceiling,
)


def _two_model_tensor() -> np.ndarray:
    return np.asarray(
        [
            [[1, 0, 1, 0], [1, 1, 1, 1]],
            [[0, 1, 0, 1], [0, 0, 0, 0]],
        ],
        dtype=np.uint8,
    )


def test_empirical_marginals_and_single_commit_ceiling() -> None:
    marginals = empirical_cell_marginals(_two_model_tensor())

    assert marginals.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(
        marginals,
        np.asarray([[0.5, 1.0], [0.5, 0.0]], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        single_commit_ceiling(marginals),
        np.asarray([0.5, 1.0], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        per_model_equal_weight_accuracy(marginals),
        np.asarray([0.75, 0.25], dtype=np.float64),
    )


def test_equal_weight_mean_is_within_benchmark_only() -> None:
    values = np.asarray([0.25, 0.75, 1.0], dtype=np.float64)
    assert equal_weight_mean(values) == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize(
    "invalid",
    [
        [[[0, 1]]],
        np.asarray([[[0, 1]]], dtype=np.int64),
        np.asarray([[0, 1]], dtype=np.uint8),
        np.empty((1, 0, 2), dtype=np.uint8),
        np.asarray([[[0, 2]]], dtype=np.uint8),
    ],
)
def test_binary_tensor_validation_fails_closed(invalid: object) -> None:
    with pytest.raises(InputValidationError):
        empirical_cell_marginals(invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "invalid",
    [
        np.asarray([[0.5]], dtype=np.float32),
        np.asarray([0.5], dtype=np.float64),
        np.asarray([[np.nan]], dtype=np.float64),
        np.asarray([[-0.1]], dtype=np.float64),
        np.asarray([[1.1]], dtype=np.float64),
    ],
)
def test_probability_matrix_validation_fails_closed(invalid: np.ndarray) -> None:
    with pytest.raises(InputValidationError):
        single_commit_ceiling(invalid)


def test_absolute_premium_canonicalizes_only_tiny_negative_roundoff() -> None:
    ceiling = np.asarray([0.5, 0.75], dtype=np.float64)
    union = np.asarray([0.5 - 5e-13, 0.9], dtype=np.float64)

    premium = absolute_premium(union, ceiling, tolerance=1e-12)

    assert premium[0] == 0.0
    assert premium[1] == pytest.approx(0.15)


def test_absolute_premium_rejects_scientifically_negative_value() -> None:
    union = np.asarray([0.49], dtype=np.float64)
    ceiling = np.asarray([0.50], dtype=np.float64)

    with pytest.raises(ScientificInvariantError):
        absolute_premium(union, ceiling, tolerance=1e-12)


def test_absolute_premium_requires_matching_probability_vectors() -> None:
    with pytest.raises(InputValidationError):
        absolute_premium(
            np.asarray([0.5, 0.6], dtype=np.float64),
            np.asarray([0.5], dtype=np.float64),
        )


def test_equal_weight_mean_rejects_nonfinite_or_implicit_cast() -> None:
    with pytest.raises(InputValidationError):
        equal_weight_mean(np.asarray([1.0], dtype=np.float32))
    with pytest.raises(InputValidationError):
        equal_weight_mean(np.asarray([np.inf], dtype=np.float64))

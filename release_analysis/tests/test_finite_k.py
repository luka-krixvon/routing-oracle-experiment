"""Synthetic tests for externally frozen nested finite-k prefixes."""

from __future__ import annotations

import numpy as np
import pytest

from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.coupling import product_coupling_union
from routing_oracle_audit.finite_k import (
    finite_k_cell_marginals,
    nested_prefixes,
    validate_k_grid,
    validate_permutations,
)
from routing_oracle_audit.estimands import (
    absolute_premium,
    empirical_cell_marginals,
    single_commit_ceiling,
)


def _outcomes() -> np.ndarray:
    return np.asarray(
        [
            [[1, 0, 1, 0], [1, 1, 0, 0]],
            [[0, 0, 1, 1], [1, 0, 1, 0]],
        ],
        dtype=np.uint8,
    )


def _permutations() -> np.ndarray:
    return np.asarray(
        [
            [2, 0, 3, 1],
            [1, 3, 0, 2],
        ],
        dtype=np.int64,
    )


def test_nested_prefixes_use_only_the_explicit_permutation() -> None:
    permutation = _permutations()[0]

    prefixes = nested_prefixes(permutation, (1, 2, 4))

    assert prefixes == ((2,), (2, 0), (2, 0, 3, 1))
    assert prefixes[0] == prefixes[1][:1]
    assert prefixes[1] == prefixes[2][:2]


def test_finite_k_marginals_have_declared_axes_and_expected_values() -> None:
    results = finite_k_cell_marginals(
        _outcomes(),
        _permutations(),
        (1, 2, 4),
    )

    assert results.shape == (2, 3, 2, 2)
    assert results.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(
        results[0, 0],
        np.asarray([[1.0, 0.0], [1.0, 1.0]], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        results[0, 1],
        np.asarray([[1.0, 0.5], [0.5, 1.0]], dtype=np.float64),
    )


def test_full_k_is_identical_for_every_complete_permutation() -> None:
    outcomes = _outcomes()
    results = finite_k_cell_marginals(outcomes, _permutations(), (1, 2, 4))
    expected = empirical_cell_marginals(outcomes)

    np.testing.assert_array_equal(results[0, -1], expected)
    np.testing.assert_array_equal(results[1, -1], expected)
    np.testing.assert_array_equal(results[0, -1], results[1, -1])


def test_k_one_plugin_premium_is_structurally_zero() -> None:
    results = finite_k_cell_marginals(_outcomes(), _permutations(), (1, 4))

    for replicate_index in range(results.shape[0]):
        k_one_marginals = results[replicate_index, 0]
        union = product_coupling_union(k_one_marginals)
        ceiling = single_commit_ceiling(k_one_marginals)
        np.testing.assert_array_equal(
            absolute_premium(union, ceiling),
            np.zeros(k_one_marginals.shape[1], dtype=np.float64),
        )


@pytest.mark.parametrize(
    "invalid",
    [
        [[0, 1, 2, 3]],
        np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        np.asarray([0, 1, 2, 3], dtype=np.int64),
        np.asarray([[0, 1, 1, 3]], dtype=np.int64),
        np.asarray([[0, 1, 2, 4]], dtype=np.int64),
        np.empty((0, 4), dtype=np.int64),
    ],
)
def test_permutation_validation_fails_closed(invalid: object) -> None:
    with pytest.raises(InputValidationError):
        validate_permutations(invalid, draw_count=4)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "invalid",
    [
        (),
        (0, 4),
        (1, 5),
        (1, 1, 4),
        (2, 1, 4),
        (1, 2),
        (True, 4),
    ],
)
def test_k_grid_validation_fails_closed(invalid: tuple[object, ...]) -> None:
    with pytest.raises(InputValidationError):
        validate_k_grid(invalid, draw_count=4)  # type: ignore[arg-type]


def test_finite_k_rejects_nonbinary_outcomes_before_computation() -> None:
    invalid = np.asarray([[[0, 2, 0, 1]]], dtype=np.uint8)
    with pytest.raises(InputValidationError):
        finite_k_cell_marginals(invalid, _permutations(), (1, 2, 4))

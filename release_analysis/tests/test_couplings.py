"""Synthetic tests that keep product, Fréchet, and paired couplings distinct."""

from __future__ import annotations

import numpy as np
import pytest

from routing_oracle_audit.coupling import (
    assert_product_inside_frechet,
    frechet_premium_bounds,
    frechet_union_bounds,
    paired_index_union,
    product_coupling_union,
)
from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.estimands import (
    absolute_premium,
    empirical_cell_marginals,
    single_commit_ceiling,
)


def test_product_reference_and_frechet_interval_are_separate() -> None:
    probabilities = np.asarray(
        [[0.5, 1.0], [0.5, 0.0]],
        dtype=np.float64,
    )

    product = product_coupling_union(probabilities)
    lower, upper = frechet_union_bounds(probabilities)
    premium_lower, premium_upper = frechet_premium_bounds(probabilities)

    np.testing.assert_array_equal(product, np.asarray([0.75, 1.0]))
    np.testing.assert_array_equal(lower, np.asarray([0.5, 1.0]))
    np.testing.assert_array_equal(upper, np.asarray([1.0, 1.0]))
    np.testing.assert_array_equal(premium_lower, np.asarray([0.0, 0.0]))
    np.testing.assert_array_equal(premium_upper, np.asarray([0.5, 0.0]))
    assert_product_inside_frechet(probabilities)


def test_same_marginals_can_have_different_paired_index_unions() -> None:
    complementary = np.asarray(
        [
            [[1, 1, 0, 0]],
            [[0, 0, 1, 1]],
        ],
        dtype=np.uint8,
    )
    aligned = np.asarray(
        [
            [[1, 1, 0, 0]],
            [[1, 1, 0, 0]],
        ],
        dtype=np.uint8,
    )

    complementary_marginals = empirical_cell_marginals(complementary)
    aligned_marginals = empirical_cell_marginals(aligned)
    np.testing.assert_array_equal(complementary_marginals, aligned_marginals)
    np.testing.assert_array_equal(
        product_coupling_union(complementary_marginals),
        np.asarray([0.75], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        paired_index_union(complementary),
        np.asarray([1.0], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        paired_index_union(aligned),
        np.asarray([0.5], dtype=np.float64),
    )


def test_singleton_product_union_equals_ceiling_and_has_zero_premium() -> None:
    probabilities = np.asarray([[0.0, 0.25, 1.0]], dtype=np.float64)
    product = product_coupling_union(probabilities)
    ceiling = single_commit_ceiling(probabilities)

    np.testing.assert_array_equal(product, ceiling)
    np.testing.assert_array_equal(
        absolute_premium(product, ceiling),
        np.zeros(3, dtype=np.float64),
    )


def test_adding_a_model_preserves_union_but_need_not_preserve_premium() -> None:
    two_models = np.asarray([[0.5], [0.5]], dtype=np.float64)
    with_perfect_model = np.asarray([[0.5], [0.5], [1.0]], dtype=np.float64)

    union_two = product_coupling_union(two_models)
    union_three = product_coupling_union(with_perfect_model)
    premium_two = absolute_premium(
        union_two,
        single_commit_ceiling(two_models),
    )
    premium_three = absolute_premium(
        union_three,
        single_commit_ceiling(with_perfect_model),
    )

    assert union_three[0] >= union_two[0]
    assert premium_two[0] == pytest.approx(0.25)
    assert premium_three[0] == 0.0


@pytest.mark.parametrize(
    "invalid",
    [
        np.asarray([[0.5]], dtype=np.float32),
        np.asarray([0.5], dtype=np.float64),
        np.asarray([[np.inf]], dtype=np.float64),
        np.asarray([[1.01]], dtype=np.float64),
    ],
)
def test_product_coupling_rejects_invalid_probability_inputs(
    invalid: np.ndarray,
) -> None:
    with pytest.raises(InputValidationError):
        product_coupling_union(invalid)


def test_paired_index_union_requires_binary_uint8_tensor() -> None:
    with pytest.raises(InputValidationError):
        paired_index_union(np.asarray([[[0, 1]]], dtype=np.int64))
    with pytest.raises(InputValidationError):
        paired_index_union(np.asarray([[[0, 2]]], dtype=np.uint8))


def test_product_invariant_rejects_invalid_tolerance() -> None:
    probabilities = np.asarray([[0.5]], dtype=np.float64)
    with pytest.raises(InputValidationError):
        assert_product_inside_frechet(probabilities, tolerance=-1.0)


def test_singleton_seven_of_thirty_has_exactly_zero_routing_premium() -> None:
    probabilities = np.asarray([[7.0 / 30.0]], dtype=np.float64)

    product = product_coupling_union(probabilities)
    ceiling = single_commit_ceiling(probabilities)
    premium = absolute_premium(product, ceiling)

    np.testing.assert_array_equal(product, probabilities[0])
    np.testing.assert_array_equal(ceiling, probabilities[0])
    np.testing.assert_array_equal(premium, np.asarray([0.0], dtype=np.float64))


def test_four_model_product_union_matches_integer_count_oracle() -> None:
    draw_count = 32
    success_counts = np.asarray(
        [
            [16, 8],
            [8, 24],
            [24, 4],
            [4, 16],
        ],
        dtype=np.int64,
    )
    probabilities = success_counts.astype(np.float64) / draw_count
    denominator = draw_count ** success_counts.shape[0]
    expected = np.asarray(
        [
            (
                denominator
                - int(np.prod(draw_count - success_counts[:, query]))
            )
            / denominator
            for query in range(success_counts.shape[1])
        ],
        dtype=np.float64,
    )

    observed = product_coupling_union(probabilities)

    np.testing.assert_array_equal(observed, expected)
    assert np.all(observed > np.max(probabilities, axis=0))

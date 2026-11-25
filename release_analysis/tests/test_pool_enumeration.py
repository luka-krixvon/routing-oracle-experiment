"""Synthetic tests for exact, outcome-independent model-pool construction."""

from __future__ import annotations

import pytest

from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.pool_sensitivity import (
    bitmask_from_model_indices,
    enumerate_nonempty_bitmasks,
    enumerate_nonempty_subpools,
    leave_one_group_out_pools,
    model_indices_from_bitmask,
    resolve_fixed_pool,
)


def test_eleven_models_produce_exactly_2047_unique_ordered_subpools() -> None:
    model_ids = tuple(f"model-{index}" for index in range(11))

    masks = enumerate_nonempty_bitmasks(11)
    pools = enumerate_nonempty_subpools(model_ids)

    assert len(masks) == 2047
    assert masks == tuple(range(1, 2048))
    assert len(pools) == 2047
    assert tuple(pool.bitmask for pool in pools) == masks
    assert pools[0].model_indices == (0,)
    assert pools[-1].model_indices == tuple(range(11))
    assert pools[-1].model_ids == model_ids
    assert sum(pool.size == 1 for pool in pools) == 11


def test_bitmask_round_trip_uses_model_index_as_bit_index() -> None:
    indices = (0, 2, 4)
    mask = bitmask_from_model_indices(indices, model_count=5)

    assert mask == 0b10101
    assert model_indices_from_bitmask(mask, model_count=5) == indices


@pytest.mark.parametrize(
    ("mask", "model_count"),
    [(0, 3), (-1, 3), (8, 3), (True, 3), (1, 0)],
)
def test_invalid_bitmask_fails_closed(mask: object, model_count: int) -> None:
    with pytest.raises(InputValidationError):
        model_indices_from_bitmask(mask, model_count)  # type: ignore[arg-type]


def test_index_encoding_rejects_duplicates_unsorted_and_out_of_range() -> None:
    with pytest.raises(InputValidationError):
        bitmask_from_model_indices((0, 0), 3)
    with pytest.raises(InputValidationError):
        bitmask_from_model_indices((2, 1), 3)
    with pytest.raises(InputValidationError):
        bitmask_from_model_indices((0, 3), 3)


def test_fixed_pool_requires_canonical_order_and_known_ids() -> None:
    canonical = ("a", "b", "c")
    pool = resolve_fixed_pool("fixed", canonical, ("a", "c"))

    assert pool.model_indices == (0, 2)
    assert pool.bitmask == 0b101
    assert pool.model_ids == ("a", "c")

    with pytest.raises(InputValidationError):
        resolve_fixed_pool("wrong-order", canonical, ("c", "a"))
    with pytest.raises(InputValidationError):
        resolve_fixed_pool("unknown", canonical, ("a", "d"))


def test_leave_one_group_out_requires_exact_partition() -> None:
    canonical = ("a", "b", "c", "d")
    groups = (
        ("first", ("a", "b")),
        ("second", ("c",)),
        ("third", ("d",)),
    )

    pools = leave_one_group_out_pools(canonical, groups)

    assert tuple(pool.pool_id for pool in pools) == (
        "leave_group_out__first",
        "leave_group_out__second",
        "leave_group_out__third",
    )
    assert pools[0].model_ids == ("c", "d")
    assert pools[1].model_ids == ("a", "b", "d")
    assert pools[2].model_ids == ("a", "b", "c")


def test_leave_one_group_out_rejects_overlap_omission_or_empty_result() -> None:
    canonical = ("a", "b", "c")
    with pytest.raises(InputValidationError):
        leave_one_group_out_pools(
            canonical,
            (("g1", ("a", "b")), ("g2", ("b", "c"))),
        )
    with pytest.raises(InputValidationError):
        leave_one_group_out_pools(
            canonical,
            (("g1", ("a",)), ("g2", ("b",))),
        )
    with pytest.raises(InputValidationError):
        leave_one_group_out_pools(canonical, (("all", canonical),))


def test_model_ids_must_be_unique_nonempty_ordered_values() -> None:
    with pytest.raises(InputValidationError):
        enumerate_nonempty_subpools(("a", "a"))
    with pytest.raises(InputValidationError):
        enumerate_nonempty_subpools(("a", ""))
    with pytest.raises(InputValidationError):
        enumerate_nonempty_subpools({"a", "b"})  # type: ignore[arg-type]

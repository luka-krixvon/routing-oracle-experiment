"""Deterministic model-pool construction for sensitivity analyses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .errors import InputValidationError, ScientificInvariantError


MAX_EXACT_ENUMERATION_MODELS = 20


@dataclass(frozen=True, slots=True)
class ModelPool:
    """A model pool bound to canonical indices and a nonzero bitmask."""

    pool_id: str
    bitmask: int
    model_indices: tuple[int, ...]
    model_ids: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.model_indices)


def _require_plain_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputValidationError(f"{name} must be an integer")
    return value


def _require_model_ids(model_ids: Sequence[str], *, name: str) -> tuple[str, ...]:
    if isinstance(model_ids, (str, bytes)) or not isinstance(model_ids, Sequence):
        raise InputValidationError(f"{name} must be an ordered sequence")
    normalized = tuple(model_ids)
    if not normalized:
        raise InputValidationError(f"{name} must be nonempty")
    if any(not isinstance(model_id, str) or not model_id for model_id in normalized):
        raise InputValidationError(f"every entry in {name} must be a nonempty string")
    if len(set(normalized)) != len(normalized):
        raise InputValidationError(f"{name} must contain unique model IDs")
    return normalized


def enumerate_nonempty_bitmasks(model_count: int) -> tuple[int, ...]:
    """Return every nonzero mask in ascending canonical bitmask order."""

    count = _require_plain_int(model_count, name="model_count")
    if count <= 0:
        raise InputValidationError("model_count must be positive")
    if count > MAX_EXACT_ENUMERATION_MODELS:
        raise InputValidationError(
            f"exact enumeration is capped at {MAX_EXACT_ENUMERATION_MODELS} models"
        )
    return tuple(range(1, 1 << count))


def model_indices_from_bitmask(bitmask: int, model_count: int) -> tuple[int, ...]:
    """Decode a nonzero mask using canonical model index ``m`` as bit ``m``."""

    mask = _require_plain_int(bitmask, name="bitmask")
    count = _require_plain_int(model_count, name="model_count")
    if count <= 0:
        raise InputValidationError("model_count must be positive")
    if mask <= 0 or mask >= (1 << count):
        raise InputValidationError("bitmask must select a nonempty in-range pool")
    return tuple(index for index in range(count) if mask & (1 << index))


def bitmask_from_model_indices(
    model_indices: Sequence[int],
    model_count: int,
) -> int:
    """Encode strictly increasing canonical indices as a nonzero bitmask."""

    count = _require_plain_int(model_count, name="model_count")
    if count <= 0:
        raise InputValidationError("model_count must be positive")
    if isinstance(model_indices, (str, bytes)) or not isinstance(
        model_indices, Sequence
    ):
        raise InputValidationError("model_indices must be an ordered sequence")
    indices = tuple(model_indices)
    if not indices:
        raise InputValidationError("model_indices must be nonempty")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise InputValidationError("every model index must be an integer")
    if tuple(sorted(set(indices))) != indices:
        raise InputValidationError(
            "model_indices must be unique and strictly increasing"
        )
    if indices[0] < 0 or indices[-1] >= count:
        raise InputValidationError("model index is outside the canonical pool")

    mask = 0
    for index in indices:
        mask |= 1 << index
    return mask


def subpool_from_bitmask(
    canonical_model_ids: Sequence[str],
    bitmask: int,
) -> ModelPool:
    """Construct one immutable subpool from a canonical bitmask."""

    canonical = _require_model_ids(canonical_model_ids, name="canonical_model_ids")
    indices = model_indices_from_bitmask(bitmask, len(canonical))
    width = len(canonical)
    return ModelPool(
        pool_id=f"bitmask_{bitmask:0{width}b}",
        bitmask=bitmask,
        model_indices=indices,
        model_ids=tuple(canonical[index] for index in indices),
    )


def enumerate_nonempty_subpools(
    canonical_model_ids: Sequence[str],
) -> tuple[ModelPool, ...]:
    """Enumerate all nonempty subpools in ascending nonzero bitmask order."""

    canonical = _require_model_ids(canonical_model_ids, name="canonical_model_ids")
    masks = enumerate_nonempty_bitmasks(len(canonical))
    pools = tuple(subpool_from_bitmask(canonical, mask) for mask in masks)
    expected_count = (1 << len(canonical)) - 1
    if len(pools) != expected_count or len({pool.bitmask for pool in pools}) != expected_count:
        raise ScientificInvariantError("nonempty subpool enumeration is incomplete")
    return pools


def resolve_fixed_pool(
    pool_id: str,
    canonical_model_ids: Sequence[str],
    selected_model_ids: Sequence[str],
) -> ModelPool:
    """Resolve an explicitly listed fixed pool without outcome-based selection."""

    if not isinstance(pool_id, str) or not pool_id:
        raise InputValidationError("pool_id must be a nonempty string")
    canonical = _require_model_ids(canonical_model_ids, name="canonical_model_ids")
    selected = _require_model_ids(selected_model_ids, name="selected_model_ids")
    index_by_id = {model_id: index for index, model_id in enumerate(canonical)}
    if any(model_id not in index_by_id for model_id in selected):
        raise InputValidationError("selected_model_ids contains an undeclared model")
    indices = tuple(index_by_id[model_id] for model_id in selected)
    if tuple(sorted(indices)) != indices:
        raise InputValidationError(
            "selected_model_ids must follow canonical model order"
        )
    return ModelPool(
        pool_id=pool_id,
        bitmask=bitmask_from_model_indices(indices, len(canonical)),
        model_indices=indices,
        model_ids=selected,
    )


def leave_one_group_out_pools(
    canonical_model_ids: Sequence[str],
    declared_groups: Sequence[tuple[str, Sequence[str]]],
) -> tuple[ModelPool, ...]:
    """Build fixed leave-one-declared-group-out pools in supplied group order.

    The declared groups must form an exact partition of the canonical pool.
    This validation prevents accidental overlap, omission, or outcome-driven
    reassignment during the sensitivity analysis.
    """

    canonical = _require_model_ids(canonical_model_ids, name="canonical_model_ids")
    if isinstance(declared_groups, (str, bytes)) or not isinstance(
        declared_groups, Sequence
    ):
        raise InputValidationError("declared_groups must be an ordered sequence")
    if not declared_groups:
        raise InputValidationError("declared_groups must be nonempty")

    group_ids: list[str] = []
    members_by_group: list[tuple[str, ...]] = []
    all_members: list[str] = []
    for entry in declared_groups:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise InputValidationError(
                "every declared group must be a (group_id, model_ids) tuple"
            )
        group_id, member_ids = entry
        if not isinstance(group_id, str) or not group_id:
            raise InputValidationError("every group_id must be a nonempty string")
        members = _require_model_ids(member_ids, name=f"group {group_id} model_ids")
        group_ids.append(group_id)
        members_by_group.append(members)
        all_members.extend(members)

    if len(set(group_ids)) != len(group_ids):
        raise InputValidationError("group IDs must be unique")
    if len(all_members) != len(set(all_members)):
        raise InputValidationError("declared groups must not overlap")
    if set(all_members) != set(canonical):
        raise InputValidationError(
            "declared groups must exactly partition canonical_model_ids"
        )

    result: list[ModelPool] = []
    for group_id, omitted_members in zip(group_ids, members_by_group, strict=True):
        omitted = set(omitted_members)
        retained = tuple(model_id for model_id in canonical if model_id not in omitted)
        if not retained:
            raise InputValidationError(
                "leave-one-group-out would produce an empty model pool"
            )
        result.append(
            resolve_fixed_pool(
                f"leave_group_out__{group_id}",
                canonical,
                retained,
            )
        )
    return tuple(result)

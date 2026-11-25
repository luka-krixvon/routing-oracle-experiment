"""Hard gate for router-derived quantities in release contract v1.

The release deliberately contains no route trainer and no policy evaluator.
Adding either would change the scientific contract rather than activate an
optional code path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ContractValidationError, ScientificInvariantError


DEFAULT_FORBIDDEN_POLICY_FIELDS = frozenset(
    {
        "q",
        "router_accuracy",
        "router_gap",
        "gap_share",
        "policy_gap_ratio",
        "evaluation_reuse_policy_metric",
    }
)

# Reject disallowed aliases sharing the guarded field-name stem without
# enumerating historical full identifiers in the reviewed source.
FORBIDDEN_POLICY_FIELD_STEMS = ("recover",)


def require_named_policy_unavailable(contract: Mapping[str, Any]) -> frozenset[str]:
    """Validate the v1 policy gate and return its forbidden result keys."""

    policy = contract.get("named_policy")
    if not isinstance(policy, Mapping):
        raise ContractValidationError(
            "NAMED_POLICY_CONTRACT_MISSING",
            "The contract must contain a named_policy object.",
        )
    if policy.get("enabled") is not False or policy.get("status") != "UNAVAILABLE":
        raise ContractValidationError(
            "NAMED_POLICY_REQUIRES_NEW_CONTRACT",
            "Release v1 cannot activate an empirical named policy.",
        )
    if policy.get("activation_requires_new_contract") is not True:
        raise ContractValidationError(
            "NAMED_POLICY_GATE_WEAKENED",
            "Policy activation must require a separately reviewed contract.",
        )
    declared = policy.get("forbidden_output_fields")
    if (
        isinstance(declared, (str, bytes))
        or not isinstance(declared, Sequence)
        or any(not isinstance(key, str) or not key for key in declared)
    ):
        raise ContractValidationError(
            "NAMED_POLICY_FORBIDDEN_FIELDS_INVALID",
            "forbidden_output_fields must be an ordered sequence of keys.",
        )
    forbidden = frozenset(declared)
    if not DEFAULT_FORBIDDEN_POLICY_FIELDS.issubset(forbidden):
        raise ContractValidationError(
            "NAMED_POLICY_FORBIDDEN_FIELDS_INCOMPLETE",
            "The contract omits a required router-derived forbidden field.",
        )
    return forbidden


def assert_no_named_policy_outputs(
    value: Any,
    forbidden_fields: frozenset[str] = DEFAULT_FORBIDDEN_POLICY_FIELDS,
) -> None:
    """Recursively reject router-derived keys from a result payload."""

    if isinstance(value, Mapping):
        overlap = forbidden_fields.intersection(value.keys())
        stem_matches = {
            key
            for key in value
            if isinstance(key, str)
            and any(stem in key.casefold() for stem in FORBIDDEN_POLICY_FIELD_STEMS)
        }
        if overlap or stem_matches:
            key = sorted({str(item) for item in overlap.union(stem_matches)})[0]
            raise ScientificInvariantError(
                "NAMED_POLICY_OUTPUT_FORBIDDEN",
                f"A disabled named-policy field was emitted: {key}.",
            )
        for child in value.values():
            assert_no_named_policy_outputs(child, forbidden_fields)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for child in value:
            assert_no_named_policy_outputs(child, forbidden_fields)

"""The v1 release must not emit or evaluate a named policy."""

from __future__ import annotations

import pytest

from routing_oracle_audit.errors import ContractValidationError, ScientificInvariantError
from routing_oracle_audit.named_policy import (
    assert_no_named_policy_outputs,
    require_named_policy_unavailable,
)


def _policy_contract() -> dict[str, object]:
    return {
        "named_policy": {
            "enabled": False,
            "status": "UNAVAILABLE",
            "reason": "no_valid_policy",
            "forbidden_output_fields": [
                "q",
                "router_accuracy",
                "router_gap",
                "gap_share",
                "policy_gap_ratio",
                "evaluation_reuse_policy_metric",
            ],
            "activation_requires_new_contract": True,
        }
    }


def test_disabled_policy_gate_returns_complete_forbidden_set() -> None:
    forbidden = require_named_policy_unavailable(_policy_contract())
    assert "q" in forbidden
    assert "evaluation_reuse_policy_metric" in forbidden


def test_policy_activation_is_not_an_optional_switch() -> None:
    contract = _policy_contract()
    contract["named_policy"]["enabled"] = True  # type: ignore[index]
    with pytest.raises(ContractValidationError) as caught:
        require_named_policy_unavailable(contract)
    assert caught.value.error_code == "NAMED_POLICY_REQUIRES_NEW_CONTRACT"


def test_router_derived_key_is_rejected_at_any_depth() -> None:
    with pytest.raises(ScientificInvariantError) as caught:
        assert_no_named_policy_outputs({"benchmarks": [{"gap_share": 0.5}]})
    assert caught.value.error_code == "NAMED_POLICY_OUTPUT_FORBIDDEN"


def test_recovery_style_policy_alias_is_rejected_without_an_exact_alias_list() -> None:
    with pytest.raises(ScientificInvariantError) as caught:
        assert_no_named_policy_outputs({"benchmarks": [{"recovery_metric": 0.5}]})
    assert caught.value.error_code == "NAMED_POLICY_OUTPUT_FORBIDDEN"


def test_plain_text_containing_q_is_not_mistaken_for_a_result_key() -> None:
    assert_no_named_policy_outputs({"interpretation": "q is unavailable"})

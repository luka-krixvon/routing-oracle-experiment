from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from routing_oracle_audit.authorization_types import VerifiedRunAuthorization
from routing_oracle_audit.contract import (
    assert_run_authorized,
    load_contract,
    load_strict_json,
    validate_contract,
)
from routing_oracle_audit.errors import (
    ContractValidationError,
    ScientificInvariantError,
)


RELEASE_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = RELEASE_ROOT / "configs" / "analysis_contract_v1.json"
SCHEMA_PATH = RELEASE_ROOT / "schemas" / "analysis_contract_v1.schema.json"


def test_review_pending_contract_validates_but_cannot_run() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA_PATH)
    assert contract["status"] == "CANDIDATE_SPECIFICATION"

    with pytest.raises(ContractValidationError) as captured:
        assert_run_authorized(contract, None)

    assert captured.value.error_code == "EXTERNAL_REVIEW_AUTHORIZATION_REQUIRED"


def test_authorized_gate_requires_all_three_bindings() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA_PATH)
    forged = VerifiedRunAuthorization(
        authorization_id="forged-authorization",
        authorization_sha256="0" * 64,
        contract_id=str(contract["contract_id"]),
        contract_sha256="1" * 64,
        source_manifest_id="forged-source-manifest",
        source_manifest_sha256="2" * 64,
        input_manifest_id="forged-input-manifest",
        input_manifest_sha256="3" * 64,
        review_snapshot_id="forged-review-snapshot",
        review_snapshot_sha256="4" * 64,
        external_review_report_sha256="5" * 64,
        verdict="READY_FOR_VM",
        contract_payload=b"{}\n",
        source_manifest_payload=b"{}\n",
        input_manifest_payload=b"{}\n",
        _verification_seal=object(),
    )

    assert forged.was_verified_in_process is False
    with pytest.raises(ContractValidationError) as captured:
        assert_run_authorized(contract, forged)
    assert captured.value.error_code == "EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH"

    unexpected_status = deepcopy(contract)
    unexpected_status["status"] = "VM_APPROVED"
    with pytest.raises(ContractValidationError) as captured:
        assert_run_authorized(unexpected_status, forged)
    assert captured.value.error_code == "CONTRACT_STATUS_INVALID"


def test_schema_failure_has_stable_error_code() -> None:
    contract = deepcopy(load_contract(CONTRACT_PATH, SCHEMA_PATH))
    schema = load_strict_json(SCHEMA_PATH)
    del contract["contract_id"]

    with pytest.raises(ContractValidationError) as captured:
        validate_contract(contract, schema)

    assert captured.value.error_code == "CONTRACT_SCHEMA_INVALID"


def test_permutation_payload_is_cryptographically_bound() -> None:
    contract = deepcopy(load_contract(CONTRACT_PATH, SCHEMA_PATH))
    schema = load_strict_json(SCHEMA_PATH)
    contract["finite_k"]["permutations"]["gsm8k"][0][0:2] = [8, 9]

    with pytest.raises(ContractValidationError) as captured:
        validate_contract(contract, schema)

    assert captured.value.error_code == "CONTRACT_PERMUTATION_HASH_MISMATCH"


def test_single_argument_error_uses_subclass_default_code() -> None:
    error = ScientificInvariantError("A deterministic invariant failed.")
    assert error.error_code == "SCIENTIFIC_INVARIANT_ERROR"


def test_error_string_redacts_absolute_paths() -> None:
    error = ContractValidationError(
        "TEST_PATH_PRIVACY",
        "Could not read /Users/example/private/contract.json during validation.",
    )
    rendered = str(error)
    assert "/Users/" not in rendered
    assert "<absolute-path>" in rendered

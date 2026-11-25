from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from routing_oracle_audit.canonical import canonical_json_bytes, sha256_bytes
from routing_oracle_audit.contract import assert_run_authorized, load_contract
from routing_oracle_audit.errors import ContractValidationError
from routing_oracle_audit.review import (
    build_review_authorization,
    build_review_snapshot,
    canonical_review_snapshot_bytes,
    verify_review_authorization,
)


RELEASE_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = RELEASE_ROOT / "configs" / "analysis_contract_v1.json"
CONTRACT_SCHEMA_PATH = RELEASE_ROOT / "schemas" / "analysis_contract_v1.schema.json"
SNAPSHOT_SCHEMA_PATH = RELEASE_ROOT / "schemas" / "review_snapshot_v1.schema.json"
AUTHORIZATION_SCHEMA_PATH = (
    RELEASE_ROOT / "schemas" / "review_authorization_v1.schema.json"
)


def _write(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def _valid_chain(tmp_path: Path) -> dict[str, Any]:
    contract = load_contract(CONTRACT_PATH, CONTRACT_SCHEMA_PATH)
    contract_bytes = CONTRACT_PATH.read_bytes()
    contract_path = _write(tmp_path / "contract.json", contract_bytes)

    source_manifest = {
        "schema_version": "routing-oracle.source-manifest.v1",
        "manifest_id": contract["source_manifest"]["manifest_id"],
        "entries": [
            {
                "logical_path": "src/example.py",
                "role": "source",
                "sha256": "1" * 64,
                "size_bytes": 1,
            }
        ],
    }
    source_bytes = canonical_json_bytes(source_manifest)
    source_path = _write(tmp_path / "source-manifest.json", source_bytes)

    input_manifest = {
        "schema_version": "routing-oracle.frozen-input-manifest.v1",
        "manifest_id": contract["input_manifest"]["manifest_id"],
        "status": "FROZEN",
        "benchmarks": [],
    }
    input_bytes = canonical_json_bytes(input_manifest)
    input_path = _write(tmp_path / "input-manifest.json", input_bytes)

    snapshot = build_review_snapshot(
        snapshot_id="static-review-v1",
        contract_id=str(contract["contract_id"]),
        contract_logical_path="configs/analysis_contract_v1.json",
        contract_bytes=contract_bytes,
        source_manifest_id=str(source_manifest["manifest_id"]),
        source_manifest_logical_path=str(
            contract["source_manifest"]["logical_path"]
        ),
        source_manifest_bytes=source_bytes,
        input_manifest_id=str(input_manifest["manifest_id"]),
        input_manifest_logical_path=str(contract["input_manifest"]["logical_path"]),
    )
    snapshot_bytes = canonical_review_snapshot_bytes(snapshot)
    snapshot_path = _write(tmp_path / "review-snapshot.json", snapshot_bytes)

    snapshot_sha256 = sha256_bytes(snapshot_bytes)
    report_bytes = (
        "No unresolved P0 or P1 findings.\n"
        f"REVIEW_SNAPSHOT_ID: {snapshot['snapshot_id']}\n"
        f"REVIEW_SNAPSHOT_SHA256: {snapshot_sha256}\n"
        "FINAL_VERDICT: READY_FOR_VM\n"
    ).encode("utf-8")
    report_path = _write(tmp_path / "external-review.md", report_bytes)
    authorization = build_review_authorization(
        authorization_id="formal-vm-authorization-v1",
        review_snapshot=snapshot,
        review_snapshot_bytes=snapshot_bytes,
        external_review_report_bytes=report_bytes,
        input_manifest_id=str(input_manifest["manifest_id"]),
        input_manifest_logical_path=str(contract["input_manifest"]["logical_path"]),
        input_manifest_bytes=input_bytes,
    )
    authorization_bytes = canonical_json_bytes(authorization)
    authorization_path = _write(
        tmp_path / "review-authorization.json", authorization_bytes
    )

    return {
        "contract": contract,
        "contract_path": contract_path,
        "source_manifest_path": source_path,
        "input_manifest_path": input_path,
        "review_snapshot_path": snapshot_path,
        "review_snapshot": snapshot,
        "review_snapshot_bytes": snapshot_bytes,
        "external_review_report_path": report_path,
        "authorization_path": authorization_path,
        "authorization": authorization,
        "expected_authorization_sha256": sha256_bytes(authorization_bytes),
    }


def _verify(chain: dict[str, Any]):
    return verify_review_authorization(
        contract_path=chain["contract_path"],
        contract_logical_path="configs/analysis_contract_v1.json",
        source_manifest_path=chain["source_manifest_path"],
        source_manifest_logical_path="release/source_manifest_v1.json",
        input_manifest_path=chain["input_manifest_path"],
        input_manifest_logical_path="artifacts/frozen_inputs/input_manifest.json",
        review_snapshot_path=chain["review_snapshot_path"],
        review_snapshot_schema_path=SNAPSHOT_SCHEMA_PATH,
        external_review_report_path=chain["external_review_report_path"],
        authorization_path=chain["authorization_path"],
        authorization_schema_path=AUTHORIZATION_SCHEMA_PATH,
        expected_authorization_sha256=chain["expected_authorization_sha256"],
    )


def test_complete_review_chain_authorizes_exact_contract_and_inputs(tmp_path) -> None:
    chain = _valid_chain(tmp_path)
    verified = _verify(chain)

    assert verified.was_verified_in_process is True
    assert verified.input_manifest_payload == chain["input_manifest_path"].read_bytes()
    assert_run_authorized(chain["contract"], verified)


@pytest.mark.parametrize(
    ("path_key", "expected_error_code"),
    [
        ("contract_path", "REVIEW_SNAPSHOT_CONTRACT_MISMATCH"),
        ("source_manifest_path", "REVIEW_SNAPSHOT_SOURCE_MISMATCH"),
        ("input_manifest_path", "REVIEW_AUTHORIZATION_INPUT_MISMATCH"),
        ("review_snapshot_path", "REVIEW_AUTHORIZATION_SNAPSHOT_MISMATCH"),
        ("external_review_report_path", "REVIEW_REPORT_HASH_MISMATCH"),
        ("authorization_path", "REVIEW_AUTHORIZATION_HASH_MISMATCH"),
    ],
)
def test_every_bound_artifact_detects_post_authorization_tampering(
    tmp_path, path_key: str, expected_error_code: str
) -> None:
    chain = _valid_chain(tmp_path)
    path = chain[path_key]
    path.write_bytes(path.read_bytes() + b" \n")

    with pytest.raises(ContractValidationError) as captured:
        _verify(chain)

    assert captured.value.error_code == expected_error_code


def test_review_chain_rejects_caller_supplied_logical_path_alias(tmp_path) -> None:
    chain = _valid_chain(tmp_path)

    with pytest.raises(ContractValidationError) as captured:
        verify_review_authorization(
            contract_path=chain["contract_path"],
            contract_logical_path="configs/alias.json",
            source_manifest_path=chain["source_manifest_path"],
            source_manifest_logical_path="release/source_manifest_v1.json",
            input_manifest_path=chain["input_manifest_path"],
            input_manifest_logical_path="artifacts/frozen_inputs/input_manifest.json",
            review_snapshot_path=chain["review_snapshot_path"],
            review_snapshot_schema_path=SNAPSHOT_SCHEMA_PATH,
            external_review_report_path=chain["external_review_report_path"],
            authorization_path=chain["authorization_path"],
            authorization_schema_path=AUTHORIZATION_SCHEMA_PATH,
            expected_authorization_sha256=chain["expected_authorization_sha256"],
        )

    assert captured.value.error_code == "REVIEW_SNAPSHOT_CONTRACT_MISMATCH"


def test_ready_verdict_must_be_the_last_nonempty_report_line(tmp_path) -> None:
    chain = _valid_chain(tmp_path)
    report = chain["external_review_report_path"].read_bytes() + b"P1 unresolved.\n"

    with pytest.raises(ContractValidationError) as captured:
        build_review_authorization(
            authorization_id="rejected-authorization-v1",
            review_snapshot={
                **build_review_snapshot(
                    snapshot_id="static-review-v1",
                    contract_id=str(chain["contract"]["contract_id"]),
                    contract_logical_path="configs/analysis_contract_v1.json",
                    contract_bytes=chain["contract_path"].read_bytes(),
                    source_manifest_id=str(
                        chain["contract"]["source_manifest"]["manifest_id"]
                    ),
                    source_manifest_logical_path="release/source_manifest_v1.json",
                    source_manifest_bytes=chain["source_manifest_path"].read_bytes(),
                    input_manifest_id=str(
                        chain["contract"]["input_manifest"]["manifest_id"]
                    ),
                    input_manifest_logical_path=(
                        "artifacts/frozen_inputs/input_manifest.json"
                    ),
                )
            },
            review_snapshot_bytes=chain["review_snapshot_path"].read_bytes(),
            external_review_report_bytes=report,
            input_manifest_id=str(
                chain["contract"]["input_manifest"]["manifest_id"]
            ),
            input_manifest_logical_path="artifacts/frozen_inputs/input_manifest.json",
            input_manifest_bytes=chain["input_manifest_path"].read_bytes(),
        )

    assert captured.value.error_code == "REVIEW_REPORT_VERDICT_MISSING"


@pytest.mark.parametrize("stale_binding", ["snapshot_id", "snapshot_sha256"])
def test_ready_report_cannot_be_replayed_for_another_snapshot(
    tmp_path, stale_binding: str
) -> None:
    chain = _valid_chain(tmp_path)
    report_text = chain["external_review_report_path"].read_text(encoding="utf-8")
    if stale_binding == "snapshot_id":
        report_text = report_text.replace(
            "REVIEW_SNAPSHOT_ID: static-review-v1",
            "REVIEW_SNAPSHOT_ID: static-review-v0",
        )
    else:
        report_text = report_text.replace(
            f"REVIEW_SNAPSHOT_SHA256: {sha256_bytes(chain['review_snapshot_bytes'])}",
            f"REVIEW_SNAPSHOT_SHA256: {'0' * 64}",
        )
    stale_report = report_text.encode("utf-8")
    chain["external_review_report_path"].write_bytes(stale_report)
    authorization = dict(chain["authorization"])
    authorization["external_review_report_sha256"] = sha256_bytes(stale_report)
    authorization_bytes = canonical_json_bytes(authorization)
    chain["authorization_path"].write_bytes(authorization_bytes)
    chain["expected_authorization_sha256"] = sha256_bytes(authorization_bytes)

    with pytest.raises(ContractValidationError) as captured:
        _verify(chain)

    assert captured.value.error_code == "REVIEW_REPORT_SNAPSHOT_BINDING_MISMATCH"


def test_review_snapshot_rejects_duplicate_json_keys(tmp_path) -> None:
    chain = _valid_chain(tmp_path)
    chain["review_snapshot_path"].write_bytes(
        b'{"schema_version":"routing-oracle.review-snapshot.v1",'
        b'"schema_version":"routing-oracle.review-snapshot.v1"}\n'
    )

    with pytest.raises(ContractValidationError) as captured:
        _verify(chain)

    assert captured.value.error_code == "REVIEW_SNAPSHOT_JSON_INVALID"


def test_genuine_seal_cannot_be_reused_with_replaced_hash_or_contract(tmp_path) -> None:
    chain = _valid_chain(tmp_path)
    verified = _verify(chain)
    replaced_hash = replace(verified, contract_sha256="0" * 64)

    with pytest.raises(ContractValidationError) as captured:
        assert_run_authorized(chain["contract"], replaced_hash)
    assert captured.value.error_code == "EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH"

    same_id_modified_contract = dict(chain["contract"])
    same_id_modified_contract["status"] = "CANDIDATE_SPECIFICATION"
    same_id_modified_contract["study_design"] = {
        **same_id_modified_contract["study_design"],
        "cross_benchmark_aggregation": "silently_modified",
    }
    with pytest.raises(ContractValidationError) as captured:
        assert_run_authorized(same_id_modified_contract, verified)
    assert captured.value.error_code == "EXTERNAL_REVIEW_AUTHORIZATION_MISMATCH"

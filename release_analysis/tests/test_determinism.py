from __future__ import annotations

import hashlib
import json
import os
import zipfile

import pytest

from routing_oracle_audit.packaging import PackagingError, build_anonymous_zip
from routing_oracle_audit.receipts import (
    ReceiptError,
    build_analysis_receipt,
    build_source_manifest,
    stable_json_bytes,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _policy() -> dict[str, object]:
    return {
        "schema_version": "routing-oracle.release-policy.v1",
        "policy_id": "test-policy-v1",
        "forbidden_literals": [],
        "forbidden_path_components": [],
        "forbidden_path_fragments": [],
        "private_review_markers": [],
    }


def _allowlist(entries: list[dict[str, str]]) -> dict[str, object]:
    return {
        "schema_version": "routing-oracle.anonymous-allowlist.v1",
        "bundle_id": "test-bundle-v1",
        "status": "FROZEN",
        "entries": entries,
    }


def test_canonical_receipt_is_independent_of_mapping_and_result_order() -> None:
    digest_a = "a" * 64
    digest_b = "b" * 64
    digest_c = "c" * 64
    digest_d = "d" * 64
    digest_e = "e" * 64
    common = {
        "receipt_id": "receipt-v1",
        "analysis_id": "analysis-v1",
        "contract": {
            "contract_id": "contract-v1",
            "logical_path": "configs/contract.json",
            "sha256": digest_a,
        },
        "input_manifest": {
            "manifest_id": "inputs-v1",
            "logical_path": "inputs/manifest.json",
            "sha256": digest_b,
        },
        "source_manifest": {
            "manifest_id": "sources-v1",
            "logical_path": "source/manifest.json",
            "sha256": digest_c,
        },
    }
    first = build_analysis_receipt(
        **common,
        scientific_results=[
            {
                "result_id": "z-result",
                "logical_path": "results/z.json",
                "sha256": digest_d,
            },
            {
                "sha256": digest_e,
                "logical_path": "results/a.json",
                "result_id": "a-result",
            },
        ],
        deterministic_parameters={"draw_ids": [3, 1, 2], "mode": "fixed"},
    )
    second = build_analysis_receipt(
        **common,
        scientific_results=[
            {
                "result_id": "a-result",
                "logical_path": "results/a.json",
                "sha256": digest_e,
            },
            {
                "logical_path": "results/z.json",
                "sha256": digest_d,
                "result_id": "z-result",
            },
        ],
        deterministic_parameters={"mode": "fixed", "draw_ids": [3, 1, 2]},
    )

    assert stable_json_bytes(first) == stable_json_bytes(second)
    assert "receipt_sha256" not in first
    assert not {
        "hostname",
        "timestamp",
        "cwd",
        "environment",
    }.intersection(first)


@pytest.mark.parametrize("volatile_key", ["hostname", "timestamp", "cwd", "environment"])
def test_receipt_rejects_volatile_nested_keys(volatile_key: str) -> None:
    with pytest.raises(ReceiptError, match="volatile"):
        build_analysis_receipt(
            receipt_id="receipt-v1",
            analysis_id="analysis-v1",
            contract={
                "contract_id": "contract-v1",
                "logical_path": "contract.json",
                "sha256": "a" * 64,
            },
            input_manifest={
                "manifest_id": "inputs-v1",
                "logical_path": "inputs.json",
                "sha256": "b" * 64,
            },
            source_manifest={
                "manifest_id": "sources-v1",
                "logical_path": "sources.json",
                "sha256": "c" * 64,
            },
            scientific_results=[
                {
                    "result_id": "result-v1",
                    "logical_path": "result.json",
                    "sha256": "d" * 64,
                }
            ],
            deterministic_parameters={"nested": {volatile_key: "machine-specific"}},
        )


def test_receipt_rejects_identity_bearing_string_values() -> None:
    private_path = "/" + "Users" + "/person/run.json"
    with pytest.raises(ReceiptError, match="identifying string"):
        build_analysis_receipt(
            receipt_id="receipt-v1",
            analysis_id="analysis-v1",
            contract={
                "contract_id": "contract-v1",
                "logical_path": "contract.json",
                "sha256": "a" * 64,
            },
            input_manifest={
                "manifest_id": "inputs-v1",
                "logical_path": "inputs.json",
                "sha256": "b" * 64,
            },
            source_manifest={
                "manifest_id": "sources-v1",
                "logical_path": "sources.json",
                "sha256": "c" * 64,
            },
            scientific_results=[
                {
                    "result_id": "result-v1",
                    "logical_path": "result.json",
                    "sha256": "d" * 64,
                }
            ],
            deterministic_parameters={"note": private_path},
        )


def test_source_manifest_is_sorted_and_does_not_self_hash(tmp_path) -> None:
    (tmp_path / "z.py").write_text("z = 1\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    manifest = build_source_manifest(
        root=tmp_path,
        manifest_id="sources-v1",
        logical_paths=["z.py", "a.py"],
        manifest_logical_path="source-manifest.json",
    )
    assert [entry["logical_path"] for entry in manifest["entries"]] == ["a.py", "z.py"]
    assert "sha256" not in manifest
    assert "manifest_sha256" not in manifest


def test_zip_bytes_ignore_source_mtime_and_mode_for_frozen_allowlist(tmp_path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    a_data = b"alpha\n"
    z_data = json.dumps({"z": 1}, sort_keys=True).encode("utf-8") + b"\n"
    (root / "a.txt").write_bytes(a_data)
    (root / "z.json").write_bytes(z_data)
    entries = [
        {"logical_path": "a.txt", "decoder": "utf8_text_v1", "sha256": _sha(a_data)},
        {"logical_path": "z.json", "decoder": "json_utf8_v1", "sha256": _sha(z_data)},
    ]
    first_path = tmp_path / "first.zip"
    second_path = tmp_path / "second.zip"
    build_anonymous_zip(
        source_root=root,
        output_path=first_path,
        allowlist=_allowlist(entries),
        policy=_policy(),
    )

    os.chmod(root / "a.txt", 0o600)
    os.chmod(root / "z.json", 0o755)
    os.utime(root / "a.txt", (1234, 1234))
    os.utime(root / "z.json", (9876, 9876))
    build_anonymous_zip(
        source_root=root,
        output_path=second_path,
        allowlist=_allowlist(entries),
        policy=_policy(),
    )

    assert first_path.read_bytes() == second_path.read_bytes()
    with zipfile.ZipFile(first_path) as archive:
        assert archive.namelist() == sorted(archive.namelist())
        assert archive.namelist() == ["a.txt", "anonymous_bundle_manifest.json", "z.json"]
        for info in archive.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert (info.external_attr >> 16) & 0o777 == 0o644
            assert info.compress_type == zipfile.ZIP_STORED


def test_anonymous_allowlist_rejects_noncanonical_entry_order(tmp_path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    a_data = b"alpha\n"
    z_data = b"zeta\n"
    (root / "a.txt").write_bytes(a_data)
    (root / "z.txt").write_bytes(z_data)
    reversed_entries = [
        {"logical_path": "z.txt", "decoder": "utf8_text_v1", "sha256": _sha(z_data)},
        {"logical_path": "a.txt", "decoder": "utf8_text_v1", "sha256": _sha(a_data)},
    ]

    with pytest.raises(PackagingError, match="lexicographically ordered"):
        build_anonymous_zip(
            source_root=root,
            output_path=tmp_path / "bundle.zip",
            allowlist=_allowlist(reversed_entries),
            policy=_policy(),
        )

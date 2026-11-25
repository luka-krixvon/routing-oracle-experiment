from __future__ import annotations

from pathlib import Path

import pytest

from routing_oracle_audit.errors import InputValidationError, ScientificInvariantError
from routing_oracle_audit.verification import (
    _exact_result_files,
    _strict_jsonl,
    _strict_object,
    compare_analysis_outputs,
)


def test_exact_result_set_rejects_missing_extra_and_symlink_files(tmp_path: Path) -> None:
    expected = ("a.json", "nested/b.jsonl")
    (tmp_path / "nested").mkdir()
    (tmp_path / "a.json").write_bytes(b"{}\n")
    (tmp_path / "nested" / "b.jsonl").write_bytes(b"{}\n")
    assert set(_exact_result_files(tmp_path, expected)) == set(expected)

    (tmp_path / "extra.txt").write_bytes(b"extra\n")
    with pytest.raises(ScientificInvariantError) as captured:
        _exact_result_files(tmp_path, expected)
    assert captured.value.error_code == "RESULT_OUTPUT_SET_MISMATCH"

    (tmp_path / "extra.txt").unlink()
    (tmp_path / "unexpected").mkdir()
    with pytest.raises(ScientificInvariantError) as captured:
        _exact_result_files(tmp_path, expected)
    assert captured.value.error_code == "RESULT_OUTPUT_SET_MISMATCH"
    (tmp_path / "unexpected").rmdir()

    (tmp_path / "nested" / "b.jsonl").unlink()
    (tmp_path / "nested" / "b.jsonl").symlink_to(tmp_path / "a.json")
    with pytest.raises(ScientificInvariantError) as captured:
        _exact_result_files(tmp_path, expected)
    assert captured.value.error_code == "RESULT_OUTPUT_SET_MISMATCH"


def test_output_json_requires_strict_unique_keys_and_canonical_bytes() -> None:
    with pytest.raises(ScientificInvariantError) as captured:
        _strict_object(b'{"x":1,"x":2}\n', code="TEST_JSON_INVALID")
    assert captured.value.error_code == "TEST_JSON_INVALID"

    with pytest.raises(ScientificInvariantError) as captured:
        _strict_object(b'{"x": 1}\n', code="TEST_JSON_INVALID")
    assert captured.value.error_code == "OUTPUT_JSON_NOT_CANONICAL"


def test_output_jsonl_requires_canonical_rows_and_terminal_lf() -> None:
    with pytest.raises(ScientificInvariantError) as captured:
        _strict_jsonl(b'{"x":1}', code="TEST_JSONL_INVALID")
    assert captured.value.error_code == "TEST_JSONL_INVALID"

    with pytest.raises(ScientificInvariantError) as captured:
        _strict_jsonl(b'{"x":1,"x":2}\n', code="TEST_JSONL_INVALID")
    assert captured.value.error_code == "TEST_JSONL_INVALID"


def test_output_comparison_requires_two_distinct_directories(tmp_path: Path) -> None:
    with pytest.raises(InputValidationError) as captured:
        compare_analysis_outputs(
            release_root=tmp_path,
            first_output_logical_path="results/run-a",
            second_output_logical_path="results/run-a",
            review_snapshot_path=tmp_path / "snapshot.json",
            external_review_report_path=tmp_path / "report.md",
            authorization_path=tmp_path / "authorization.json",
            expected_authorization_sha256="0" * 64,
        )
    assert captured.value.error_code == "OUTPUT_COMPARISON_PATHS_IDENTICAL"


def test_output_comparison_fails_on_any_byte_hash_difference(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_verify(*, release_root: Path, output_logical_path: str, **kwargs):
        digest = "a" * 64 if output_logical_path.endswith("run-a") else "b" * 64
        return {
            "schema_version": "routing-oracle.output-verification.v1",
            "status": "VERIFIED",
            "file_sha256": {"scientific_results.json": digest},
        }

    monkeypatch.setattr(
        "routing_oracle_audit.verification.verify_analysis_output", fake_verify
    )
    with pytest.raises(ScientificInvariantError) as captured:
        compare_analysis_outputs(
            release_root=tmp_path,
            first_output_logical_path="results/run-a",
            second_output_logical_path="results/run-b",
            review_snapshot_path=tmp_path / "snapshot.json",
            external_review_report_path=tmp_path / "report.md",
            authorization_path=tmp_path / "authorization.json",
            expected_authorization_sha256="0" * 64,
        )
    assert captured.value.error_code == "OUTPUT_BYTE_COMPARISON_FAILED"

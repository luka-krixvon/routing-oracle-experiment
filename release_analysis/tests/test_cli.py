from __future__ import annotations

import json
from pathlib import Path

import pytest

import routing_oracle_audit.cli as cli
from routing_oracle_audit.errors import InputValidationError


def test_static_review_gate_requires_future_input_location_to_be_empty(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "artifacts" / "frozen_inputs" / "input_manifest.json"
    cli._assert_static_review_precedes_inputs(input_path)

    input_path.parent.mkdir(parents=True)
    input_path.write_bytes(b"{}\n")
    with pytest.raises(InputValidationError) as captured:
        cli._assert_static_review_precedes_inputs(input_path)
    assert captured.value.error_code == "REVIEW_INPUT_ALREADY_PRESENT_AT_STATIC_REVIEW"


def test_static_review_gate_rejects_any_stale_future_input_artifact(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "artifacts" / "frozen_inputs" / "input_manifest.json"
    input_path.parent.mkdir(parents=True)
    (input_path.parent / "stale-view.npz").write_bytes(b"stale")

    with pytest.raises(InputValidationError) as captured:
        cli._assert_static_review_precedes_inputs(input_path)

    assert captured.value.error_code == "REVIEW_INPUT_ALREADY_PRESENT_AT_STATIC_REVIEW"


def test_benchmark_assignments_require_exact_unique_three_benchmark_set() -> None:
    assignments = cli._assignment_map(
        ["gsm8k=/a", "math500=/b", "gpqa_diamond=/c"],
        label="source",
    )
    assert tuple(sorted(assignments)) == ("gpqa_diamond", "gsm8k", "math500")

    with pytest.raises(InputValidationError) as captured:
        cli._assignment_map(
            ["gsm8k=/a", "gsm8k=/b", "math500=/c"],
            label="source",
        )
    assert captured.value.error_code == "CLI_BENCHMARK_PATH_INVALID"


def test_cli_rejects_removed_policy_override_without_argparse_path_leak(capsys) -> None:
    exit_code = cli.main(
        ["build-anonymous", "--policy", "/Users/person/weak.json", "--output", "x.zip"]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert "CLI_ARGUMENTS_INVALID" in captured.err
    assert "Traceback" not in captured.err
    assert "/Users/" not in captured.err


def test_cli_success_stdout_is_canonical_json_and_stderr_is_empty(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        cli,
        "_validate_candidate",
        lambda args: {
            "schema_version": "routing-oracle.test-cli.v1",
            "status": "CANDIDATE_ONLY",
        },
    )

    exit_code = cli.main(["validate-candidate"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.endswith("\n")
    assert json.loads(captured.out) == {
        "schema_version": "routing-oracle.test-cli.v1",
        "status": "CANDIDATE_ONLY",
    }
    assert captured.out.index("schema_version") < captured.out.index("status")


def test_cli_unexpected_failure_has_no_traceback_or_absolute_path(
    monkeypatch, capsys
) -> None:
    def fail_safely(args) -> None:
        raise ValueError("unexpected /Users/person/private/path")

    monkeypatch.setattr(cli, "_validate_candidate", fail_safely)
    exit_code = cli.main(["validate-candidate"])
    captured = capsys.readouterr()

    assert exit_code == 3
    assert captured.out == ""
    assert "CLI_UNEXPECTED_SAFE_FAILURE" in captured.err
    assert "Traceback" not in captured.err
    assert "/Users/" not in captured.err

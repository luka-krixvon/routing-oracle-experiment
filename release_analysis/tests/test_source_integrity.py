from __future__ import annotations

from pathlib import Path

import pytest

from routing_oracle_audit.canonical import sha256_bytes
from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.source_integrity import (
    VerifiedSourceTree,
    validate_executed_package_against_reviewed_tree,
    validate_reviewed_execution_closure,
)


RELEASE_ROOT = Path(__file__).resolve().parents[1]


def _source_tree_with_current_package_bytes() -> VerifiedSourceTree:
    payloads = {
        path.relative_to(RELEASE_ROOT).as_posix(): path.read_bytes()
        for path in sorted(
            (RELEASE_ROOT / "src" / "routing_oracle_audit").glob("*.py")
        )
    }
    return VerifiedSourceTree(
        manifest={},
        manifest_sha256="0" * 64,
        entry_sha256_by_path={
            logical_path: sha256_bytes(payload)
            for logical_path, payload in payloads.items()
        },
        entry_payload_by_path=payloads,
    )


def test_loaded_modules_are_exactly_the_reviewed_mounted_source_bytes() -> None:
    checked = validate_executed_package_against_reviewed_tree(
        release_root=RELEASE_ROOT,
        reviewed_source_tree=_source_tree_with_current_package_bytes(),
    )

    assert "src/routing_oracle_audit/source_integrity.py" in checked
    assert "src/routing_oracle_audit/__init__.py" in checked


def test_loaded_module_payload_mismatch_is_fatal() -> None:
    valid = _source_tree_with_current_package_bytes()
    payloads = dict(valid.entry_payload_by_path)
    payloads["src/routing_oracle_audit/source_integrity.py"] = b"tampered\n"
    mismatched = VerifiedSourceTree(
        manifest=valid.manifest,
        manifest_sha256=valid.manifest_sha256,
        entry_sha256_by_path=valid.entry_sha256_by_path,
        entry_payload_by_path=payloads,
    )

    with pytest.raises(InputValidationError) as captured:
        validate_executed_package_against_reviewed_tree(
            release_root=RELEASE_ROOT,
            reviewed_source_tree=mismatched,
        )

    assert captured.value.error_code == "EXECUTED_SOURCE_TREE_MISMATCH"


@pytest.mark.parametrize(
    "extra_logical_path",
    (
        "src/sitecustomize.py",
        "src/routing_oracle_audit/__pycache__/contract.cpython-312.pyc",
        "tests/conftest.py",
    ),
)
def test_execution_closure_rejects_every_unreviewed_executable_node(
    tmp_path, extra_logical_path: str
) -> None:
    reviewed = (
        "src/routing_oracle_audit/__init__.py",
        "tests/test_placeholder.py",
    )
    for logical_path in reviewed:
        target = tmp_path.joinpath(*Path(logical_path).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"# reviewed\n")
    extra = tmp_path.joinpath(*Path(extra_logical_path).parts)
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes(b"unreviewed\n")

    with pytest.raises(InputValidationError) as captured:
        validate_reviewed_execution_closure(
            release_root=tmp_path,
            reviewed_logical_paths=reviewed,
        )

    assert captured.value.error_code == "REVIEWED_EXECUTION_CLOSURE_MISMATCH"

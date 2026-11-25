from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from routing_oracle_audit.packaging import (
    PackagingError,
    _deterministic_zip_bytes,
    build_anonymous_zip,
    load_json_document,
    scan_path,
    scan_text,
    validate_release_inputs,
    verify_anonymous_zip,
)
from routing_oracle_audit.receipts import stable_json_bytes


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _policy(
    *,
    literals: list[str] | None = None,
    review_markers: list[str] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": "routing-oracle.release-policy.v1",
        "policy_id": "test-policy-v1",
        "forbidden_literals": literals or [],
        "forbidden_path_components": [],
        "forbidden_path_fragments": ["claude", "review_notes"],
        "private_review_markers": review_markers or [],
    }


def _allowlist(path: str, data: bytes, decoder: str = "utf8_text_v1") -> dict[str, object]:
    return {
        "schema_version": "routing-oracle.anonymous-allowlist.v1",
        "bundle_id": "test-bundle-v1",
        "status": "FROZEN",
        "entries": [{"logical_path": path, "decoder": decoder, "sha256": _sha(data)}],
    }


def test_clean_anonymous_text_is_accepted(tmp_path) -> None:
    data = b"Anonymous fixed-tensor audit.\n"
    (tmp_path / "README.md").write_bytes(data)
    entries, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist("README.md", data),
        policy=_policy(),
    )
    assert not findings
    assert entries[0]["logical_path"] == "README.md"


def _leak_cases() -> list[tuple[str, str, dict[str, object], str]]:
    known_name = "Researcher" + "-Zed"
    review_marker = "CLAUDE" + "_STATIC_REVIEW"
    return [
        ("email", "person" + "@" + "example.test", _policy(), "email"),
        ("orcid", "0000" + "-0002-1825-0097", _policy(), "orcid"),
        ("absolute", "/" + "Users" + "/person/private/file", _policy(), "absolute_path"),
        ("ip", ".".join(["192", "0", "2", "9"]), _policy(), "ip_address"),
        ("remote", "git" + "@" + "example.test:owner/repository.git", _policy(), "git_remote"),
        ("ssh", "s" + "sh person" + "@" + "machine.test", _policy(), "ssh_material"),
        ("token", "api_" + "key = " + "A" * 24, _policy(), "credential"),
        ("host", "host" + "name = worker-seven", _policy(), "private_hostname"),
        ("name", known_name, _policy(literals=[known_name]), "forbidden_literal"),
        (
            "review",
            review_marker,
            _policy(review_markers=[review_marker]),
            "private_review_material",
        ),
        ("author", "author" + ": Ada Example", _policy(), "declared_author"),
    ]


@pytest.mark.parametrize(("case", "payload", "policy", "category"), _leak_cases())
def test_identity_and_private_material_are_detected(
    case: str,
    payload: str,
    policy: dict[str, object],
    category: str,
) -> None:
    findings = scan_text(payload, logical_path=f"notes/{case}.txt", policy=policy)
    assert category in {finding.category for finding in findings}


@pytest.mark.parametrize(
    ("literal", "variant"),
    [
        ("recoverable_share", "recoverable share"),
        ("recoverable_share", "RECOVERABLE-SHARE"),
        ("recoverable_share", "recoverable\N{NO-BREAK SPACE}share"),
        ("recoverable_share", "recoverable\N{NON-BREAKING HYPHEN}share"),
        ("best_of_k_recoverability", "best of k recoverability"),
        ("best_of_k_recoverability", "best-of-K-recoverability"),
        (
            "recoverable_specialist_advantage",
            "recoverable specialist-advantage",
        ),
    ],
)
def test_forbidden_literal_matches_separator_variants_in_text(
    literal: str,
    variant: str,
) -> None:
    policy = _policy(literals=[literal])

    text_findings = scan_text(
        f"prefix {variant} suffix",
        logical_path="notes/safe.txt",
        policy=policy,
    )

    assert "forbidden_literal" in {
        finding.category for finding in text_findings
    }


@pytest.mark.parametrize(
    ("literal", "variant"),
    [
        ("recoverable_share", "RECOVERABLE-SHARE"),
        ("recoverable_share", "recoverable\N{NON-BREAKING HYPHEN}share"),
        ("best_of_k_recoverability", "best-of-K-recoverability"),
        (
            "recoverable_specialist_advantage",
            "recoverable-specialist_advantage",
        ),
    ],
)
def test_forbidden_literal_matches_separator_variants_in_path(
    literal: str,
    variant: str,
) -> None:
    path_findings = scan_path(
        f"notes/{variant}.txt",
        policy=_policy(literals=[literal]),
    )

    assert "forbidden_literal_path" in {
        finding.category for finding in path_findings
    }


def test_separator_normalization_is_not_general_fuzzy_matching() -> None:
    findings = scan_text(
        "This reports recoverable performance under a separate definition.",
        logical_path="notes/safe.txt",
        policy=_policy(literals=["recoverable_share"]),
    )

    assert "forbidden_literal" not in {finding.category for finding in findings}


def test_active_release_policy_blocks_private_framing_and_internal_documents() -> None:
    release_root = Path(__file__).resolve().parents[1]
    policy = load_json_document(release_root / "release" / "release_policy_v1.json")

    for phrase in (
        "withdrawn study",
        "public-draft-specific",
        "recoverable specialist advantage",
        "best-of-K recoverability",
    ):
        findings = scan_text(
            phrase,
            logical_path="notes/safe.txt",
            policy=policy,
        )
        assert "forbidden_literal" in {finding.category for finding in findings}

    for logical_path in (
        "CLAIM_TO_EXPERIMENT_MATRIX.md",
        "EXPERIMENT-RATIONALE.md",
    ):
        findings = scan_path(logical_path, policy=policy)
        assert "private_review_path" in {
            finding.category for finding in findings
        }


@pytest.mark.parametrize(
    "unsafe_path",
    ["../escape.txt", "nested/../../escape.txt", "/absolute.txt", "nested\\escape.txt"],
)
def test_allowlist_rejects_path_traversal(tmp_path, unsafe_path: str) -> None:
    data = b"safe\n"
    with pytest.raises(PackagingError, match="path"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist(unsafe_path, data),
            policy=_policy(),
        )


def test_allowlist_rejects_symlink(tmp_path) -> None:
    target = tmp_path / "target.txt"
    target.write_bytes(b"safe\n")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(PackagingError, match="symlink"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist("link.txt", b"safe\n"),
            policy=_policy(),
        )


def test_unknown_binary_decoder_is_rejected_before_read(tmp_path) -> None:
    data = bytes(range(32))
    (tmp_path / "payload.bin").write_bytes(data)
    with pytest.raises(PackagingError, match="unsupported decoder"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist("payload.bin", data, decoder="opaque_v1"),
            policy=_policy(),
        )


def test_hash_pin_is_mandatory_and_verified(tmp_path) -> None:
    data = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(data)
    allowlist = _allowlist("safe.txt", data)
    allowlist["entries"][0]["sha256"] = "0" * 64
    with pytest.raises(PackagingError, match="SHA-256 mismatch"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=allowlist,
            policy=_policy(),
        )


def test_private_review_cannot_be_allowlisted(tmp_path) -> None:
    data = b"private findings\n"
    private_name = "CLAUDE" + "_STATIC_REVIEW.md"
    (tmp_path / private_name).write_bytes(data)
    entries, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist(private_name, data),
        policy=_policy(),
    )
    assert entries
    assert "private_review_path" in {finding.category for finding in findings}


def test_source_manifest_cannot_publish_private_policy_digest(tmp_path) -> None:
    private_policy_sha256 = "8" * 64
    data = stable_json_bytes(
        {
            "entries": [
                {
                    "logical_path": "release/release_policy_v1.json",
                    "sha256": private_policy_sha256,
                }
            ]
        }
    )
    source_manifest = tmp_path / "release" / "source_manifest_v1.json"
    source_manifest.parent.mkdir()
    source_manifest.write_bytes(data)
    allowlist = _allowlist(
        "release/source_manifest_v1.json",
        data,
        decoder="json_utf8_v1",
    )

    entries, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=allowlist,
        policy=_policy(),
    )

    assert entries
    assert "private_control_file" in {
        finding.category for finding in findings
    }

    bundle = tmp_path / "bundle.zip"
    with pytest.raises(PackagingError, match="private_control_file"):
        build_anonymous_zip(
            source_root=tmp_path,
            output_path=bundle,
            allowlist=allowlist,
            policy=_policy(),
        )
    assert not bundle.exists()


def test_unlisted_file_is_never_packaged(tmp_path) -> None:
    safe = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(safe)
    private_name = "review" + "_notes.txt"
    (tmp_path / private_name).write_text("not for release\n", encoding="utf-8")
    output = tmp_path / "bundle.zip"
    build_anonymous_zip(
        source_root=tmp_path,
        output_path=output,
        allowlist=_allowlist("safe.txt", safe),
        policy=_policy(),
    )
    with zipfile.ZipFile(output) as archive:
        assert private_name not in archive.namelist()
        assert "safe.txt" in archive.namelist()


def test_pending_allowlist_cannot_build(tmp_path) -> None:
    data = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(data)
    allowlist = _allowlist("safe.txt", data)
    allowlist["status"] = "REVIEW_PENDING"
    with pytest.raises(PackagingError, match="FROZEN"):
        build_anonymous_zip(
            source_root=tmp_path,
            output_path=tmp_path / "bundle.zip",
            allowlist=allowlist,
            policy=_policy(),
        )


def test_static_svg_accepts_only_the_safe_generated_namespace_subset(tmp_path) -> None:
    safe_svg = (
        b'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">'
        b"<style>text { fill: #111; }</style>"
        b'<text x="1" y="12">safe figure</text></svg>\n'
    )
    (tmp_path / "figure.svg").write_bytes(safe_svg)

    entries, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist("figure.svg", safe_svg, decoder="static_svg_v1"),
        policy=_policy(),
    )

    assert entries[0]["decoder"] == "static_svg_v1"
    assert findings == []


@pytest.mark.parametrize(
    "active_fragment",
    [
        b'<script xmlns="http://www.w3.org/2000/svg">alert(1)</script>',
        b'<text xmlns="http://www.w3.org/2000/svg">https://example.test</text>',
        b'<text xmlns="http://www.w3.org/2000/svg" onclick="alert(1)">x</text>',
        b'<style xmlns="http://www.w3.org/2000/svg">a{fill:url(#x)}</style>',
    ],
)
def test_static_svg_rejects_active_or_external_content(
    tmp_path, active_fragment: bytes
) -> None:
    data = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        + active_fragment
        + b"</svg>\n"
    )
    (tmp_path / "figure.svg").write_bytes(data)

    with pytest.raises(PackagingError):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist("figure.svg", data, decoder="static_svg_v1"),
            policy=_policy(),
        )


def test_json_scanner_decodes_escaped_identity_values(tmp_path) -> None:
    data = b'{"note":"person\\u0040example.test"}\n'
    (tmp_path / "result.json").write_bytes(data)

    _, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist("result.json", data, decoder="json_utf8_v1"),
        policy=_policy(),
    )

    assert "email" in {finding.category for finding in findings}


def test_frozen_npz_scans_unicode_identity_arrays(tmp_path) -> None:
    models = [f"model-{index}" for index in range(10)] + ["Researcher-Zed"]
    buffer = io.BytesIO()
    np.savez(
        buffer,
        model_ids=np.asarray(models, dtype="U32"),
        query_ids=np.asarray(["query-0"], dtype="U16"),
        draw_ids=np.arange(30, dtype=np.int64),
        b_primary=np.zeros((11, 1, 30), dtype=np.uint8),
        b_sensitivity=np.ones((11, 1, 30), dtype=np.uint8),
    )
    data = buffer.getvalue()
    (tmp_path / "frozen.npz").write_bytes(data)

    _, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist(
            "frozen.npz", data, decoder="frozen_input_npz_v1"
        ),
        policy=_policy(literals=["Researcher-Zed"]),
    )

    assert "forbidden_literal" in {finding.category for finding in findings}


def test_frozen_npz_rejects_object_identity_arrays(tmp_path) -> None:
    buffer = io.BytesIO()
    np.savez(
        buffer,
        model_ids=np.asarray([f"model-{index}" for index in range(11)], dtype=object),
        query_ids=np.asarray(["query-0"], dtype="U16"),
        draw_ids=np.arange(30, dtype=np.int64),
        b_primary=np.zeros((11, 1, 30), dtype=np.uint8),
        b_sensitivity=np.ones((11, 1, 30), dtype=np.uint8),
    )
    data = buffer.getvalue()
    (tmp_path / "frozen.npz").write_bytes(data)

    with pytest.raises(PackagingError):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist(
                "frozen.npz", data, decoder="frozen_input_npz_v1"
            ),
            policy=_policy(),
        )


def test_anonymous_zip_is_independently_reopened_and_verified(tmp_path) -> None:
    data = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(data)
    bundle = tmp_path / "bundle.zip"
    build_anonymous_zip(
        source_root=tmp_path,
        output_path=bundle,
        allowlist=_allowlist("safe.txt", data),
        policy=_policy(),
    )

    verified = verify_anonymous_zip(
        bundle_path=bundle,
        policy=_policy(),
        allowlist=_allowlist("safe.txt", data),
        manifest_schema=(
            Path(__file__).resolve().parents[1]
            / "schemas"
            / "anonymous_bundle_manifest_v1.schema.json"
        ),
    )

    assert verified["bundle_id"] == "test-bundle-v1"


def test_anonymous_zip_never_overwrites_preexisting_output(tmp_path) -> None:
    data = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(data)
    bundle = tmp_path / "bundle.zip"
    bundle.write_bytes(b"sentinel")

    with pytest.raises(PackagingError, match="must be new"):
        build_anonymous_zip(
            source_root=tmp_path,
            output_path=bundle,
            allowlist=_allowlist("safe.txt", data),
            policy=_policy(),
        )

    assert bundle.read_bytes() == b"sentinel"


def test_anonymous_zip_verifier_rejects_duplicate_archive_entry(tmp_path) -> None:
    data = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(data)
    bundle = tmp_path / "bundle.zip"
    build_anonymous_zip(
        source_root=tmp_path,
        output_path=bundle,
        allowlist=_allowlist("safe.txt", data),
        policy=_policy(),
    )
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(bundle, mode="a") as archive:
            archive.writestr("safe.txt", data)

    with pytest.raises(PackagingError, match="unique and ordered"):
        verify_anonymous_zip(
            bundle_path=bundle,
            policy=_policy(),
            allowlist=_allowlist("safe.txt", data),
            manifest_schema=(
                Path(__file__).resolve().parents[1]
                / "schemas"
                / "anonymous_bundle_manifest_v1.schema.json"
            ),
        )


def test_svg_scans_identity_after_xml_entity_decoding(tmp_path) -> None:
    data = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b"<text>Researcher&#45;Zed</text></svg>\n"
    )
    (tmp_path / "figure.svg").write_bytes(data)

    _, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist("figure.svg", data, decoder="static_svg_v1"),
        policy=_policy(literals=["Researcher-Zed"]),
    )

    assert "forbidden_literal" in {finding.category for finding in findings}


def test_numeric_npz_rejects_member_comment_metadata(tmp_path) -> None:
    npy = io.BytesIO()
    np.save(npy, np.asarray([1], dtype=np.int64), allow_pickle=False)
    container = io.BytesIO()
    with zipfile.ZipFile(container, mode="w") as archive:
        info = zipfile.ZipInfo("values.npy")
        info.comment = b"person@example.test"
        archive.writestr(info, npy.getvalue())
    data = container.getvalue()
    (tmp_path / "values.npz").write_bytes(data)

    with pytest.raises(PackagingError, match="metadata"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist(
                "values.npz", data, decoder="numeric_npz_v1"
            ),
            policy=_policy(),
        )


def test_public_bundle_omits_private_policy_hash_and_binds_frozen_allowlist(
    tmp_path,
) -> None:
    data = b"safe\n"
    (tmp_path / "safe.txt").write_bytes(data)
    bundle = tmp_path / "bundle.zip"
    allowlist = _allowlist("safe.txt", data)
    policy = _policy()
    build_anonymous_zip(
        source_root=tmp_path,
        output_path=bundle,
        allowlist=allowlist,
        policy=policy,
    )
    schema = (
        Path(__file__).resolve().parents[1]
        / "schemas"
        / "anonymous_bundle_manifest_v1.schema.json"
    )
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("anonymous_bundle_manifest.json"))
    assert manifest["release_policy"] == {
        "logical_path": "release/release_policy_v1.json",
        "policy_id": "test-policy-v1",
    }

    changed_allowlist = dict(allowlist)
    changed_allowlist["bundle_id"] = "different-bundle-v1"
    with pytest.raises(PackagingError, match="frozen allowlist"):
        verify_anonymous_zip(
            bundle_path=bundle,
            policy=policy,
            allowlist=changed_allowlist,
            manifest_schema=schema,
        )


def test_release_scan_failure_never_echoes_secret_evidence(tmp_path) -> None:
    data = b"api_key = AAAAAAAAAAAAAAAAAAAAAAAA\n"
    (tmp_path / "unsafe.txt").write_bytes(data)

    with pytest.raises(PackagingError) as captured:
        build_anonymous_zip(
            source_root=tmp_path,
            output_path=tmp_path / "bundle.zip",
            allowlist=_allowlist("unsafe.txt", data),
            policy=_policy(),
        )

    assert "AAAAAAAAAAAAAAAAAAAAAAAA" not in str(captured.value)


def test_release_scan_rejects_identity_in_logical_path(tmp_path) -> None:
    data = b"safe\n"
    target = tmp_path / "person@example.test" / "safe.txt"
    target.parent.mkdir()
    target.write_bytes(data)

    _, findings = validate_release_inputs(
        source_root=tmp_path,
        allowlist=_allowlist("person@example.test/safe.txt", data),
        policy=_policy(),
    )

    assert "email" in {finding.category for finding in findings}


def test_svg_rejects_style_attribute_css_escape(tmp_path) -> None:
    data = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<rect style="fill:\\75\\72\\6c\\28https://example.test\\29"/>'
        b"</svg>\n"
    )
    (tmp_path / "figure.svg").write_bytes(data)

    with pytest.raises(PackagingError, match="active SVG attribute"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist("figure.svg", data, decoder="static_svg_v1"),
            policy=_policy(),
        )


def test_numeric_npz_rejects_identity_comment_in_npy_header(tmp_path) -> None:
    header_text = (
        "{'descr': '<i8', 'fortran_order': False, 'shape': (1,),} "
        "# person@example.test"
    )
    padding = (16 - ((10 + len(header_text) + 1) % 16)) % 16
    header = (header_text + (" " * padding) + "\n").encode("latin1")
    npy = (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header))
        + header
        + struct.pack("<q", 1)
    )
    container = io.BytesIO()
    with zipfile.ZipFile(container, mode="w") as archive:
        archive.writestr("values.npy", npy)
    data = container.getvalue()
    (tmp_path / "values.npz").write_bytes(data)

    with pytest.raises(PackagingError, match="header metadata"):
        validate_release_inputs(
            source_root=tmp_path,
            allowlist=_allowlist("values.npz", data, decoder="numeric_npz_v1"),
            policy=_policy(),
        )


def test_bundle_verifier_rejects_reordered_manifest_entries(tmp_path) -> None:
    a_data = b"a\n"
    b_data = b"b\n"
    (tmp_path / "a.txt").write_bytes(a_data)
    (tmp_path / "b.txt").write_bytes(b_data)
    allowlist = {
        "schema_version": "routing-oracle.anonymous-allowlist.v1",
        "bundle_id": "test-bundle-v1",
        "status": "FROZEN",
        "entries": [
            {
                "logical_path": "a.txt",
                "decoder": "utf8_text_v1",
                "sha256": _sha(a_data),
            },
            {
                "logical_path": "b.txt",
                "decoder": "utf8_text_v1",
                "sha256": _sha(b_data),
            },
        ],
    }
    original = tmp_path / "original.zip"
    build_anonymous_zip(
        source_root=tmp_path,
        output_path=original,
        allowlist=allowlist,
        policy=_policy(),
    )
    with zipfile.ZipFile(original) as archive:
        extracted = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(extracted["anonymous_bundle_manifest.json"])
    manifest["entries"] = list(reversed(manifest["entries"]))
    extracted["anonymous_bundle_manifest.json"] = stable_json_bytes(manifest)
    tampered = tmp_path / "tampered.zip"
    tampered.write_bytes(_deterministic_zip_bytes(extracted))

    with pytest.raises(PackagingError, match="unique and ordered"):
        verify_anonymous_zip(
            bundle_path=tampered,
            policy=_policy(),
            allowlist=allowlist,
            manifest_schema=(
                Path(__file__).resolve().parents[1]
                / "schemas"
                / "anonymous_bundle_manifest_v1.schema.json"
            ),
        )

import os

import pytest

from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import (
    ArtifactChecksumMismatchError,
    ArtifactDescriptor,
    ArtifactPolicy,
    ForbiddenArtifactRoleError,
    UndeclaredArtifactError,
    build_artifact_manifest,
    validate_declared_artifacts,
)
from classroom_face_pipeline.modular.workspace import WorkspacePathError


def _descriptor(root, relative, role="scientific_output"):
    path = root / relative
    return ArtifactDescriptor(
        relative_path=relative,
        semantic_role=role,
        media_type="application/octet-stream",
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
    )


def test_artifact_manifest_uses_canonical_posix_paths(tmp_path) -> None:
    path = tmp_path / "identities" / "person" / "outputs" / "result.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    manifest = build_artifact_manifest(
        tmp_path,
        (_descriptor(tmp_path, r"identities\person\outputs\result.bin"),),
    )
    assert manifest.artifacts[0].relative_path == "identities/person/outputs/result.bin"


def test_undeclared_output_is_rejected(tmp_path) -> None:
    output = tmp_path / "identities" / "person" / "outputs" / "extra.bin"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"extra")
    with pytest.raises(UndeclaredArtifactError):
        validate_declared_artifacts(tmp_path, (), ArtifactPolicy())


def test_forbidden_semantic_role_is_rejected(tmp_path) -> None:
    output = tmp_path / "outputs" / "result.bin"
    output.parent.mkdir()
    output.write_bytes(b"x")
    descriptor = _descriptor(tmp_path, "outputs/result.bin", role="neutral_expression")
    with pytest.raises(ForbiddenArtifactRoleError):
        validate_declared_artifacts(
            tmp_path,
            (descriptor,),
            ArtifactPolicy(forbidden_roles=("neutral_expression",)),
        )


def test_artifact_checksum_mismatch_is_rejected(tmp_path) -> None:
    output = tmp_path / "outputs" / "result.bin"
    output.parent.mkdir()
    output.write_bytes(b"x")
    descriptor = ArtifactDescriptor(
        "outputs/result.bin",
        "scientific_output",
        "application/octet-stream",
        "sha256:" + "0" * 64,
        1,
    )
    with pytest.raises(ArtifactChecksumMismatchError):
        validate_declared_artifacts(tmp_path, (descriptor,), ArtifactPolicy())


@pytest.mark.filesystem_acceptance
def test_symlink_escape_is_rejected(tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "result.bin").write_bytes(b"x")
    root = tmp_path / "root"
    root.mkdir()
    link = root / "outputs"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    descriptor = ArtifactDescriptor(
        "outputs/result.bin",
        "scientific_output",
        "application/octet-stream",
        file_sha256(outside / "result.bin"),
        1,
    )
    with pytest.raises(WorkspacePathError):
        validate_declared_artifacts(root, (descriptor,), ArtifactPolicy())

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from classroom_face_pipeline.modular.foundation import canonical_relative_path, file_sha256
from classroom_face_pipeline.modular.workspace.paths import secure_resolve

from .base import (
    ArtifactChecksumMismatchError,
    ArtifactDescriptor,
    ArtifactPolicy,
    ForbiddenArtifactRoleError,
    RequiredArtifactMissingError,
    UndeclaredArtifactError,
)


def validate_declared_artifacts(
    root: Path,
    descriptors: Sequence[ArtifactDescriptor],
    policy: ArtifactPolicy,
) -> None:
    roles = {item.semantic_role for item in descriptors}
    missing_roles = sorted(set(policy.required_roles) - roles)
    if missing_roles:
        raise RequiredArtifactMissingError(
            "CONTRACT_REQUIRED_ARTIFACT_MISSING: " + ", ".join(missing_roles)
        )
    forbidden = sorted(roles.intersection(policy.forbidden_roles))
    if forbidden:
        raise ForbiddenArtifactRoleError(
            "CONTRACT_FORBIDDEN_ARTIFACT_ROLE: " + ", ".join(forbidden)
        )

    declared_paths: set[str] = set()
    for descriptor in descriptors:
        relative = canonical_relative_path(descriptor.relative_path)
        path = secure_resolve(root, relative, allow_missing=False)
        if not path.is_file():
            raise RequiredArtifactMissingError(f"CONTRACT_REQUIRED_ARTIFACT_MISSING: {relative}")
        if relative in declared_paths:
            raise UndeclaredArtifactError(f"Duplicate declared artifact: {relative}")
        declared_paths.add(relative)
        if descriptor.checksum and file_sha256(path) != descriptor.checksum:
            raise ArtifactChecksumMismatchError(f"Artifact checksum mismatch: {relative}")
        if descriptor.size_bytes >= 0 and path.stat().st_size != descriptor.size_bytes:
            raise ArtifactChecksumMismatchError(f"Artifact size mismatch: {relative}")
        _validate_tensor_metadata(path, descriptor)

    for candidate in _output_candidates(root):
        relative = canonical_relative_path(candidate.relative_to(root).as_posix())
        if relative not in declared_paths:
            raise UndeclaredArtifactError(f"CONTRACT_UNDECLARED_ARTIFACT: {relative}")


def _output_candidates(root: Path):
    for candidate in root.rglob("*"):
        if not candidate.is_file():
            continue
        parts = candidate.relative_to(root).parts
        if "outputs" in parts or "previews" in parts:
            secure_resolve(root, candidate.relative_to(root).as_posix(), allow_missing=False)
            yield candidate


def _validate_tensor_metadata(path: Path, descriptor: ArtifactDescriptor) -> None:
    if descriptor.shape is None and descriptor.dtype is None:
        return
    if path.suffix.lower() != ".npy":
        raise ArtifactChecksumMismatchError(
            f"Tensor metadata declared for non-NPY artifact: {descriptor.relative_path}"
        )
    import numpy as np

    tensor = np.load(path, mmap_mode="r", allow_pickle=False)
    if descriptor.shape is not None and tuple(tensor.shape) != tuple(descriptor.shape):
        raise ArtifactChecksumMismatchError(f"Tensor shape mismatch: {descriptor.relative_path}")
    if descriptor.dtype is not None and str(tensor.dtype) != descriptor.dtype:
        raise ArtifactChecksumMismatchError(f"Tensor dtype mismatch: {descriptor.relative_path}")


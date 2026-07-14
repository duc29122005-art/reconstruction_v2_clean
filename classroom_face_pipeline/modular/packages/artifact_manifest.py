from __future__ import annotations

from pathlib import Path
from typing import Sequence

from classroom_face_pipeline.modular.foundation import (
    canonical_relative_path,
    file_sha256,
)
from classroom_face_pipeline.modular.workspace.paths import secure_resolve

from .base import ArtifactDescriptor, ArtifactManifest


def build_artifact_manifest(
    root: Path,
    descriptors: Sequence[ArtifactDescriptor],
) -> ArtifactManifest:
    normalized: list[ArtifactDescriptor] = []
    seen_paths: set[str] = set()
    for descriptor in descriptors:
        relative = canonical_relative_path(descriptor.relative_path)
        if relative in seen_paths:
            raise ValueError(f"Duplicate artifact path: {relative}")
        seen_paths.add(relative)
        path = secure_resolve(root, relative, allow_missing=False)
        checksum = file_sha256(path)
        size = path.stat().st_size
        normalized.append(
            ArtifactDescriptor(
                relative_path=relative,
                semantic_role=descriptor.semantic_role,
                media_type=descriptor.media_type,
                checksum=checksum,
                size_bytes=size,
                shape=descriptor.shape,
                dtype=descriptor.dtype,
                coordinate_system_ref=descriptor.coordinate_system_ref,
            )
        )
    normalized.sort(key=lambda item: (item.relative_path, item.semantic_role))
    return ArtifactManifest(
        schema_name="artifact_manifest",
        schema_version="1.0.0",
        artifacts=tuple(normalized),
    )


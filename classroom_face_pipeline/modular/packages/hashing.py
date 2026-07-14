from __future__ import annotations

from pathlib import Path

from classroom_face_pipeline.modular.foundation import (
    canonical_hash,
    canonical_relative_path,
    file_sha256,
    normalize_domain_object,
)
from classroom_face_pipeline.modular.workspace.paths import secure_resolve

from .base import ArtifactManifest, PostFinalizationMutationError, SemanticManifest


def calculate_content_hash(
    *,
    package_root: Path,
    artifact_manifest: ArtifactManifest,
    semantic_manifest: SemanticManifest,
) -> str:
    system_leaves: list[dict[str, object]] = []
    for relative_value in sorted(set(semantic_manifest.semantic_system_paths)):
        relative = canonical_relative_path(relative_value)
        path = secure_resolve(package_root, relative, allow_missing=False)
        system_leaves.append(
            {
                "relative_path": relative,
                "checksum": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    payload = {
        "hash_schema": "scientific_content_hash@1",
        "stage_definition_hash": semantic_manifest.stage_definition_hash,
        "resolved_inputs": normalize_domain_object(semantic_manifest.resolved_inputs),
        "input_identity_hashes": sorted(semantic_manifest.input_identity_hashes),
        "artifact_manifest": normalize_domain_object(artifact_manifest),
        "semantic_system_files": system_leaves,
    }
    return canonical_hash(payload)


def calculate_archive_hash(final_package_root: Path) -> str:
    leaves: list[dict[str, object]] = []
    for path in sorted(final_package_root.rglob("*"), key=lambda value: value.as_posix()):
        if not path.is_file():
            continue
        relative = canonical_relative_path(path.relative_to(final_package_root).as_posix())
        secure_resolve(final_package_root, relative, allow_missing=False)
        leaves.append(
            {
                "relative_path": relative,
                "checksum": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return canonical_hash({"hash_schema": "physical_archive_hash@1", "files": leaves})


def verify_archive_hash(final_package_root: Path, expected_archive_hash: str) -> None:
    actual = calculate_archive_hash(final_package_root)
    if actual != expected_archive_hash:
        raise PostFinalizationMutationError(
            "SYSTEM_POST_FINALIZATION_MUTATION_DETECTED: "
            f"expected {expected_archive_hash}, got {actual}"
        )

from __future__ import annotations

import re
from pathlib import Path

from classroom_face_pipeline.modular.foundation import file_sha256

from .artifacts import ContractArtifactDescriptor
from .coordinate import CoordinateDescriptorRegistry
from .envelope import ContractEnvelope
from .errors import ContractValidationError
from .ownership import OwnershipCatalog

_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_MEDIA_TYPE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+$")


def validate_artifact_descriptor(
    artifact: ContractArtifactDescriptor,
    *,
    package_root: Path,
    semantic_role_catalog: frozenset[str],
    coordinate_registry: CoordinateDescriptorRegistry,
) -> None:
    if artifact.semantic_role not in semantic_role_catalog:
        raise ContractValidationError("CONTRACT_UNKNOWN_ARTIFACT_ROLE")
    if not _SHA256_RE.fullmatch(artifact.checksum):
        raise ContractValidationError("CONTRACT_ARTIFACT_CHECKSUM_REQUIRED")
    if not _MEDIA_TYPE_RE.fullmatch(artifact.media_type):
        raise ContractValidationError("CONTRACT_INVALID_MEDIA_TYPE")
    path = package_root / artifact.relative_path
    if not path.is_file():
        raise ContractValidationError("CONTRACT_ARTIFACT_MISSING")
    if artifact.size_bytes != path.stat().st_size:
        raise ContractValidationError("CONTRACT_ARTIFACT_SIZE_MISMATCH")
    if artifact.checksum != file_sha256(path):
        raise ContractValidationError("CONTRACT_ARTIFACT_HASH_MISMATCH")
    if artifact.coordinate_system is not None:
        coordinate_registry.require(
            artifact.coordinate_system.descriptor_name,
            artifact.coordinate_system.descriptor_version,
        )


def validate_contract_envelope(
    envelope: ContractEnvelope,
    *,
    package_root: Path,
    ownership_catalog: OwnershipCatalog,
    coordinate_registry: CoordinateDescriptorRegistry,
) -> None:
    semantic_roles = ownership_catalog.semantic_roles | frozenset(
        {
            "video_index_manifest",
            "frame_manifest",
            "detection_manifest",
            "tracking_manifest",
            "quality_selection_manifest",
            "original_face_landmarks",
            "controlled_render_png",
            "dataset_manifest",
        }
    )
    stage_id = envelope.producer.stage_id
    if stage_id in {"08_canonical_shape", "10_expression_refinement", "11_neutral_rig", "12_emotion_presets"}:
        ownership_catalog.validate(
            stage_id,
            tuple(artifact.semantic_role for artifact in envelope.artifacts),
        )
    for artifact in envelope.artifacts:
        validate_artifact_descriptor(
            artifact,
            package_root=package_root,
            semantic_role_catalog=semantic_roles,
            coordinate_registry=coordinate_registry,
        )


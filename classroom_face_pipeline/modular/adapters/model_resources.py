from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class ModelFileRef:
    logical_name: str
    sha256: str
    size_bytes: int | None = None


@dataclass(frozen=True)
class InsightFaceResourceManifest:
    resource_name: str
    resource_version: str
    model_pack: str
    model_files: tuple[ModelFileRef, ...]
    detector_name: str
    detector_input_size: tuple[int, int]
    embedding_dimension: int
    allowed_execution_profiles: tuple[str, ...]
    fixture_only: bool

    @property
    def manifest_hash(self) -> str:
        return canonical_hash(self)


from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from classroom_face_pipeline.modular.foundation import PackageRef

from .artifacts import ContractArtifactDescriptor
from .subjects import SubjectRef


@dataclass(frozen=True)
class InputPackageRef:
    stage_id: str
    stage_version: int
    package_hash: str
    identity_output_hash: str | None
    schema_name: str
    schema_version: str
    artifact_selector: str

    def __post_init__(self) -> None:
        if self.stage_version < 1:
            raise ValueError("stage_version must be positive")
        if not self.stage_id or not self.schema_name or not self.schema_version:
            raise ValueError("InputPackageRef requires stage and schema identity")
        if not self.artifact_selector:
            raise ValueError("InputPackageRef requires artifact_selector")


@dataclass(frozen=True)
class ContractEnvelope:
    schema_name: str
    schema_version: str
    producer: PackageRef
    inputs: tuple[InputPackageRef, ...]
    subject: SubjectRef
    artifacts: tuple[ContractArtifactDescriptor, ...]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.schema_name or not self.schema_version:
            raise ValueError("Contract envelope requires schema identity")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))


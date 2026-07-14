from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from classroom_face_pipeline.modular.foundation import PackageRef


@dataclass(frozen=True)
class ArtifactDescriptor:
    relative_path: str
    semantic_role: str
    media_type: str
    checksum: str
    size_bytes: int
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    coordinate_system_ref: str | None = None


@dataclass(frozen=True)
class ArtifactManifest:
    schema_name: str
    schema_version: str
    artifacts: tuple[ArtifactDescriptor, ...]


@dataclass(frozen=True)
class SemanticManifest:
    stage_definition_hash: str
    resolved_inputs: tuple[Mapping[str, Any], ...] = ()
    input_identity_hashes: tuple[str, ...] = ()
    semantic_system_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArtifactPolicy:
    required_roles: tuple[str, ...] = ()
    forbidden_roles: tuple[str, ...] = ()
    declared_preview_is_semantic: bool = True
    excluded_runtime_prefixes: tuple[str, ...] = (
        "checkpoints/",
        "runtime/",
    )
    archive_only_prefixes: tuple[str, ...] = (
        "logs/",
    )


@dataclass(frozen=True)
class FinalizationHooks:
    callback: Callable[[str, Path], None] | None = None

    def emit(self, boundary: str, path: Path) -> None:
        if self.callback is not None:
            self.callback(boundary, path)


@dataclass(frozen=True)
class FinalizationResult:
    package_ref: PackageRef
    final_path: Path
    artifact_manifest: ArtifactManifest


class PackageError(RuntimeError):
    pass


class ArtifactValidationError(PackageError):
    pass


class RequiredArtifactMissingError(ArtifactValidationError):
    pass


class ForbiddenArtifactRoleError(ArtifactValidationError):
    pass


class UndeclaredArtifactError(ArtifactValidationError):
    pass


class ArtifactChecksumMismatchError(ArtifactValidationError):
    pass


class FinalizationAlreadyStartedError(PackageError):
    pass


class AtomicRenameError(PackageError):
    pass


class TerminalMarkerError(PackageError):
    pass


class PostFinalizationMutationError(PackageError):
    pass


from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping, Sequence


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class GateStatus(str, Enum):
    NOT_EVALUATED = "not_evaluated"
    APPROVED = "approved"
    REVIEW_REQUIRED = "review_required"
    REJECTED = "rejected"


class ExecutionMode(str, Enum):
    PER_IDENTITY = "per_identity"
    GLOBAL = "global"
    MAP_REDUCE = "map_reduce"


class GpuPolicy(str, Enum):
    REQUIRED = "required"
    OPTIONAL = "optional"
    CPU_METADATA_ONLY = "cpu_metadata_only"


class PipelineMode(str, Enum):
    SYNTHETIC_PNG_GENERATION = "synthetic_png_generation"
    CLASSIFIER_TRAINING = "classifier_training"
    FULL_RESEARCH = "full_research"


@dataclass(frozen=True)
class VideoInputRef:
    source_uri: str
    checksum: str
    media_type: str = "video/mp4"
    size_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.source_uri.strip():
            raise ValueError("Primary video source URI must not be empty")
        _require_sha256(self.checksum, "primary video checksum")
        if not self.media_type.startswith("video/"):
            raise ValueError(f"Primary input must use a video media type: {self.media_type}")
        if self.size_bytes is not None and self.size_bytes < 0:
            raise ValueError("Primary video size_bytes must be non-negative")


@dataclass(frozen=True)
class RunDefinition:
    run_id: str
    pipeline_mode: PipelineMode
    primary_video: VideoInputRef
    first_stage: str = "01_video_index"
    last_stage: str = "17_dataset_assembly"

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("Run ID must not be empty")
        if self.pipeline_mode == PipelineMode.SYNTHETIC_PNG_GENERATION:
            if self.first_stage != "01_video_index" or self.last_stage != "17_dataset_assembly":
                raise ValueError(
                    "Synthetic PNG generation must span 01_video_index through 17_dataset_assembly"
                )

    @property
    def definition_hash(self) -> str:
        return canonical_hash(self)


@dataclass(frozen=True)
class SubjectRef:
    type: str
    key: str

    def __post_init__(self) -> None:
        if self.type not in {"video", "frame", "detection", "tracklet", "identity", "global"}:
            raise ValueError(f"Unsupported subject type: {self.type}")
        if not self.key:
            raise ValueError("Subject key must not be empty")


@dataclass(frozen=True)
class PackageRef:
    run_id: str
    stage_id: str
    version: str
    package_path: str
    content_hash: str
    archive_hash: str = ""
    terminal_status: str = "SUCCESS"
    stage_definition_hash: str = ""
    schema_name: str = ""
    schema_version: str = ""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"v\d{3,}", self.version):
            raise ValueError(f"Invalid package version: {self.version}")
        if self.terminal_status not in {"SUCCESS", "FAILED"}:
            raise ValueError(f"Invalid terminal status: {self.terminal_status}")
        _require_sha256(self.content_hash, "content_hash")
        if self.archive_hash:
            _require_sha256(self.archive_hash, "archive_hash")
        if self.stage_definition_hash:
            _require_sha256(self.stage_definition_hash, "stage_definition_hash")


@dataclass(frozen=True)
class DependencySpec:
    stage_id: str
    required: bool
    supported_schema: str
    accepted_gate_statuses: tuple[GateStatus, ...] = (GateStatus.APPROVED,)
    artifact_selector: str = ""
    missing_policy: str = "fail_identity"

    def __post_init__(self) -> None:
        if self.missing_policy not in {"fail_identity", "skip_identity", "continue_without_dependency"}:
            raise ValueError(f"Unsupported missing policy: {self.missing_policy}")
        if self.required and self.missing_policy == "continue_without_dependency":
            raise ValueError("A required dependency cannot continue when missing")


@dataclass(frozen=True)
class StageDefinition:
    stage_id: str
    name: str
    definition_version: str
    dependencies: tuple[DependencySpec, ...]
    input_schema: Mapping[str, str]
    output_schema: Mapping[str, str]
    execution_mode: ExecutionMode
    gpu_policy: GpuPolicy
    gate_policy: str
    identity_isolated: bool
    accepts_primary_video: bool = False
    forbidden_semantic_roles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.accepts_primary_video and self.stage_id != "01_video_index":
            raise ValueError("Only Stage 01 may accept RunDefinition.primary_video")
        if self.stage_id == "01_video_index" and not self.accepts_primary_video:
            raise ValueError("Stage 01 must declare accepts_primary_video=True")
        if self.accepts_primary_video and self.dependencies:
            raise ValueError("The primary-video boundary must not model video as a stage dependency")
        object.__setattr__(self, "input_schema", MappingProxyType(dict(self.input_schema)))
        object.__setattr__(self, "output_schema", MappingProxyType(dict(self.output_schema)))

    @property
    def definition_hash(self) -> str:
        return canonical_hash(self)


@dataclass(frozen=True)
class ResolvedArtifact:
    producer: PackageRef
    subject: SubjectRef | None
    semantic_role: str
    relative_path: str
    checksum: str
    schema_version: str
    media_type: str
    coordinate_system_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", canonical_relative_path(self.relative_path))
        _require_sha256(self.checksum, "artifact checksum")


@dataclass(frozen=True)
class DeterministicContext:
    global_seed: int
    identity_seed: int
    stage_seed: int
    deterministic_algorithms: bool
    code_hash: str
    dependency_lock_hash: str

    @classmethod
    def derive(
        cls,
        *,
        global_seed: int,
        stage_id: str,
        subject_key: str,
        code_hash: str,
        dependency_lock_hash: str,
        deterministic_algorithms: bool = True,
    ) -> "DeterministicContext":
        return cls(
            global_seed=global_seed,
            identity_seed=derive_seed(global_seed, stage_id, subject_key, "identity"),
            stage_seed=derive_seed(global_seed, stage_id, "stage"),
            deterministic_algorithms=deterministic_algorithms,
            code_hash=code_hash,
            dependency_lock_hash=dependency_lock_hash,
        )


@dataclass(frozen=True)
class ReasonRecord:
    catalog_version: str
    code: str
    namespace: str
    scope: str
    severity: str
    retryable: bool
    summary: str
    artifact_refs: tuple[str, ...] = ()
    diagnostic_ref: str | None = None
    caused_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProducedArtifact:
    semantic_role: str
    relative_path: str
    media_type: str
    schema_version: str
    coordinate_system_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", canonical_relative_path(self.relative_path))


@dataclass(frozen=True)
class StageExecutionResult:
    execution_status: ExecutionStatus
    produced_artifacts: tuple[ProducedArtifact, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    validation_evidence: Mapping[str, Any] = field(default_factory=dict)
    recommended_gate: GateStatus | None = None
    reason_records: tuple[ReasonRecord, ...] = ()
    checkpoint_state: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.execution_status not in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED}:
            raise ValueError("Worker results may only be succeeded or failed")
        if self.execution_status == ExecutionStatus.FAILED and self.recommended_gate is not None:
            raise ValueError("Failed execution cannot recommend a quality gate")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "validation_evidence", MappingProxyType(dict(self.validation_evidence)))
        if self.checkpoint_state is not None:
            object.__setattr__(self, "checkpoint_state", MappingProxyType(dict(self.checkpoint_state)))


@dataclass(frozen=True)
class Lease:
    lease_id: str
    fencing_token: int
    owner_id: str
    issued_at: str
    expires_at: str
    last_heartbeat: str

    def assert_current(self, current_fencing_token: int) -> None:
        if self.fencing_token != current_fencing_token:
            raise RuntimeError("SYSTEM_LEASE_LOST: stale fencing token")


def validate_execution_gate(execution: ExecutionStatus, gate: GateStatus) -> None:
    if gate == GateStatus.APPROVED and execution != ExecutionStatus.SUCCEEDED:
        raise ValueError("Approved gate requires succeeded execution")
    if execution in {ExecutionStatus.FAILED, ExecutionStatus.SKIPPED} and gate != GateStatus.NOT_EVALUATED:
        raise ValueError(f"{execution.value} execution requires not_evaluated gate")


def validate_ownership(definition: StageDefinition, artifacts: Sequence[ProducedArtifact]) -> None:
    forbidden = set(definition.forbidden_semantic_roles)
    violations = sorted({artifact.semantic_role for artifact in artifacts if artifact.semantic_role in forbidden})
    if violations:
        raise ValueError(f"Forbidden semantic roles for {definition.stage_id}: {', '.join(violations)}")


def validate_primary_video_boundary(
    definition: StageDefinition,
    *,
    primary_video: VideoInputRef | None,
    resolved_artifacts: Sequence[ResolvedArtifact] = (),
) -> None:
    """Enforce that the run video enters only through Stage 01.

    Stage 01 receives the immutable run-level VideoInputRef. Every later stage
    must receive at least one verified PackageRef-backed artifact and no direct
    external video handle.
    """

    if definition.accepts_primary_video:
        if primary_video is None:
            raise ValueError("Stage 01 requires RunDefinition.primary_video")
        if resolved_artifacts:
            raise ValueError("Stage 01 primary-video boundary cannot replace video with a stage dependency")
        return
    if primary_video is not None:
        raise ValueError(f"{definition.stage_id} cannot accept external video directly")
    if definition.stage_id != "01_video_index" and not resolved_artifacts:
        raise ValueError(f"{definition.stage_id} must consume resolved PackageRef artifacts")


def canonical_relative_path(value: str | os.PathLike[str]) -> str:
    raw = unicodedata.normalize("NFC", os.fspath(value)).replace("\\", "/")
    if not raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"Path must be relative: {value}")
    path = PurePosixPath(raw)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe relative path: {value}")
    return path.as_posix()


def resolve_within(root: Path, relative_path: str) -> Path:
    canonical = canonical_relative_path(relative_path)
    root_resolved = root.resolve(strict=False)
    candidate = (root_resolved / Path(*PurePosixPath(canonical).parts)).resolve(strict=False)
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Workspace escape rejected: {relative_path}") from exc
    return candidate


def derive_seed(global_seed: int, *parts: str) -> int:
    payload = "\x1f".join([str(global_seed), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def canonical_json_bytes(value: Any) -> bytes:
    normalized = normalize_domain_object(value)
    text = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (unicodedata.normalize("NFC", text) + "\n").encode("utf-8")


def canonical_hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def normalize_domain_object(value: Any) -> Any:
    """Normalize immutable domain values for canonical persistence."""

    return _jsonable(value)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def artifact_manifest(root: Path, *, excluded: Sequence[str] = ()) -> list[dict[str, Any]]:
    excluded_paths = {canonical_relative_path(item) for item in excluded}
    records: list[dict[str, Any]] = []
    for path in sorted((item for item in root.rglob("*") if item.is_file()), key=lambda p: p.as_posix()):
        relative = canonical_relative_path(path.relative_to(root).as_posix())
        if relative in excluded_paths:
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink artifacts are forbidden: {relative}")
        records.append({"path": relative, "size_bytes": path.stat().st_size, "checksum": file_sha256(path)})
    return records


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _jsonable(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return canonical_relative_path(value.as_posix())
    if isinstance(value, MappingProxyType):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _require_sha256(value: str, label: str) -> None:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError(f"Invalid {label}: expected sha256:<64 lowercase hex chars>")

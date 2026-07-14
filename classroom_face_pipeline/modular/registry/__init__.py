from __future__ import annotations

# Preserve the legacy stage catalog import surface while the new persistent
# registry is integrated incrementally.
from classroom_face_pipeline.modular.stage_registry import (
    STAGE_NAMES,
    STAGE_SPECS,
    dependency_graph,
    get_stage_spec,
)

from .base import (
    ConcurrentStateTransitionError,
    ControlPlaneRegistry,
    ImmutableRecordConflictError,
    InvalidStateTransitionError,
    PackageAlreadyRegisteredError,
    PackageNotFoundError,
    RegistryError,
    RunAlreadyExistsError,
    RunNotFoundError,
    StageAttemptNotFoundError,
    StageAttemptRef,
)
from .sqlite_registry import SqliteControlPlaneRegistry, format_stage_version

__all__ = [
    "ConcurrentStateTransitionError",
    "ControlPlaneRegistry",
    "ImmutableRecordConflictError",
    "InvalidStateTransitionError",
    "PackageAlreadyRegisteredError",
    "PackageNotFoundError",
    "RegistryError",
    "RunAlreadyExistsError",
    "RunNotFoundError",
    "STAGE_NAMES",
    "STAGE_SPECS",
    "SqliteControlPlaneRegistry",
    "StageAttemptNotFoundError",
    "StageAttemptRef",
    "format_stage_version",
    "dependency_graph",
    "get_stage_spec",
]

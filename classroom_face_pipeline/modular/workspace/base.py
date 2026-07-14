from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from classroom_face_pipeline.modular.leases import LeaseRef


@dataclass(frozen=True)
class CheckpointCompatibility:
    config_hash: str
    model_manifest_hash: str
    code_hash: str


@dataclass(frozen=True)
class WorkspaceRef:
    workspace_id: str
    attempt_id: str
    run_id: str
    stage_id: str
    version: int
    relative_path: str
    root_path: Path
    stage_definition_hash: str
    checkpoint_compatibility: CheckpointCompatibility


@dataclass(frozen=True)
class AllocatedWorkspace:
    workspace: WorkspaceRef
    lease: LeaseRef


class WorkspaceError(RuntimeError):
    pass


class WorkspaceAlreadyExistsError(WorkspaceError):
    pass


class WorkspacePathError(WorkspaceError):
    pass


class CheckpointIncompatibleError(WorkspaceError):
    pass


class ActiveWorkspaceLeaseError(WorkspaceError):
    pass


class WorkspaceAllocator(Protocol):
    def allocate(self, *args, **kwargs) -> AllocatedWorkspace: ...


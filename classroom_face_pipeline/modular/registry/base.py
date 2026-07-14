from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from classroom_face_pipeline.modular.foundation import (
    ExecutionStatus,
    GateStatus,
    PackageRef,
    RunDefinition,
    StageDefinition,
)


@dataclass(frozen=True)
class StageAttemptRef:
    run_id: str
    stage_id: str
    version: int
    attempt_id: str


class RegistryError(RuntimeError):
    pass


class RunAlreadyExistsError(RegistryError):
    pass


class RunNotFoundError(RegistryError):
    pass


class ImmutableRecordConflictError(RegistryError):
    pass


class StageAttemptNotFoundError(RegistryError):
    pass


class PackageAlreadyRegisteredError(RegistryError):
    pass


class PackageNotFoundError(RegistryError):
    pass


class AuditRecordError(RegistryError):
    pass


class ConcurrentStateTransitionError(RegistryError):
    pass


class InvalidStateTransitionError(RegistryError):
    pass


class ControlPlaneRegistry(Protocol):
    def create_run(self, run: RunDefinition) -> None: ...

    def get_run(self, run_id: str) -> RunDefinition: ...

    def register_stage_definition(
        self, definition: StageDefinition, definition_hash: str
    ) -> None: ...

    def allocate_stage_attempt(
        self,
        *,
        run_id: str,
        stage_id: str,
        definition_version: str,
        definition_hash: str,
    ) -> StageAttemptRef: ...

    def update_stage_execution_status(
        self,
        *,
        attempt: StageAttemptRef,
        expected_status: ExecutionStatus,
        new_status: ExecutionStatus,
    ) -> None: ...

    def create_identity_execution(
        self, *, attempt: StageAttemptRef, identity_key: str
    ) -> None: ...

    def set_identity_execution_status(
        self,
        *,
        attempt: StageAttemptRef,
        identity_key: str,
        expected_status: ExecutionStatus,
        new_status: ExecutionStatus,
        reason_codes: tuple[str, ...] = (),
    ) -> None: ...

    def set_identity_gate_status(
        self,
        *,
        attempt: StageAttemptRef,
        identity_key: str,
        expected_status: GateStatus,
        new_status: GateStatus,
    ) -> None: ...

    def register_package(self, package_ref: PackageRef) -> None: ...

    def get_package(self, *, run_id: str, stage_id: str, version: int) -> PackageRef: ...

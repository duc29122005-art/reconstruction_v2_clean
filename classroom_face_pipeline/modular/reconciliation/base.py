from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from classroom_face_pipeline.modular.foundation import PackageRef


@dataclass(frozen=True)
class ReconciliationFinding:
    finding_id: str
    run_id: str | None
    stage_id: str | None
    version: int | None
    path: str
    finding_type: str
    severity: str
    reason_code: str
    recommended_action: str


@dataclass(frozen=True)
class ReconciliationResult:
    findings: tuple[ReconciliationFinding, ...]
    recovered_package_refs: tuple[PackageRef, ...] = ()
    actions_applied: tuple[str, ...] = ()
    actions_skipped: tuple[str, ...] = ()


class ReconciliationError(RuntimeError):
    pass


class ReconciliationConflictError(ReconciliationError):
    pass


class ReconciliationService(Protocol):
    def scan(self, *, run_id: str | None = None) -> ReconciliationResult: ...

    def reconcile(
        self, *, run_id: str | None = None, policy: "ReconciliationPolicy"
    ) -> ReconciliationResult: ...


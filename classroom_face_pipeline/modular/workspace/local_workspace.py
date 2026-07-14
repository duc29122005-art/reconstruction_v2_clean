from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from classroom_face_pipeline.modular.foundation import (
    ExecutionStatus,
    canonical_json_bytes,
    canonical_relative_path,
)
from classroom_face_pipeline.modular.leases import LeaseRef, SqliteLeaseStore
from classroom_face_pipeline.modular.registry import SqliteControlPlaneRegistry, StageAttemptRef

from .base import (
    ActiveWorkspaceLeaseError,
    AllocatedWorkspace,
    CheckpointCompatibility,
    CheckpointIncompatibleError,
    WorkspaceAlreadyExistsError,
    WorkspacePathError,
    WorkspaceRef,
)
from .paths import secure_resolve, workspace_relative_path


@dataclass(frozen=True)
class WorkspaceCapability:
    workspace_id: str
    root_path: Path
    identity_key: str | None
    fencing_token: int
    lease_store: SqliteLeaseStore

    def resolve_write(self, relative_path: str) -> Path:
        self.lease_store.validate_fencing_token(
            workspace_id=self.workspace_id,
            fencing_token=self.fencing_token,
        )
        workspace = self.lease_store.get_workspace(self.workspace_id)
        if workspace["lifecycle_status"] == "finalizing":
            raise WorkspacePathError("Workspace is finalizing and no longer writable")
        return secure_resolve(self.root_path, relative_path)

    def write_bytes(self, relative_path: str, payload: bytes) -> Path:
        path = self.resolve_write(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Recheck after parent creation to catch a concurrently introduced
        # symlink/junction before opening the target.
        path = self.resolve_write(relative_path)
        path.write_bytes(payload)
        return path

    def write_text(self, relative_path: str, text: str) -> Path:
        return self.write_bytes(relative_path, text.encode("utf-8"))


class LocalWorkspaceAllocator:
    def __init__(
        self,
        *,
        package_store: str | Path,
        registry: SqliteControlPlaneRegistry,
        lease_store: SqliteLeaseStore,
    ) -> None:
        self.package_store = Path(package_store)
        self.registry = registry
        self.lease_store = lease_store
        self.package_store.mkdir(parents=True, exist_ok=True)

    def allocate(
        self,
        *,
        attempt: StageAttemptRef,
        stage_definition_hash: str,
        checkpoint_compatibility: CheckpointCompatibility,
        owner_id: str,
        ttl_seconds: int,
    ) -> AllocatedWorkspace:
        relative = workspace_relative_path(attempt.run_id, attempt.stage_id, attempt.version)
        root = secure_resolve(self.package_store, relative)
        workspace_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"workspace:{attempt.attempt_id}"))
        self.lease_store.create_workspace_record(
            attempt=attempt,
            workspace_id=workspace_id,
            relative_path=relative,
        )
        try:
            root.mkdir(parents=True, exist_ok=False)
            for subdir in ("identities", "aggregate", "runtime"):
                (root / subdir).mkdir()
            manifest = {
                "schema_name": "active_workspace",
                "schema_version": "1.0.0",
                "workspace_id": workspace_id,
                "attempt_id": attempt.attempt_id,
                "run_id": attempt.run_id,
                "stage_id": attempt.stage_id,
                "version": attempt.version,
                "display_version": f"v{attempt.version:03d}",
                "stage_definition_hash": stage_definition_hash,
                "created_at_utc": _utc_now(),
                "checkpoint_compatibility": {
                    "config_hash": checkpoint_compatibility.config_hash,
                    "model_manifest_hash": checkpoint_compatibility.model_manifest_hash,
                    "code_hash": checkpoint_compatibility.code_hash,
                },
            }
            (root / "workspace_manifest.json").write_bytes(canonical_json_bytes(manifest))
            lease = self.lease_store.acquire(
                workspace_id=workspace_id,
                owner_id=owner_id,
                ttl_seconds=ttl_seconds,
            )
        except FileExistsError as exc:
            self._abandon_failed_creation(attempt, workspace_id)
            raise WorkspaceAlreadyExistsError(f"SYSTEM_WORKSPACE_ALREADY_EXISTS: {relative}") from exc
        except Exception:
            self._abandon_failed_creation(attempt, workspace_id)
            raise
        workspace = WorkspaceRef(
            workspace_id=workspace_id,
            attempt_id=attempt.attempt_id,
            run_id=attempt.run_id,
            stage_id=attempt.stage_id,
            version=attempt.version,
            relative_path=relative,
            root_path=root,
            stage_definition_hash=stage_definition_hash,
            checkpoint_compatibility=checkpoint_compatibility,
        )
        return AllocatedWorkspace(workspace, lease)

    def capability(
        self,
        *,
        allocated: AllocatedWorkspace,
        identity_key: str | None = None,
    ) -> WorkspaceCapability:
        if identity_key is None:
            root = allocated.workspace.root_path
        else:
            canonical_key = canonical_relative_path(identity_key)
            if "/" in canonical_key:
                raise WorkspacePathError("Identity key must be one canonical path segment")
            root = secure_resolve(
                allocated.workspace.root_path,
                f"identities/{canonical_key}",
            )
            root.mkdir(parents=True, exist_ok=True)
            for subdir in ("work", "checkpoints", "diagnostics"):
                (root / subdir).mkdir(exist_ok=True)
        return WorkspaceCapability(
            workspace_id=allocated.workspace.workspace_id,
            root_path=root,
            identity_key=identity_key,
            fencing_token=allocated.lease.fencing_token,
            lease_store=self.lease_store,
        )

    def recovery_eligible(
        self,
        *,
        workspace_id: str,
        expected: CheckpointCompatibility,
    ) -> bool:
        if self.lease_store.is_active(workspace_id):
            raise ActiveWorkspaceLeaseError("SYSTEM_LEASE_CONFLICT")
        record = self.lease_store.get_workspace(workspace_id)
        root = secure_resolve(self.package_store, str(record["relative_path"]), allow_missing=False)
        if not root.name.endswith(".inprogress"):
            return False
        if (root / "SUCCESS").exists() or (root / "FAILED").exists():
            return False
        manifest = json.loads((root / "workspace_manifest.json").read_text(encoding="utf-8"))
        actual = manifest.get("checkpoint_compatibility", {})
        expected_values = {
            "config_hash": expected.config_hash,
            "model_manifest_hash": expected.model_manifest_hash,
            "code_hash": expected.code_hash,
        }
        if actual != expected_values:
            raise CheckpointIncompatibleError("SYSTEM_CHECKPOINT_INCOMPATIBLE")
        checkpoint_dir = root / "identities"
        return any(checkpoint_dir.rglob("checkpoints/*"))

    def _abandon_failed_creation(self, attempt: StageAttemptRef, workspace_id: str) -> None:
        try:
            self.lease_store.set_workspace_status(
                workspace_id=workspace_id,
                expected_status="allocated",
                new_status="abandoned",
            )
        except Exception:
            pass
        try:
            self.registry.update_stage_execution_status(
                attempt=attempt,
                expected_status=ExecutionStatus.PENDING,
                new_status=ExecutionStatus.FAILED,
            )
        except Exception:
            pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


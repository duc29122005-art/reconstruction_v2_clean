from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Sequence

from classroom_face_pipeline.modular.foundation import (
    ExecutionStatus,
    PackageRef,
    canonical_json_bytes,
    canonical_relative_path,
)
from classroom_face_pipeline.modular.leases import LeaseRef, SqliteLeaseStore
from classroom_face_pipeline.modular.registry import (
    SqliteControlPlaneRegistry,
    StageAttemptRef,
)
from classroom_face_pipeline.modular.workspace import WorkspaceRef

from .artifact_manifest import build_artifact_manifest
from .base import (
    ArtifactDescriptor,
    ArtifactPolicy,
    AtomicRenameError,
    FinalizationAlreadyStartedError,
    FinalizationHooks,
    FinalizationResult,
    SemanticManifest,
    TerminalMarkerError,
)
from .hashing import calculate_archive_hash, calculate_content_hash
from .validation import validate_declared_artifacts


class AtomicPackageFinalizer:
    def __init__(
        self,
        *,
        package_store: str | Path,
        registry: SqliteControlPlaneRegistry,
        lease_store: SqliteLeaseStore,
    ) -> None:
        self.package_store = Path(package_store).resolve(strict=False)
        self.registry = registry
        self.lease_store = lease_store

    def finalize(
        self,
        *,
        attempt: StageAttemptRef,
        workspace: WorkspaceRef,
        lease: LeaseRef,
        descriptors: Sequence[ArtifactDescriptor],
        policy: ArtifactPolicy,
        semantic_manifest: SemanticManifest,
        output_schema_name: str,
        output_schema_version: str,
        hooks: FinalizationHooks = FinalizationHooks(),
    ) -> FinalizationResult:
        self._validate_attempt_workspace(attempt, workspace)
        final_relative = canonical_relative_path(
            f"{attempt.run_id}/{attempt.stage_id}/v{attempt.version:03d}"
        )
        final_path = self.package_store.joinpath(*final_relative.split("/"))
        if final_path.exists():
            raise FinalizationAlreadyStartedError("SYSTEM_FINALIZATION_ALREADY_STARTED")
        self.lease_store.validate_fencing_token(
            workspace_id=workspace.workspace_id,
            fencing_token=lease.fencing_token,
        )

        self.lease_store.set_workspace_status(
            workspace_id=workspace.workspace_id,
            expected_status="running",
            new_status="finalizing",
            fencing_token=lease.fencing_token,
        )
        hooks.emit("after_finalizing", workspace.root_path)
        try:
            _remove_excluded_runtime(workspace.root_path, policy.excluded_runtime_prefixes)
            validate_declared_artifacts(workspace.root_path, descriptors, policy)
            artifact_manifest = build_artifact_manifest(workspace.root_path, descriptors)
            _exclusive_system_write(
                workspace.root_path / "artifact_manifest.json",
                canonical_json_bytes(artifact_manifest),
            )
            hooks.emit("after_artifact_manifest", workspace.root_path)
            package_manifest = {
                "schema_name": "stage_package",
                "schema_version": "1.0.0",
                "run_id": attempt.run_id,
                "stage_id": attempt.stage_id,
                "version": attempt.version,
                "display_version": f"v{attempt.version:03d}",
                "attempt_id": attempt.attempt_id,
                "stage_definition_hash": workspace.stage_definition_hash,
                "output_schema": {
                    "name": output_schema_name,
                    "version": output_schema_version,
                },
            }
            _exclusive_system_write(
                workspace.root_path / "package_manifest.json",
                canonical_json_bytes(package_manifest),
            )
            content_hash = calculate_content_hash(
                package_root=workspace.root_path,
                artifact_manifest=artifact_manifest,
                semantic_manifest=semantic_manifest,
            )
            _exclusive_system_write(
                workspace.root_path / "content_hash.json",
                canonical_json_bytes(
                    {"hash_algorithm": "sha256", "content_hash": content_hash}
                ),
            )
            hooks.emit("after_content_hash", workspace.root_path)
            _flush_tree(workspace.root_path)
            hooks.emit("before_rename", workspace.root_path)
            try:
                workspace.root_path.rename(final_path)
            except OSError as exc:
                raise AtomicRenameError("SYSTEM_ATOMIC_RENAME_FAILED") from exc
            hooks.emit("after_rename", final_path)
            terminal = {
                "terminal_status": "SUCCESS",
                "content_hash": content_hash,
                "package_schema_version": "1.0.0",
            }
            try:
                _exclusive_system_write(final_path / "SUCCESS", canonical_json_bytes(terminal))
            except OSError as exc:
                raise TerminalMarkerError("SYSTEM_TERMINAL_MARKER_WRITE_FAILED") from exc
            hooks.emit("after_terminal_marker", final_path)
            archive_hash = calculate_archive_hash(final_path)
            hooks.emit("before_registration", final_path)
            self.registry.update_stage_execution_status(
                attempt=attempt,
                expected_status=ExecutionStatus.RUNNING,
                new_status=ExecutionStatus.SUCCEEDED,
            )
            package_ref = PackageRef(
                run_id=attempt.run_id,
                stage_id=attempt.stage_id,
                version=f"v{attempt.version:03d}",
                package_path=final_relative,
                content_hash=content_hash,
                archive_hash=archive_hash,
                terminal_status="SUCCESS",
                stage_definition_hash=workspace.stage_definition_hash,
                schema_name=output_schema_name,
                schema_version=output_schema_version,
            )
            self.registry.register_package(package_ref)
            hooks.emit("after_registration", final_path)
            self.lease_store.release(lease=lease)
            return FinalizationResult(package_ref, final_path, artifact_manifest)
        except Exception:
            # Before rename, validation/finalization errors freeze this attempt.
            # After rename, the physical package is deliberately left untouched
            # for Milestone 1.5 reconciliation.
            if workspace.root_path.exists():
                try:
                    self.lease_store.set_workspace_status(
                        workspace_id=workspace.workspace_id,
                        expected_status="finalizing",
                        new_status="abandoned",
                        fencing_token=lease.fencing_token,
                    )
                except Exception:
                    pass
                try:
                    self.registry.update_stage_execution_status(
                        attempt=attempt,
                        expected_status=ExecutionStatus.RUNNING,
                        new_status=ExecutionStatus.FAILED,
                    )
                except Exception:
                    pass
            raise

    @staticmethod
    def is_visible_package(path: Path) -> bool:
        marker = path / "SUCCESS"
        if not marker.is_file():
            return False
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return payload.get("terminal_status") == "SUCCESS" and str(
            payload.get("content_hash", "")
        ).startswith("sha256:")

    def _validate_attempt_workspace(
        self, attempt: StageAttemptRef, workspace: WorkspaceRef
    ) -> None:
        if (
            workspace.attempt_id != attempt.attempt_id
            or workspace.run_id != attempt.run_id
            or workspace.stage_id != attempt.stage_id
            or workspace.version != attempt.version
        ):
            raise ValueError("Workspace does not belong to the allocated stage attempt")
        expected = f"v{attempt.version:03d}.inprogress"
        if workspace.root_path.name != expected:
            raise ValueError("Workspace path/version does not match registry allocation")


def _exclusive_system_write(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _flush_tree(root: Path) -> None:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass


def _remove_excluded_runtime(root: Path, prefixes: Sequence[str]) -> None:
    top_level = {
        canonical_relative_path(value.rstrip("/"))
        for value in prefixes
        if "/" not in value.rstrip("/")
    }
    candidates = [root / value for value in top_level]
    candidates.extend(path for path in root.rglob("checkpoints") if path.is_dir())
    for candidate in sorted(set(candidates), key=lambda path: len(path.parts), reverse=True):
        if not candidate.exists():
            continue
        candidate.resolve(strict=False).relative_to(root.resolve(strict=False))
        if candidate.is_symlink():
            raise ValueError(f"Excluded runtime path may not be a symlink: {candidate}")
        shutil.rmtree(candidate)

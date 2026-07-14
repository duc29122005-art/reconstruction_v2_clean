import sqlite3

import pytest

from classroom_face_pipeline.modular.leases import StaleFencingTokenError
from classroom_face_pipeline.modular.workspace import (
    ActiveWorkspaceLeaseError,
    CheckpointCompatibility,
    CheckpointIncompatibleError,
)

from workspace_test_helpers import HASH_A, HASH_B, HASH_C, prepared_workspace


def _with_checkpoint(tmp_path):
    _, _, definition, attempt, leases, allocator, compatibility = prepared_workspace(tmp_path)
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash=definition.definition_hash,
        checkpoint_compatibility=compatibility,
        owner_id="worker_1",
        ttl_seconds=60,
    )
    capability = allocator.capability(allocated=allocated, identity_key="person_0001")
    capability.write_text("checkpoints/state.json", "{}")
    return leases, allocator, compatibility, allocated, capability


def test_stale_workspace_can_resume_with_compatible_checkpoint(tmp_path) -> None:
    leases, allocator, compatibility, allocated, _ = _with_checkpoint(tmp_path)
    leases.release(lease=allocated.lease)
    assert allocator.recovery_eligible(
        workspace_id=allocated.workspace.workspace_id,
        expected=compatibility,
    )


def test_active_lease_prevents_resume(tmp_path) -> None:
    _, allocator, compatibility, allocated, _ = _with_checkpoint(tmp_path)
    with pytest.raises(ActiveWorkspaceLeaseError):
        allocator.recovery_eligible(
            workspace_id=allocated.workspace.workspace_id,
            expected=compatibility,
        )


def test_config_hash_mismatch_requires_new_version(tmp_path) -> None:
    leases, allocator, _, allocated, _ = _with_checkpoint(tmp_path)
    leases.release(lease=allocated.lease)
    incompatible = CheckpointCompatibility("sha256:" + "9" * 64, HASH_B, HASH_C)
    with pytest.raises(CheckpointIncompatibleError):
        allocator.recovery_eligible(
            workspace_id=allocated.workspace.workspace_id,
            expected=incompatible,
        )


def test_old_worker_cannot_write_after_new_lease(tmp_path) -> None:
    leases, _, _, allocated, capability = _with_checkpoint(tmp_path)
    with sqlite3.connect(leases.database_path) as connection:
        connection.execute(
            "UPDATE leases SET expires_at_utc='2000-01-01T00:00:00+00:00' WHERE workspace_id=?",
            (allocated.workspace.workspace_id,),
        )
    leases.acquire(
        workspace_id=allocated.workspace.workspace_id,
        owner_id="worker_2",
        ttl_seconds=60,
    )
    with pytest.raises(StaleFencingTokenError):
        capability.write_text("diagnostics/late.txt", "late")


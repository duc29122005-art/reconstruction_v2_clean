import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from classroom_face_pipeline.modular.leases import (
    LeaseConflictError,
    LeaseExpiredError,
    LeaseRef,
    SqliteLeaseStore,
    StaleFencingTokenError,
)

from workspace_test_helpers import prepared_workspace


def _allocated(tmp_path):
    _, _, definition, attempt, leases, allocator, compatibility = prepared_workspace(tmp_path)
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash=definition.definition_hash,
        checkpoint_compatibility=compatibility,
        owner_id="worker_1",
        ttl_seconds=60,
    )
    return leases, allocated


def test_acquire_first_lease_uses_token_one(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    assert allocated.lease.fencing_token == 1
    leases.validate_fencing_token(
        workspace_id=allocated.workspace.workspace_id,
        fencing_token=1,
    )


def test_reacquire_after_expiry_increments_fencing_token(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    with sqlite3.connect(leases.database_path) as connection:
        connection.execute(
            "UPDATE leases SET expires_at_utc='2000-01-01T00:00:00+00:00' WHERE workspace_id=?",
            (allocated.workspace.workspace_id,),
        )
    renewed = leases.acquire(
        workspace_id=allocated.workspace.workspace_id,
        owner_id="worker_2",
        ttl_seconds=60,
    )
    assert renewed.fencing_token == 2
    with pytest.raises(StaleFencingTokenError):
        leases.validate_fencing_token(
            workspace_id=allocated.workspace.workspace_id,
            fencing_token=allocated.lease.fencing_token,
        )


def test_two_owners_cannot_hold_active_lease(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    with pytest.raises(LeaseConflictError):
        leases.acquire(
            workspace_id=allocated.workspace.workspace_id,
            owner_id="worker_2",
            ttl_seconds=60,
        )


def test_heartbeat_extends_matching_lease(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    heartbeat = leases.heartbeat(lease=allocated.lease, ttl_seconds=120)
    assert heartbeat.expires_at_utc > allocated.lease.expires_at_utc
    assert heartbeat.fencing_token == allocated.lease.fencing_token


def test_heartbeat_with_old_token_is_rejected(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    stale = LeaseRef(
        allocated.lease.workspace_id,
        allocated.lease.lease_id,
        allocated.lease.owner_id,
        0,
        allocated.lease.issued_at_utc,
        allocated.lease.expires_at_utc,
    )
    with pytest.raises(StaleFencingTokenError):
        leases.heartbeat(lease=stale, ttl_seconds=60)


def test_release_with_wrong_owner_is_rejected(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    wrong = LeaseRef(
        allocated.lease.workspace_id,
        allocated.lease.lease_id,
        "other_owner",
        allocated.lease.fencing_token,
        allocated.lease.issued_at_utc,
        allocated.lease.expires_at_utc,
    )
    with pytest.raises(StaleFencingTokenError):
        leases.release(lease=wrong)


def test_concurrent_lease_acquisition_has_single_winner(tmp_path) -> None:
    leases, allocated = _allocated(tmp_path)
    leases.release(lease=allocated.lease)

    def acquire(owner: str):
        store = SqliteLeaseStore(leases.database_path)
        try:
            return store.acquire(
                workspace_id=allocated.workspace.workspace_id,
                owner_id=owner,
                ttl_seconds=60,
            )
        except LeaseConflictError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(acquire, [f"worker_{idx}" for idx in range(8)]))
    winners = [result for result in results if result is not None]
    assert len(winners) == 1


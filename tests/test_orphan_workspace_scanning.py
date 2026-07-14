from pathlib import Path

from classroom_face_pipeline.modular.reconciliation import (
    LocalReconciliationService,
    ReconciliationPolicy,
)

from workspace_test_helpers import prepared_workspace


def _service(package_store: Path, registry, leases):
    return LocalReconciliationService(
        package_store=package_store,
        registry=registry,
        lease_store=leases,
    )


def test_active_workspace_is_not_touched(tmp_path) -> None:
    registry, run, _definition, attempt, leases, allocator, compatibility = prepared_workspace(tmp_path)
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash="sha256:" + "1" * 64,
        checkpoint_compatibility=compatibility,
        owner_id="worker",
        ttl_seconds=300,
    )

    result = _service(tmp_path / "package_store", registry, leases).scan(run_id=run.run_id)

    assert result.findings == ()
    assert leases.get_workspace(allocated.workspace.workspace_id)["lifecycle_status"] == "running"


def test_expired_inprogress_workspace_is_marked_stale(tmp_path) -> None:
    registry, run, _definition, attempt, leases, allocator, compatibility = prepared_workspace(tmp_path)
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash="sha256:" + "1" * 64,
        checkpoint_compatibility=compatibility,
        owner_id="worker",
        ttl_seconds=1,
    )
    with leases._connect() as connection:
        connection.execute(
            "UPDATE leases SET expires_at_utc='2000-01-01T00:00:00+00:00' WHERE workspace_id=?",
            (allocated.workspace.workspace_id,),
        )

    service = _service(tmp_path / "package_store", registry, leases)
    scan = service.scan(run_id=run.run_id)
    assert [finding.reason_code for finding in scan.findings] == ["SYSTEM_STALE_WORKSPACE"]

    service.reconcile(run_id=run.run_id, policy=ReconciliationPolicy())
    assert leases.get_workspace(allocated.workspace.workspace_id)["lifecycle_status"] == "stale"


def test_orphan_workspace_is_reported_not_deleted(tmp_path) -> None:
    registry, run, _definition, _attempt, leases, _allocator, _compatibility = prepared_workspace(tmp_path)
    orphan = tmp_path / "package_store" / run.run_id / "02_detection" / "v099.inprogress"
    orphan.mkdir(parents=True)

    result = _service(tmp_path / "package_store", registry, leases).reconcile(
        run_id=run.run_id,
        policy=ReconciliationPolicy(),
    )

    assert [finding.reason_code for finding in result.findings] == ["SYSTEM_ORPHAN_WORKSPACE"]
    assert orphan.exists()


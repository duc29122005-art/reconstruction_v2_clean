import pytest

from classroom_face_pipeline.modular.packages import FinalizationHooks
from classroom_face_pipeline.modular.reconciliation import (
    LocalReconciliationService,
    ReconciliationPolicy,
)

from package_test_helpers import finalize_case, prepared_finalization


def _service(case):
    return LocalReconciliationService(
        package_store=case["package_store"],
        registry=case["registry"],
        lease_store=case["leases"],
    )


def _crash_before_registration(case):
    def crash(boundary, _path):
        if boundary == "before_registration":
            raise RuntimeError("crash before registry")

    with pytest.raises(RuntimeError, match="crash before registry"):
        finalize_case(case, hooks=FinalizationHooks(crash))


def test_reconciler_registers_valid_finalized_unregistered_package(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    _crash_before_registration(case)

    service = _service(case)
    scan = service.scan(run_id=case["run"].run_id)
    assert [finding.reason_code for finding in scan.findings] == [
        "SYSTEM_FINALIZED_UNREGISTERED"
    ]

    result = service.reconcile(
        run_id=case["run"].run_id,
        policy=ReconciliationPolicy(),
    )

    package_ref = case["registry"].get_package(
        run_id=case["run"].run_id,
        stage_id=case["definition"].stage_id,
        version=1,
    )
    assert result.recovered_package_refs == (package_ref,)
    assert package_ref.terminal_status == "SUCCESS"
    assert result.findings == ()


def test_recovery_does_not_mutate_final_package(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    _crash_before_registration(case)
    final_path = case["package_store"] / case["run"].run_id / case["definition"].stage_id / "v001"
    before = {path.relative_to(final_path).as_posix(): path.read_bytes() for path in final_path.rglob("*") if path.is_file()}

    _service(case).reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    after = {path.relative_to(final_path).as_posix(): path.read_bytes() for path in final_path.rglob("*") if path.is_file()}
    assert after == before


def test_recovery_is_idempotent(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    _crash_before_registration(case)
    service = _service(case)

    first = service.reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())
    second = service.reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert len(first.recovered_package_refs) == 1
    assert second.recovered_package_refs == ()
    assert second.findings == ()


def test_reconcile_after_crash_post_terminal_pre_registry(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "after_terminal_marker":
            raise RuntimeError("post terminal")

    with pytest.raises(RuntimeError, match="post terminal"):
        finalize_case(case, hooks=FinalizationHooks(crash))

    result = _service(case).reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert len(result.recovered_package_refs) == 1
    assert result.findings == ()


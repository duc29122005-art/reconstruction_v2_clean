from classroom_face_pipeline.modular.reconciliation import LocalReconciliationService

from package_test_helpers import finalize_case, prepared_finalization


def test_scan_clean_registered_package_has_no_findings(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    finalize_case(case)

    result = LocalReconciliationService(
        package_store=case["package_store"],
        registry=case["registry"],
        lease_store=case["leases"],
    ).scan(run_id=case["run"].run_id)

    assert result.findings == ()


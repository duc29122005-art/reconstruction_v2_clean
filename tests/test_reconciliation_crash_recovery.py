import pytest

from classroom_face_pipeline.modular.packages import FinalizationHooks
from classroom_face_pipeline.modular.reconciliation import (
    LocalReconciliationService,
    ReconciliationPolicy,
)

from package_test_helpers import finalize_case, prepared_finalization


def test_reconcile_crash_can_be_retried_idempotently(tmp_path, monkeypatch) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "before_registration":
            raise RuntimeError("before registry")

    with pytest.raises(RuntimeError):
        finalize_case(case, hooks=FinalizationHooks(crash))

    service = LocalReconciliationService(
        package_store=case["package_store"],
        registry=case["registry"],
        lease_store=case["leases"],
    )
    original = case["registry"].add_audit_record

    def audit_crash(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("audit crash")

    monkeypatch.setattr(case["registry"], "add_audit_record", audit_crash)
    with pytest.raises(RuntimeError, match="audit crash"):
        service.reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    monkeypatch.setattr(case["registry"], "add_audit_record", original)
    retry = service.reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert retry.findings == ()

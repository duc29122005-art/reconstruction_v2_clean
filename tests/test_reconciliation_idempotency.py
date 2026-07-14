from concurrent.futures import ThreadPoolExecutor

import pytest

from classroom_face_pipeline.modular.packages import FinalizationHooks
from classroom_face_pipeline.modular.reconciliation import (
    LocalReconciliationService,
    ReconciliationPolicy,
)

from package_test_helpers import finalize_case, prepared_finalization


def test_concurrent_recovery_registers_package_once(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "before_registration":
            raise RuntimeError("before registry")

    with pytest.raises(RuntimeError):
        finalize_case(case, hooks=FinalizationHooks(crash))

    def reconcile_once():
        return LocalReconciliationService(
            package_store=case["package_store"],
            registry=case["registry"],
            lease_store=case["leases"],
        ).reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: reconcile_once(), range(2)))

    recovered = sum(len(result.recovered_package_refs) for result in results)
    assert recovered == 1
    assert case["registry"].package_exists(
        run_id=case["run"].run_id,
        stage_id=case["definition"].stage_id,
        version=1,
    )


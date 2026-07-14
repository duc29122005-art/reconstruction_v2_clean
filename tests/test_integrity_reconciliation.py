import json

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


def test_final_package_without_success_is_not_registered(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "after_rename":
            raise RuntimeError("after rename")

    try:
        finalize_case(case, hooks=FinalizationHooks(crash))
    except RuntimeError:
        pass

    service = _service(case)
    result = service.reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert [finding.reason_code for finding in result.findings] == [
        "SYSTEM_INCOMPLETE_FINAL_PACKAGE"
    ]
    assert result.recovered_package_refs == ()


def test_reconciler_does_not_create_missing_terminal_marker(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "after_rename":
            raise RuntimeError("after rename")

    try:
        finalize_case(case, hooks=FinalizationHooks(crash))
    except RuntimeError:
        pass
    final_path = case["package_store"] / case["run"].run_id / case["definition"].stage_id / "v001"

    _service(case).reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert not (final_path / "SUCCESS").exists()


def test_content_hash_mismatch_blocks_registration(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "before_registration":
            raise RuntimeError("before registry")

    try:
        finalize_case(case, hooks=FinalizationHooks(crash))
    except RuntimeError:
        pass
    final_path = case["package_store"] / case["run"].run_id / case["definition"].stage_id / "v001"
    payload = json.loads((final_path / "content_hash.json").read_text(encoding="utf-8"))
    payload["content_hash"] = "sha256:" + "9" * 64
    (final_path / "content_hash.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _service(case).reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert "LINEAGE_CONTENT_HASH_MISMATCH" in {finding.reason_code for finding in result.findings}
    assert result.recovered_package_refs == ()


def test_archive_hash_mismatch_is_reported_and_not_repaired(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    final_path = result.final_path
    (final_path / "extra.txt").write_text("mutation", encoding="utf-8")

    scan = _service(case).scan(run_id=case["run"].run_id)

    assert "LINEAGE_ARCHIVE_HASH_MISMATCH" in {finding.reason_code for finding in scan.findings}
    registered = case["registry"].get_package(
        run_id=case["run"].run_id,
        stage_id=case["definition"].stage_id,
        version=1,
    )
    assert registered.archive_hash == result.package_ref.archive_hash


def test_missing_registered_package_is_reported(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    for path in sorted(result.final_path.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    result.final_path.rmdir()

    scan = _service(case).scan(run_id=case["run"].run_id)

    assert [finding.reason_code for finding in scan.findings] == [
        "SYSTEM_DANGLING_PACKAGE_REF"
    ]


def test_stage_definition_hash_mismatch_blocks_recovery(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "before_registration":
            raise RuntimeError("before registry")

    try:
        finalize_case(case, hooks=FinalizationHooks(crash))
    except RuntimeError:
        pass
    final_path = case["package_store"] / case["run"].run_id / case["definition"].stage_id / "v001"
    manifest = json.loads((final_path / "package_manifest.json").read_text(encoding="utf-8"))
    manifest["stage_definition_hash"] = "sha256:" + "8" * 64
    (final_path / "package_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = _service(case).reconcile(run_id=case["run"].run_id, policy=ReconciliationPolicy())

    assert "LINEAGE_STAGE_DEFINITION_HASH_MISMATCH" in {
        finding.reason_code for finding in result.findings
    }
    assert result.recovered_package_refs == ()


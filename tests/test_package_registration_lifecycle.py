import pytest

from classroom_face_pipeline.modular.packages import FinalizationHooks
from classroom_face_pipeline.modular.registry import PackageNotFoundError

from package_test_helpers import finalize_case, prepared_finalization


def test_successful_finalization_registers_package_ref(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    stored = case["registry"].get_package(
        run_id=case["run"].run_id,
        stage_id=case["definition"].stage_id,
        version=1,
    )
    assert stored == result.package_ref


def test_registry_failure_after_terminal_marker_leaves_finalized_unregistered(tmp_path) -> None:
    case = prepared_finalization(tmp_path)

    def crash(boundary, _path):
        if boundary == "before_registration":
            raise RuntimeError("simulated registry outage")

    with pytest.raises(RuntimeError, match="registry outage"):
        finalize_case(case, hooks=FinalizationHooks(crash))
    final_path = case["package_store"] / case["run"].run_id / case["definition"].stage_id / "v001"
    assert (final_path / "SUCCESS").exists()
    with pytest.raises(PackageNotFoundError):
        case["registry"].get_package(
            run_id=case["run"].run_id,
            stage_id=case["definition"].stage_id,
            version=1,
        )


def test_package_ref_is_immutable(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    with pytest.raises(Exception):
        result.package_ref.content_hash = "sha256:" + "0" * 64


def test_attempt_version_matches_final_package_path(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    assert result.package_ref.version == "v001"
    assert result.package_ref.package_path.endswith("/v001")


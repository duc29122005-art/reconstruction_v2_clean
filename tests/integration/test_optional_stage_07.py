from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
)

from .test_fixture_pipeline_01_17 import _tiny_video


def test_stage_08_runs_without_optional_stage_07(tmp_path) -> None:
    video = _tiny_video(tmp_path)
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_no_07", video_path=video)

    packages = service.run_pipeline(run_id=run.run_id, through_stage="08_canonical_shape", include_stage_07=False)

    assert [package.stage_id for package in packages] == [
        "01_video_index",
        "02_detection",
        "03_tracking",
        "04_context_crops",
        "05_quality_selection",
        "06_original_branch",
        "08_canonical_shape",
    ]
    assert service.registry.get_package(
        run_id=run.run_id,
        stage_id="08_canonical_shape",
        version=1,
    ).schema_name == "canonical_shape_package"


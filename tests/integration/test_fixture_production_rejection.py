import pytest

from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
    FixtureWorkerForbiddenError,
)

from .test_fixture_pipeline_01_17 import _tiny_video


def test_production_profile_rejects_fixture_worker(tmp_path) -> None:
    video = _tiny_video(tmp_path)
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.PRODUCTION,
    )
    run = service.create_run(run_id="fixture_prod", video_path=video)

    with pytest.raises(FixtureWorkerForbiddenError, match="FIXTURE"):
        service.run_stage(run_id=run.run_id, stage_id="01_video_index")


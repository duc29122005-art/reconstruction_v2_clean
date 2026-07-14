from classroom_face_pipeline.modular.foundation import PipelineMode
from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
)

from .test_fixture_pipeline_01_17 import _tiny_video


def test_fixture_research_extension_runs_stage_18_to_20(tmp_path) -> None:
    video = _tiny_video(tmp_path)
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(
        run_id="fixture_research",
        video_path=video,
        mode=PipelineMode.FULL_RESEARCH,
    )
    service.run_pipeline(run_id=run.run_id)

    packages = service.run_research_extension(run_id=run.run_id)

    assert [package.schema_name for package in packages] == [
        "emotion_classifier_package",
        "evaluation_package",
        "continual_candidate_package",
    ]

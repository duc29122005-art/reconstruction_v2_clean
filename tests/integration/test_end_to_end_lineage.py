import json

from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
)

from .test_fixture_pipeline_01_17 import _tiny_video


def test_lineage_from_stage_17_reaches_source_video(tmp_path) -> None:
    video = _tiny_video(tmp_path)
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_lineage", video_path=video)
    service.run_pipeline(run_id=run.run_id)

    stage01 = service.registry.get_package(run_id=run.run_id, stage_id="01_video_index", version=1)
    stage17 = service.registry.get_package(run_id=run.run_id, stage_id="17_dataset", version=1)
    stage01_payload = json.loads(
        (tmp_path / "packages" / stage01.package_path / "outputs" / "video_index_package.json").read_text(
            encoding="utf-8"
        )
    )
    stage17_payload = json.loads(
        (tmp_path / "packages" / stage17.package_path / "outputs" / "synthetic_dataset_package.json").read_text(
            encoding="utf-8"
        )
    )

    assert stage01_payload["source_video"]["checksum"] == run.primary_video.checksum
    assert stage17_payload["upstream"][0]["stage_id"] == "16_quality_gate"


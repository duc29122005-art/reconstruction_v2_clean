import json

from classroom_face_pipeline.modular.runtime import ControlPlaneApplicationService, ExecutionProfile

from .test_fixture_pipeline_01_17 import _tiny_video


def test_stage_17_writes_map_snapshot_manifest(tmp_path) -> None:
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_snapshot", video_path=_tiny_video(tmp_path))
    service.run_pipeline(run_id=run.run_id)
    package = service.registry.get_package(run_id=run.run_id, stage_id="17_dataset", version=1)
    snapshot = json.loads(
        (
            tmp_path
            / "packages"
            / package.package_path
            / "dataset"
            / "map_snapshot_manifest.json"
        ).read_text(encoding="utf-8")
    )

    assert snapshot["items"][0]["eligibility_decision"] == "accepted"


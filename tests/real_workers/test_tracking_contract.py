import json

from real_stage02_test_helpers import (
    FakeDetectionAdapter,
    fake_detection,
    resource,
    service_with_stage01_stage02_stage03,
)
from real_worker_test_helpers import write_mp4


def test_real_stage01_stage02_stage03_through_control_plane(tmp_path):
    adapter = FakeDetectionAdapter(
        resource_manifest=resource(),
        detections_per_frame=((fake_detection(),), (fake_detection(),), (fake_detection(),), (fake_detection(),)),
    )
    service = service_with_stage01_stage02_stage03(tmp_path, adapter)
    run = service.create_run(run_id="tracking_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    stage01 = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    stage02 = service.run_stage(run_id=run.run_id, stage_id="02_detection")
    stage03 = service.run_stage(run_id=run.run_id, stage_id="03_tracking")
    root = tmp_path / "packages" / stage03.package_path
    package = json.loads((root / "outputs" / "tracking_package.json").read_text())
    manifest = json.loads((root / "manifests" / "tracklet_membership_manifest.json").read_text())
    assert stage01.stage_id == "01_video_index"
    assert stage02.stage_id == "02_detection"
    assert package["schema_name"] == "tracking_package"
    assert package["tracklet_count"] == 1
    assert len(next(iter(manifest["tracklets"].values()))) == 4


def test_stage03_does_not_emit_crop_or_reconstruction_roles(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_stage02_stage03(tmp_path, adapter)
    run = service.create_run(run_id="tracking_roles", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    service.run_stage(run_id=run.run_id, stage_id="02_detection")
    stage03 = service.run_stage(run_id=run.run_id, stage_id="03_tracking")
    manifest = json.loads((tmp_path / "packages" / stage03.package_path / "artifact_manifest.json").read_text())
    roles = {artifact["semantic_role"] for artifact in manifest["artifacts"]}
    assert roles.isdisjoint({"face_crop", "context_crop", "canonical_shape", "neutral_expression", "rendered_face"})


def test_empty_detection_package_creates_rejected_tracking_package_shape(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((),) * 4)
    service = service_with_stage01_stage02_stage03(tmp_path, adapter)
    run = service.create_run(run_id="tracking_empty", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    service.run_stage(run_id=run.run_id, stage_id="02_detection")
    stage03 = service.run_stage(run_id=run.run_id, stage_id="03_tracking")
    package = json.loads((tmp_path / "packages" / stage03.package_path / "outputs" / "tracking_package.json").read_text())
    assert package["tracklet_count"] == 0

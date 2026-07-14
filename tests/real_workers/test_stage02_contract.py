import json

from real_worker_test_helpers import write_mp4
from real_stage02_test_helpers import (
    FakeDetectionAdapter,
    fake_detection,
    resource,
    service_with_stage01_stage02,
)


def test_detection_package_references_stage01_package(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="contract_ref", video_path=write_mp4(tmp_path / "tiny.mp4"))
    stage01 = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    stage02 = service.run_stage(run_id=run.run_id, stage_id="02_detection")
    content_hash = json.loads(
        (tmp_path / "packages" / stage02.package_path / "content_hash.json").read_text(encoding="utf-8")
    )["content_hash"]

    assert stage01.content_hash.startswith("sha256:")
    assert content_hash == stage02.content_hash


def test_stage02_does_not_receive_primary_video_directly(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="no_direct_video", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    package = service.run_stage(run_id=run.run_id, stage_id="02_detection")
    payload = json.loads(
        (tmp_path / "packages" / package.package_path / "outputs" / "detection_package.json").read_text(
            encoding="utf-8"
        )
    )

    assert "source_video" not in payload


def test_detection_rows_reference_valid_frame_checksums(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="frame_refs", video_path=write_mp4(tmp_path / "tiny.mp4"))
    stage01 = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    stage02 = service.run_stage(run_id=run.run_id, stage_id="02_detection")
    stage01_payload = json.loads(
        (tmp_path / "packages" / stage01.package_path / "outputs" / "video_index_package.json").read_text(
            encoding="utf-8"
        )
    )
    valid = {frame["frame_checksum"] for frame in stage01_payload["frames"]}
    rows = [
        json.loads(line)
        for line in (
            tmp_path / "packages" / stage02.package_path / "detections" / "detections.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]

    assert {row["frame_checksum"] for row in rows}.issubset(valid)


def test_detection_roles_do_not_include_tracking_identity(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="roles_stage02", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    package = service.run_stage(run_id=run.run_id, stage_id="02_detection")
    manifest = json.loads(
        (tmp_path / "packages" / package.package_path / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    roles = {item["semantic_role"] for item in manifest["artifacts"]}

    assert "tracking_manifest" not in roles
    assert "identity_manifest" not in roles

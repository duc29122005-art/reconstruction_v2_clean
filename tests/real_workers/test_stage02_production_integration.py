import json

import pytest

from real_worker_test_helpers import write_mp4
from real_stage02_test_helpers import (
    FakeDetectionAdapter,
    fake_detection,
    resource,
    service_with_stage01_stage02,
)


def test_modified_source_video_is_rejected(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    video = write_mp4(tmp_path / "tiny.mp4")
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="modified_source", video_path=video)
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    video.write_bytes(video.read_bytes() + b"mutation")

    with pytest.raises(ValueError, match="SOURCE_VIDEO_CHECKSUM"):
        service.run_stage(run_id=run.run_id, stage_id="02_detection")


def test_frame_checksum_mismatch_is_rejected(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="frame_mismatch", video_path=write_mp4(tmp_path / "tiny.mp4"))
    stage01 = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload_path = tmp_path / "packages" / stage01.package_path / "outputs" / "video_index_package.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["frames"][0]["frame_checksum"] = "sha256:" + "9" * 64
    payload_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="FRAME_CHECKSUM"):
        service.run_stage(run_id=run.run_id, stage_id="02_detection")


def test_single_frame_decode_failure_is_recorded(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 3)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="decode_unavailable", video_path=write_mp4(tmp_path / "tiny.mp4"))
    stage01 = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload_path = tmp_path / "packages" / stage01.package_path / "outputs" / "video_index_package.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["frames"][1]["decode_status"] = "decode_failed"
    payload_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    stage02 = service.run_stage(run_id=run.run_id, stage_id="02_detection")
    manifest = json.loads(
        (
            tmp_path / "packages" / stage02.package_path / "manifests" / "frame_detection_manifest.json"
        ).read_text(encoding="utf-8")
    )

    assert manifest["unavailable_frames"][0]["reason_code"] == "SYSTEM_FRAME_DECODE_FAILED"

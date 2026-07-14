import json

from real_worker_test_helpers import write_mp4
from real_stage02_test_helpers import (
    FakeDetectionAdapter,
    fake_detection,
    resource,
    service_with_stage01_stage02,
)


def test_small_face_detection_survives_invalid_embedding(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(size=60.0, embedding_valid=False),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="tiny_face", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    package = service.run_stage(run_id=run.run_id, stage_id="02_detection")

    rows = _rows(tmp_path, package.package_path)
    assert len(rows) == 4
    assert rows[0]["embedding_valid"] is False
    assert rows[0]["embedding_quality_reason"] == "QUALITY_FACE_TOO_SMALL_FOR_RELIABLE_EMBEDDING"


def test_embedding_invalidity_does_not_remove_detection(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(size=50.0, embedding_valid=False),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="invalid_embedding", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    package = service.run_stage(run_id=run.run_id, stage_id="02_detection")

    assert len(_rows(tmp_path, package.package_path)) == 4


def test_detection_and_embedding_thresholds_are_independent() -> None:
    detection = fake_detection(size=60.0, score=0.9, embedding_valid=False)

    assert detection.detection_valid is True
    assert detection.embedding_valid is False


def _rows(tmp_path, package_path):
    path = tmp_path / "packages" / package_path / "detections" / "detections.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

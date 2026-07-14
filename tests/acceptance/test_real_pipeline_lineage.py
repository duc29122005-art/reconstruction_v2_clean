import json

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage07
from real_worker_test_helpers import write_mp4


def test_stage07_region_lineage_reaches_source_video(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage07(tmp_path, adapter)
    run = service.create_run(run_id="lineage_probe", video_path=write_mp4(tmp_path / "tiny.mp4"))
    packages = {}
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch", "07_enhancement"):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)

    stage07_root = tmp_path / "packages" / packages["07_enhancement"].package_path
    region = _jsonl(stage07_root / "manifests" / "region_decision_manifest.jsonl")[0]
    stage06_root = tmp_path / "packages" / packages["06_original_branch"].package_path
    stage04_root = tmp_path / "packages" / packages["04_context_crops"].package_path
    stage02_root = tmp_path / "packages" / packages["02_detection"].package_path
    stage01_root = tmp_path / "packages" / packages["01_video_index"].package_path

    sequence = _jsonl(stage06_root / "manifests" / "ordered_frame_manifest.jsonl")
    crop_row = next(row for row in _jsonl(stage04_root / "manifests" / "crop_manifest.jsonl") if row["crop_id"] == sequence[region["sequence_index"]]["crop_id"])
    detection = next(row for row in _jsonl(stage02_root / "detections" / "detections.jsonl") if row["detection_id"] == crop_row["detection_id"])
    video_index = json.loads((stage01_root / "outputs" / "video_index_package.json").read_text())

    assert detection["frame_checksum"] == crop_row["frame_checksum"]
    assert video_index["source_video"]["checksum"] == run.primary_video.checksum


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


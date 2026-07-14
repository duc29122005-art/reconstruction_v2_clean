import json

import pytest

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage07
from real_worker_test_helpers import write_mp4


def _run_to_stage(tmp_path, through_stage):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage07(tmp_path, adapter)
    run = service.create_run(run_id=f"tamper_{through_stage}", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        if stage_id == through_stage:
            break
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    return service, run


def test_changed_selection_hash_breaks_stage06_lineage(tmp_path):
    service, run = _run_to_stage(tmp_path, "06_original_branch")
    stage05 = service.registry.get_package(run_id=run.run_id, stage_id="05_quality_selection", version=1)
    path = tmp_path / "packages" / stage05.package_path / "selections" / "reconstruction_selection.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LINEAGE_RECONSTRUCTION_SELECTION_HASH_MISMATCH"):
        service.run_stage(run_id=run.run_id, stage_id="06_original_branch")


def test_changed_sequence_hash_breaks_stage07_lineage(tmp_path):
    service, run = _run_to_stage(tmp_path, "done")
    stage06 = service.registry.get_package(run_id=run.run_id, stage_id="06_original_branch", version=1)
    path = tmp_path / "packages" / stage06.package_path / "manifests" / "ordered_frame_manifest.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LINEAGE_ORIGINAL_EVIDENCE_SEQUENCE_MISMATCH"):
        service.run_stage(run_id=run.run_id, stage_id="07_enhancement")


def test_modified_source_video_blocks_downstream_consumption(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage07(tmp_path, adapter)
    video = write_mp4(tmp_path / "tiny.mp4")
    run = service.create_run(run_id="source_tamper", video_path=video)
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    with video.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="LINEAGE_SOURCE_VIDEO_CHECKSUM_MISMATCH"):
        service.run_stage(run_id=run.run_id, stage_id="02_detection")


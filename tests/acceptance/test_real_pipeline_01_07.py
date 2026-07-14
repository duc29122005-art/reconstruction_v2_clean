import json

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage07
from real_worker_test_helpers import write_mp4


STAGES_01_07 = (
    "01_video_index",
    "02_detection",
    "03_tracking",
    "04_context_crops",
    "05_quality_selection",
    "06_original_branch",
    "07_enhancement",
)


def _run_01_07(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage07(tmp_path, adapter)
    run = service.create_run(run_id="acceptance_01_07", video_path=write_mp4(tmp_path / "tiny.mp4"))
    packages = {}
    for stage_id in STAGES_01_07:
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    return service, run, packages


def test_video_runs_through_real_stage_01_to_07(tmp_path):
    _, run, packages = _run_01_07(tmp_path)
    assert run.primary_video.checksum.startswith("sha256:")
    for stage_id, package in packages.items():
        root = tmp_path / "packages" / package.package_path
        assert package.stage_id == stage_id
        assert package.content_hash.startswith("sha256:")
        assert package.archive_hash.startswith("sha256:")
        assert (root / "SUCCESS").exists()
        assert (root / "artifact_manifest.json").exists()
        assert (root / "content_hash.json").exists()


def test_stage_01_to_07_lineage_links_reach_source_video(tmp_path):
    _, run, packages = _run_01_07(tmp_path)
    stage04 = tmp_path / "packages" / packages["04_context_crops"].package_path
    stage05 = tmp_path / "packages" / packages["05_quality_selection"].package_path
    stage06 = tmp_path / "packages" / packages["06_original_branch"].package_path
    stage07 = tmp_path / "packages" / packages["07_enhancement"].package_path

    crop_lineage = json.loads((stage04 / "manifests" / "source_lineage.json").read_text())
    selection_summary = json.loads((stage05 / "metrics" / "stage_selection_summary.json").read_text())
    original_lineage = json.loads((stage06 / "manifests" / "source_lineage.json").read_text())
    enhanced_lineage = json.loads((stage07 / "manifests" / "source_lineage.json").read_text())

    assert crop_lineage["source_video_checksum"] == run.primary_video.checksum
    assert original_lineage["reconstruction_selection_hash"] == selection_summary["reconstruction_selection_hash"]
    assert enhanced_lineage["stage06"]["content_hash"] == packages["06_original_branch"].content_hash
    assert enhanced_lineage["enhancement_source"] == "original_stage04_face_crop"
    assert enhanced_lineage["replaces_original_evidence"] is False


def test_stage07_keeps_stage06_ordered_frame_manifest_hash(tmp_path):
    _, _, packages = _run_01_07(tmp_path)
    stage06 = tmp_path / "packages" / packages["06_original_branch"].package_path
    stage07 = tmp_path / "packages" / packages["07_enhancement"].package_path
    original_summary = json.loads((stage06 / "manifests" / "ordered_frame_manifest_summary.json").read_text())
    enhanced_lineage = json.loads((stage07 / "manifests" / "source_lineage.json").read_text())
    assert enhanced_lineage["ordered_frame_manifest_hash"] == original_summary["ordered_frame_manifest_hash"]


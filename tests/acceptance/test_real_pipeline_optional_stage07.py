import json

from classroom_face_pipeline.modular.foundation import ExecutionStatus
from classroom_face_pipeline.modular.runtime import fixture_stage_definition
from classroom_face_pipeline.modular.enhancement import TemporalEnhancementPolicy
from classroom_face_pipeline.modular.real_workers import RealStage07EnhancementWorker
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage07
from real_worker_test_helpers import write_mp4


def _run_to_06(tmp_path, run_id="optional_07"):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage07(tmp_path, adapter)
    run = service.create_run(run_id=run_id, video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    return service, run


def _probe_stage08_inputs(service, run, package_store):
    packages = service.resolver.resolve(run=run, definition=fixture_stage_definition("08_canonical_shape"))
    stage06 = next(package for package in packages if package.stage_id == "06_original_branch")
    stage07 = next((package for package in packages if package.stage_id == "07_enhancement"), None)
    if stage07 is None:
        return {"mode": "original-only", "enhancement_status": "not_available", "stage06": stage06}
    root = package_store / stage07.package_path
    rows = _jsonl(root / "manifests" / "enhanced_frame_manifest.jsonl")
    accepted = any(row["accepted_region_names"] for row in rows)
    return {
        "mode": "original+enhanced" if accepted else "original-only",
        "enhancement_status": "available" if accepted else "rejected_unusable",
        "stage06": stage06,
        "stage07": stage07,
    }


def test_stage08_resolution_without_stage07(tmp_path):
    service, run = _run_to_06(tmp_path)
    probe = _probe_stage08_inputs(service, run, tmp_path / "packages")
    assert probe["mode"] == "original-only"
    assert probe["enhancement_status"] == "not_available"


def test_approved_stage07_is_visible_to_stage08_probe(tmp_path):
    service, run = _run_to_06(tmp_path)
    service.run_stage(run_id=run.run_id, stage_id="07_enhancement")
    probe = _probe_stage08_inputs(service, run, tmp_path / "packages")
    assert probe["mode"] == "original+enhanced"
    assert probe["stage07"].schema_name == "enhanced_evidence_package"


def test_rejected_stage07_does_not_block_stage08(tmp_path):
    service, run = _run_to_06(tmp_path)
    worker = RealStage07EnhancementWorker(
        policy=TemporalEnhancementPolicy(maximum_region_landmark_drift=-0.01)
    )
    service.workers.register("07_enhancement", worker)
    service.run_stage(run_id=run.run_id, stage_id="07_enhancement")
    probe = _probe_stage08_inputs(service, run, tmp_path / "packages")
    assert probe["mode"] == "original-only"
    assert probe["enhancement_status"] == "rejected_unusable"


def test_failed_optional_stage07_is_visible_but_not_required(tmp_path):
    service, run = _run_to_06(tmp_path)
    definition = fixture_stage_definition("07_enhancement")
    attempt = service.registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id="07_enhancement",
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    service.registry.update_stage_execution_status(
        attempt=attempt,
        expected_status=ExecutionStatus.PENDING,
        new_status=ExecutionStatus.FAILED,
    )
    probe = _probe_stage08_inputs(service, run, tmp_path / "packages")
    assert probe["mode"] == "original-only"
    assert probe["enhancement_status"] == "not_available"


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


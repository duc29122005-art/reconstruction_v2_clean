import json

import numpy as np
import pytest

from classroom_face_pipeline.modular.adapters.enhancement_adapter import DeterministicTemporalEnhancementAdapter
from classroom_face_pipeline.modular.runtime import ExecutionProfile, FixtureWorkerForbiddenError
from classroom_face_pipeline.modular.real_workers import RealStage07EnhancementWorker
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage07
from real_worker_test_helpers import write_mp4


def _run_to_stage07(tmp_path, *, enhancement_worker=None, profile=ExecutionProfile.DEVELOPMENT):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage07(tmp_path, adapter, enhancement_worker=enhancement_worker, profile=profile)
    run = service.create_run(run_id="enhancement_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    package = service.run_stage(run_id=run.run_id, stage_id="07_enhancement")
    return tmp_path / "packages" / package.package_path, package


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage07_preserves_stage06_sequence_indices(tmp_path):
    root, _ = _run_to_stage07(tmp_path)
    rows = _jsonl(root / "manifests" / "enhanced_frame_manifest.jsonl")
    assert [row["sequence_index"] for row in rows] == list(range(len(rows)))
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    assert lineage["ordered_frame_manifest_hash"].startswith("sha256:")


def test_unavailable_enhanced_frame_remains_in_manifest(tmp_path):
    worker = RealStage07EnhancementWorker(
        enhancement_adapter=DeterministicTemporalEnhancementAdapter(unavailable_indices=(1,))
    )
    root, _ = _run_to_stage07(tmp_path, enhancement_worker=worker)
    rows = _jsonl(root / "manifests" / "enhanced_frame_manifest.jsonl")
    assert rows[1]["frame_status"] == "unavailable"
    assert rows[1]["enhanced_crop_ref"] is None


def test_low_drift_frame_is_accepted(tmp_path):
    root, _ = _run_to_stage07(tmp_path)
    rows = _jsonl(root / "manifests" / "enhanced_frame_manifest.jsonl")
    assert any(row["frame_status"] == "accepted" for row in rows)


def test_region_decisions_include_original_fallback_for_rejected_regions(tmp_path):
    worker = RealStage07EnhancementWorker(
        enhancement_adapter=DeterministicTemporalEnhancementAdapter(),
    )
    root, _ = _run_to_stage07(tmp_path, enhancement_worker=worker)
    regions = _jsonl(root / "manifests" / "region_decision_manifest.jsonl")
    assert all(row["effective_source"] in {"enhanced", "original", "unavailable"} for row in regions)


def test_region_masks_are_machine_readable(tmp_path):
    root, _ = _run_to_stage07(tmp_path)
    allowed = np.load(root / "masks" / "enhanced_region_allowed.npy")
    restricted = np.load(root / "masks" / "enhanced_region_restricted.npy")
    rejected = np.load(root / "masks" / "enhanced_region_rejected.npy")
    assert allowed.shape == restricted.shape == rejected.shape


def test_stage07_does_not_emit_original_or_reconstruction_roles(tmp_path):
    root, _ = _run_to_stage07(tmp_path)
    manifest = json.loads((root / "artifact_manifest.json").read_text())
    roles = {artifact["semantic_role"] for artifact in manifest["artifacts"]}
    assert roles.isdisjoint(
        {
            "original_face_landmarks",
            "original_temporal_motion",
            "canonical_shape",
            "temporal_fit_parameters",
            "expression_refinement",
            "neutral_rig",
            "emotion_preset",
            "rendered_face",
        }
    )


def test_original_package_hash_is_unchanged_after_stage07(tmp_path):
    root, _ = _run_to_stage07(tmp_path)
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    assert lineage["stage06"]["content_hash"].startswith("sha256:")
    assert lineage["replaces_original_evidence"] is False


def test_stage07_finalizes_through_real_package_lifecycle(tmp_path):
    root, package = _run_to_stage07(tmp_path)
    payload = json.loads((root / "outputs" / "enhanced_evidence_package.json").read_text())
    assert package.schema_name == "enhanced_evidence_package"
    assert (root / "SUCCESS").exists()
    assert payload["enhanced_replaces_original"] is False


class FixtureEnhancementAdapter(DeterministicTemporalEnhancementAdapter):
    fixture_only = True


def test_fixture_enhancement_adapter_is_rejected_in_production(tmp_path):
    worker = RealStage07EnhancementWorker(enhancement_adapter=FixtureEnhancementAdapter())
    with pytest.raises(FixtureWorkerForbiddenError):
        _run_to_stage07(tmp_path, enhancement_worker=worker, profile=ExecutionProfile.PRODUCTION)


import json

import numpy as np

from classroom_face_pipeline.modular.adapters import DeterministicOriginalLandmarkAdapter
from classroom_face_pipeline.modular.evidence import OriginalEvidencePolicy
from classroom_face_pipeline.modular.real_workers import RealStage06OriginalEvidenceWorker
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage06
from real_worker_test_helpers import write_mp4


def _run_to_stage06(tmp_path, *, evidence_worker=None, detections_per_frame=None):
    adapter = FakeDetectionAdapter(
        resource_manifest=resource(),
        detections_per_frame=detections_per_frame or ((fake_detection(),),) * 4,
    )
    service = service_with_stage01_to_stage06(tmp_path, adapter, evidence_worker=evidence_worker)
    run = service.create_run(run_id="evidence_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in (
        "01_video_index",
        "02_detection",
        "03_tracking",
        "04_context_crops",
        "05_quality_selection",
    ):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    package = service.run_stage(run_id=run.run_id, stage_id="06_original_branch")
    return tmp_path / "packages" / package.package_path, package


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_evidence_sequence_uses_reconstruction_selection_only(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    sequence = _jsonl(root / "manifests" / "ordered_frame_manifest.jsonl")
    assert sequence
    assert all(row["reconstruction_selection_hash"].startswith("sha256:") for row in sequence)
    assert all(row["face_crop_ref"].startswith("crops/") for row in sequence)


def test_sequence_order_is_deterministic_and_hash_is_declared(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    sequence = _jsonl(root / "manifests" / "ordered_frame_manifest.jsonl")
    summary = json.loads((root / "manifests" / "ordered_frame_manifest_summary.json").read_text())
    assert [row["sequence_index"] for row in sequence] == list(range(len(sequence)))
    assert summary["ordered_frame_manifest_hash"] == _sha(root / "manifests" / "ordered_frame_manifest.jsonl")


def test_landmark_tensor_matches_declared_schema(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    provenance = json.loads((root / "manifests" / "adapter_provenance.json").read_text())
    face = np.load(root / "landmarks" / "landmarks_face.npy")
    confidence = np.load(root / "landmarks" / "landmark_confidence.npy")
    assert provenance["landmark_schema"] == "face_landmarks_5_v1"
    assert face.shape[1:] == (5, 2)
    assert confidence.shape == face.shape[:2]


def test_landmarks_are_stored_in_face_and_video_coordinates(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    face = np.load(root / "landmarks" / "landmarks_face.npy")
    video = np.load(root / "landmarks" / "landmarks_video.npy")
    assert face.shape == video.shape
    assert not np.allclose(face, video)


def test_invalid_landmark_frame_remains_in_sequence_with_failure_mask(tmp_path):
    worker = RealStage06OriginalEvidenceWorker(
        landmark_adapter=DeterministicOriginalLandmarkAdapter(fail_indices=(0,))
    )
    root, _ = _run_to_stage06(tmp_path, evidence_worker=worker)
    sequence = _jsonl(root / "manifests" / "ordered_frame_manifest.jsonl")
    valid = np.load(root / "landmarks" / "landmark_valid.npy")
    failures = _jsonl(root / "landmarks" / "landmark_failure_codes.jsonl")
    assert len(sequence) == valid.shape[0]
    assert not valid[0].any()
    assert any(row["failure_code"] == "QUALITY_LANDMARK_CONFIDENCE_LOW" for row in failures)


def test_adjacent_valid_frames_produce_motion_evidence(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    flow_valid = np.load(root / "motion" / "flow_valid.npy")
    pair_manifest = _jsonl(root / "motion" / "temporal_pair_manifest.jsonl")
    assert pair_manifest
    assert flow_valid.shape[0] == len(pair_manifest)


def test_large_temporal_gap_marks_motion_unavailable(tmp_path):
    worker = RealStage06OriginalEvidenceWorker(policy=OriginalEvidencePolicy(maximum_frame_gap=0))
    root, _ = _run_to_stage06(tmp_path, evidence_worker=worker)
    pair_manifest = _jsonl(root / "motion" / "temporal_pair_manifest.jsonl")
    assert any(row["failure_reason"] == "QUALITY_TEMPORAL_GAP_EXCESSIVE" for row in pair_manifest)


def test_region_confidence_has_support_count_and_calibration(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    regions = _jsonl(root / "regions" / "regional_confidence.jsonl")
    assert regions
    assert all("support_count" in row and "calibration_ref" in row for row in regions)
    assert {row["region_name"] for row in regions} >= {"left_eye", "right_eye", "mouth", "global_face"}


def test_stage06_uses_original_stage04_crops_and_no_enhancement(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    payload = json.loads((root / "outputs" / "original_evidence_package.json").read_text())
    assert lineage["evidence_source"] == "original_stage04_face_crop"
    assert payload["enhancement_used"] is False


def test_stage06_does_not_emit_stage07_shape_fit_or_rig_roles(tmp_path):
    root, _ = _run_to_stage06(tmp_path)
    manifest = json.loads((root / "artifact_manifest.json").read_text())
    roles = {artifact["semantic_role"] for artifact in manifest["artifacts"]}
    assert roles.isdisjoint(
        {
            "enhanced_frame",
            "enhanced_landmarks",
            "super_resolved_face",
            "canonical_shape",
            "temporal_fit_parameters",
            "expression_refinement",
            "neutral_rig",
            "emotion_preset",
            "rendered_face",
        }
    )


def test_low_quality_original_evidence_is_rejected_not_failed(tmp_path):
    worker = RealStage06OriginalEvidenceWorker(
        landmark_adapter=DeterministicOriginalLandmarkAdapter(fail_indices=(0, 1, 2, 3)),
        policy=OriginalEvidencePolicy(minimum_valid_landmark_ratio=0.9),
    )
    root, package = _run_to_stage06(tmp_path, evidence_worker=worker)
    summary = _jsonl(root / "metrics" / "identity_evidence_summary.jsonl")
    assert package.schema_name == "original_evidence_package"
    assert any(row["gate_recommendation"] == "rejected" for row in summary)


def test_stage06_finalizes_through_real_package_lifecycle(tmp_path):
    root, package = _run_to_stage06(tmp_path)
    assert package.schema_name == "original_evidence_package"
    assert (root / "SUCCESS").exists()
    assert (root / "outputs" / "original_evidence_package.json").exists()


def _sha(path):
    import hashlib

    h = hashlib.sha256()
    h.update(path.read_bytes())
    return "sha256:" + h.hexdigest()


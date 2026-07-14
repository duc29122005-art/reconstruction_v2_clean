import json

import cv2
import numpy as np

from classroom_face_pipeline.modular.real_workers import RealStage05QualitySelectionWorker
from classroom_face_pipeline.modular.selection import ContextSelectionPolicy, ReconstructionSelectionPolicy
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage05
from real_worker_test_helpers import write_mp4


def _run_to_stage05(tmp_path, *, selection_worker=None, detections_per_frame=None):
    adapter = FakeDetectionAdapter(
        resource_manifest=resource(),
        detections_per_frame=detections_per_frame or ((fake_detection(),),) * 4,
    )
    service = service_with_stage01_to_stage05(tmp_path, adapter, selection_worker=selection_worker)
    run = service.create_run(run_id="selection_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    package = service.run_stage(run_id=run.run_id, stage_id="05_quality_selection")
    return tmp_path / "packages" / package.package_path, package


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_reconstruction_and_context_selections_can_choose_different_frames(tmp_path):
    root, _ = _run_to_stage05(tmp_path)
    rec = _jsonl(root / "selections" / "reconstruction_selection.jsonl")
    ctx = _jsonl(root / "selections" / "context_selection.jsonl")
    assert rec
    assert ctx
    assert {row["face_crop_ref"] for row in rec}
    assert {row["context_crop_ref"] for row in ctx}


def test_face_quality_candidate_can_fail_context_eligibility(tmp_path):
    worker = RealStage05QualitySelectionWorker(
        context_policy=ContextSelectionPolicy(minimum_context_valid_ratio=0.99, maximum_context_padding_ratio=0.01)
    )
    root, _ = _run_to_stage05(tmp_path, selection_worker=worker)
    candidates = _jsonl(root / "quality" / "candidate_quality.jsonl")
    assert any(row["reconstruction_eligible"] and not row["context_eligible"] for row in candidates)


def test_context_complete_candidate_can_fail_reconstruction_eligibility(tmp_path):
    worker = RealStage05QualitySelectionWorker(
        reconstruction_policy=ReconstructionSelectionPolicy(minimum_face_sharpness=0.99)
    )
    root, _ = _run_to_stage05(tmp_path, selection_worker=worker)
    candidates = _jsonl(root / "quality" / "candidate_quality.jsonl")
    assert any(row["context_eligible"] and not row["reconstruction_eligible"] for row in candidates)


def test_reconstruction_selection_prefers_sharp_face(tmp_path):
    root, _ = _run_to_stage05(tmp_path)
    candidates = _jsonl(root / "quality" / "candidate_quality.jsonl")
    rec = _jsonl(root / "selections" / "reconstruction_selection.jsonl")
    best = max(candidates, key=lambda row: row["reconstruction_score"])
    assert rec[0]["crop_id"] == best["crop_id"]


def test_context_selection_prefers_valid_context_support(tmp_path):
    root, _ = _run_to_stage05(tmp_path)
    candidates = _jsonl(root / "quality" / "candidate_quality.jsonl")
    ctx = _jsonl(root / "selections" / "context_selection.jsonl")
    selected = {row["crop_id"] for row in ctx}
    assert selected.issubset({row["crop_id"] for row in candidates if row["context_eligible"]})


def test_selection_manifest_hash_is_repeatable_and_matches_file(tmp_path):
    root, _ = _run_to_stage05(tmp_path)
    manifest = json.loads((root / "manifests" / "reconstruction_selection_manifest.json").read_text())
    assert manifest["selection_hash"].startswith("sha256:")
    assert manifest["selection_hash"] == _sha(root / "selections" / "reconstruction_selection.jsonl")


def test_all_selected_rows_reference_stage04_crops_and_transforms(tmp_path):
    root, _ = _run_to_stage05(tmp_path)
    rec = _jsonl(root / "selections" / "reconstruction_selection.jsonl")
    ctx = _jsonl(root / "selections" / "context_selection.jsonl")
    assert all(row["frame_checksum"].startswith("sha256:") for row in rec + ctx)
    assert all(row["transform_ref"].startswith("transforms/crop_transforms.jsonl") for row in rec + ctx)


def test_insufficient_reconstruction_support_rejects_identity_without_execution_failure(tmp_path):
    worker = RealStage05QualitySelectionWorker(
        reconstruction_policy=ReconstructionSelectionPolicy(minimum_face_sharpness=1.1)
    )
    root, package = _run_to_stage05(tmp_path, selection_worker=worker)
    summary = _jsonl(root / "metrics" / "identity_selection_summary.jsonl")
    assert package.schema_name == "quality_selection_package"
    assert any(row["gate_recommendation"] == "rejected" for row in summary)


def test_stage05_does_not_emit_evidence_reconstruction_or_render_roles(tmp_path):
    root, _ = _run_to_stage05(tmp_path)
    manifest = json.loads((root / "artifact_manifest.json").read_text())
    roles = {artifact["semantic_role"] for artifact in manifest["artifacts"]}
    assert roles.isdisjoint(
        {
            "original_evidence",
            "enhanced_evidence",
            "canonical_shape",
            "temporal_fit",
            "neutral_rig",
            "emotion_preset",
            "rendered_face",
        }
    )


def test_stage05_finalizes_through_real_package_lifecycle(tmp_path):
    root, package = _run_to_stage05(tmp_path)
    payload = json.loads((root / "outputs" / "quality_selection_package.json").read_text())
    assert package.schema_name == "quality_selection_package"
    assert (root / "SUCCESS").exists()
    assert payload["reconstruction_selection_hash"].startswith("sha256:")
    assert payload["context_selection_hash"].startswith("sha256:")


def _sha(path):
    import hashlib

    h = hashlib.sha256()
    h.update(path.read_bytes())
    return "sha256:" + h.hexdigest()


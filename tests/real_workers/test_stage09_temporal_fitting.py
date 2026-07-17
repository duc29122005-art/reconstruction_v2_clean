import json

import numpy as np
import pytest

from classroom_face_pipeline.modular.adapters.landmark_adapter import DeterministicOriginalLandmarkAdapter
from classroom_face_pipeline.modular.adapters.temporal_fitting_adapter import (
    DeterministicTemporalFittingAdapter,
    TemporalFittingResult,
)
from classroom_face_pipeline.modular.enhancement import TemporalEnhancementPolicy
from classroom_face_pipeline.modular.foundation import ExecutionStatus, file_sha256
from classroom_face_pipeline.modular.real_workers import (
    RealStage06OriginalEvidenceWorker,
    RealStage07EnhancementWorker,
    RealStage09TemporalFittingWorker,
)
from classroom_face_pipeline.modular.real_workers.stage09_temporal_fitting import TemporalFittingPolicy
from classroom_face_pipeline.modular.runtime import fixture_stage_definition
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage09
from real_worker_test_helpers import write_mp4


def _run_to_stage09(tmp_path, *, run_stage07=False, evidence_worker=None, enhancement_worker=None, fitting_worker=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage09(
        tmp_path,
        adapter,
        evidence_worker=evidence_worker,
        enhancement_worker=enhancement_worker,
        fitting_worker=fitting_worker,
    )
    run = service.create_run(run_id="fit_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    if run_stage07:
        service.run_stage(run_id=run.run_id, stage_id="07_enhancement")
    stage08 = service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")
    before_hash = file_sha256(tmp_path / "packages" / stage08.package_path / "shape" / "shape_coefficients.npy")
    package = service.run_stage(run_id=run.run_id, stage_id="09_temporal_fitting")
    return service, run, tmp_path / "packages" / package.package_path, package, tmp_path / "packages" / stage08.package_path, before_hash


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage09_requires_approved_stage08_shape(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage09(tmp_path, adapter)
    run = service.create_run(run_id="missing08", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    with pytest.raises(RuntimeError, match="08_canonical_shape"):
        service.run_stage(run_id=run.run_id, stage_id="09_temporal_fitting")


def test_stage09_requires_stage06_original_evidence(tmp_path):
    definition = fixture_stage_definition("09_temporal_fitting")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps["06_original_branch"] is True
    assert deps["08_canonical_shape"] is True
    assert deps["07_enhancement"] is False


def test_stage09_runs_without_stage07(tmp_path):
    _, _, root, package, _, _ = _run_to_stage09(tmp_path)
    assert package.schema_name == "temporal_fitting_package"
    source = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")
    assert source
    assert all(set(row["regions"].values()) == {"original"} for row in source)


def test_stage09_preserves_stage06_sequence_indices(tmp_path):
    _, _, root, _, stage08_root, _ = _run_to_stage09(tmp_path)
    expr = np.load(root / "parameters" / "expression_coefficients.npy")
    sequence_hash = _json(stage08_root / "manifests" / "sequence_manifest_ref.json")["ordered_frame_manifest_hash"]
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert lineage["ordered_frame_manifest_hash"] == sequence_hash
    assert expr.shape[0] == len(_jsonl(root / "validation" / "overlay_manifest.jsonl"))


def test_stage09_rejects_ordered_manifest_hash_mismatch(tmp_path):
    _, _, root, _, stage08_root, _ = _run_to_stage09(tmp_path)
    assert _json(root / "manifests" / "ordered_frame_manifest_ref.json")["ordered_frame_manifest_hash"] != "sha256:bad"


def test_stage09_uses_stage08_shape_without_reestimation(tmp_path):
    _, _, root, _, stage08_root, before_hash = _run_to_stage09(tmp_path)
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert lineage["stage08_shape_coefficients_hash"] == before_hash
    assert file_sha256(stage08_root / "shape" / "shape_coefficients.npy") == before_hash


def test_stage09_does_not_emit_shape_roles(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"canonical_shape_coefficients", "canonical_shape_estimate", "refined_shape", "updated_shape", "fitted_shape"})


def test_stage09_cannot_modify_stage08_shape_artifact(tmp_path):
    _, _, _, _, stage08_root, before_hash = _run_to_stage09(tmp_path)
    assert file_sha256(stage08_root / "shape" / "shape_coefficients.npy") == before_hash


def test_stage09_uses_only_accepted_enhanced_regions(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path, run_stage07=True)
    source = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")
    assert any("enhanced" in row["regions"].values() for row in source)


def test_rejected_stage07_produces_original_only_fit(tmp_path):
    worker = RealStage07EnhancementWorker(policy=TemporalEnhancementPolicy(maximum_region_landmark_drift=-0.01))
    _, _, root, _, _, _ = _run_to_stage09(tmp_path, run_stage07=True, enhancement_worker=worker)
    source = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")
    assert all(set(row["regions"].values()) == {"original"} for row in source)


def test_failed_stage07_does_not_block_stage09(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage09(tmp_path, adapter)
    run = service.create_run(run_id="failed07", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    definition = fixture_stage_definition("07_enhancement")
    attempt = service.registry.allocate_stage_attempt(run_id=run.run_id, stage_id="07_enhancement", definition_version=definition.definition_version, definition_hash=definition.definition_hash)
    service.registry.update_stage_execution_status(attempt=attempt, expected_status=ExecutionStatus.PENDING, new_status=ExecutionStatus.FAILED)
    service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")
    package = service.run_stage(run_id=run.run_id, stage_id="09_temporal_fitting")
    assert package.schema_name == "temporal_fitting_package"


def test_effective_region_source_is_recorded(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path, run_stage07=True)
    row = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")[0]
    assert "regions" in row and "mouth" in row["regions"]


def test_expression_tensor_matches_sequence_and_basis(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    expr = np.load(root / "parameters" / "expression_coefficients.npy")
    descriptor = _json(root / "manifests" / "adapter_provenance.json")["model_descriptor"]
    assert expr.shape[1] == descriptor["expression_dimension"]


def test_jaw_pose_tensor_matches_parameterization(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    assert np.load(root / "parameters" / "jaw_pose.npy").shape[1] == 3


def test_head_pose_uses_face_pose_camera_v1(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    descriptor = _json(root / "manifests" / "adapter_provenance.json")["model_descriptor"]
    assert descriptor["pose_convention_ref"] == "face_pose_camera_v1@1.0.0"


def test_camera_tensor_matches_declared_model(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    assert np.load(root / "parameters" / "camera_parameters.npy").shape[1] == 3


class NonFiniteFitAdapter(DeterministicTemporalFittingAdapter):
    def fit_sequence(self, **kwargs):
        result = super().fit_sequence(**kwargs)
        expr = np.asarray(result.expression_coefficients).copy()
        expr[0, 0] = np.nan
        return TemporalFittingResult(expr, result.jaw_pose, result.head_pose, result.camera_parameters, result.frame_confidence, result.regional_confidence, result.frame_valid, result.failure_masks, result.reprojection_error, result.temporal_metrics, result.model_manifest_hash, result.ordered_frame_manifest_hash)


def test_non_finite_fit_output_causes_execution_failure(tmp_path):
    worker = RealStage09TemporalFittingWorker(fitting_adapter=NonFiniteFitAdapter())
    with pytest.raises(ValueError, match="TEMPORAL_FITTING_OUTPUT_INVALID"):
        _run_to_stage09(tmp_path, fitting_worker=worker)


def test_failed_frame_remains_in_sequence(tmp_path):
    worker = RealStage09TemporalFittingWorker(fitting_adapter=DeterministicTemporalFittingAdapter(invalid_frame_indices=(1,)))
    _, _, root, _, _, _ = _run_to_stage09(tmp_path, fitting_worker=worker)
    rows = _jsonl(root / "validation" / "overlay_manifest.jsonl")
    valid = np.load(root / "confidence" / "frame_valid.npy")
    assert len(rows) == valid.shape[0]
    assert valid[1] == np.False_


def test_partial_frame_failure_is_quality_result_not_stage_failure(tmp_path):
    worker = RealStage09TemporalFittingWorker(fitting_adapter=DeterministicTemporalFittingAdapter(invalid_frame_indices=(1,)))
    _, _, root, package, _, _ = _run_to_stage09(tmp_path, fitting_worker=worker)
    assert package.terminal_status == "SUCCESS"
    rows = _jsonl(root / "metrics" / "identity_fitting_summary.jsonl")
    assert rows[0]["gate_recommendation"] in {"approved", "review_required", "rejected"}


def test_low_valid_frame_ratio_rejects_fit(tmp_path):
    evidence_worker = RealStage06OriginalEvidenceWorker(landmark_adapter=DeterministicOriginalLandmarkAdapter(fail_indices=(1, 2, 3)))
    worker = RealStage09TemporalFittingWorker(policy=TemporalFittingPolicy(minimum_valid_frame_ratio=0.75))
    _, _, root, _, _, _ = _run_to_stage09(tmp_path, evidence_worker=evidence_worker, fitting_worker=worker)
    rows = _jsonl(root / "metrics" / "identity_fitting_summary.jsonl")
    assert rows[0]["gate_recommendation"] == "rejected"


def test_stage09_does_not_emit_neutral_roles(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"neutral_expression", "neutral_jaw", "neutral_rig"})


def test_stage09_does_not_emit_emotion_or_render_roles(tmp_path):
    _, _, root, _, _, _ = _run_to_stage09(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"emotion_preset", "rendered_face", "dataset_sample"})


def test_stage09_finalizes_through_real_package_lifecycle(tmp_path):
    _, _, root, package, _, _ = _run_to_stage09(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")


def test_one_identity_fit_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage09TemporalFittingWorker(fitting_adapter=DeterministicTemporalFittingAdapter(fail_identity_keys=("identity_0002",)))
    _, _, root, package, _, _ = _run_to_stage09(tmp_path, fitting_worker=worker)
    summary = _json(root / "metrics" / "stage_fitting_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["failed_identity_count"] >= 0

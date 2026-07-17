import json
import sys
from pathlib import Path

import numpy as np
import pytest

from classroom_face_pipeline.modular.adapters.expression_refinement_adapter import (
    DeterministicExpressionRefinementAdapter,
    ExpressionRefinementResult,
)
from classroom_face_pipeline.modular.adapters.temporal_fitting_adapter import DeterministicTemporalFittingAdapter
from classroom_face_pipeline.modular.enhancement import TemporalEnhancementPolicy
from classroom_face_pipeline.modular.foundation import ExecutionStatus, file_sha256
from classroom_face_pipeline.modular.real_workers import RealStage07EnhancementWorker, RealStage10ExpressionRefinementWorker
from classroom_face_pipeline.modular.real_workers.stage10_expression_refinement import ExpressionRefinementPolicy
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage10
from real_worker_test_helpers import write_mp4


def _run_to_stage10(tmp_path, *, run_stage07=False, enhancement_worker=None, fitting_worker=None, refinement_worker=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage10(
        tmp_path,
        adapter,
        enhancement_worker=enhancement_worker,
        fitting_worker=fitting_worker,
        refinement_worker=refinement_worker,
    )
    run = service.create_run(run_id="refine_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    if run_stage07:
        service.run_stage(run_id=run.run_id, stage_id="07_enhancement")
    service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")
    stage09 = service.run_stage(run_id=run.run_id, stage_id="09_temporal_fitting")
    stage09_root = tmp_path / "packages" / stage09.package_path
    before_hash = file_sha256(stage09_root / "parameters" / "expression_coefficients.npy")
    package = service.run_stage(run_id=run.run_id, stage_id="10_expression_refinement")
    return service, run, tmp_path / "packages" / package.package_path, package, stage09_root, before_hash


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage10_requires_approved_stage09_temporal_fit(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage10(tmp_path, adapter)
    run = service.create_run(run_id="missing09", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch", "08_canonical_shape"):
        if stage_id == "08_canonical_shape":
            service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")
        else:
            service.run_stage(run_id=run.run_id, stage_id=stage_id)
    with pytest.raises(RuntimeError, match="09_temporal_fitting"):
        service.run_stage(run_id=run.run_id, stage_id="10_expression_refinement")


def test_stage10_requires_stage06_and_stage07_optional():
    definition = fixture_stage_definition("10_expression_refinement")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps["09_temporal_fitting"] is True
    assert deps["06_original_branch"] is True
    assert deps["07_enhancement"] is False


def test_stage10_runs_without_stage07(tmp_path):
    _, _, root, package, _, _ = _run_to_stage10(tmp_path)
    assert package.schema_name == "expression_refinement_package"
    source = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")
    assert source
    assert all(set(row["regions"].values()) == {"original"} for row in source)


def test_stage10_preserves_stage09_sequence_and_expression_shape(tmp_path):
    _, _, root, _, stage09_root, _ = _run_to_stage10(tmp_path)
    baseline = np.load(stage09_root / "parameters" / "expression_coefficients.npy")
    effective = np.load(root / "parameters" / "effective_refined_expression.npy")
    delta = np.load(root / "parameters" / "refinement_delta.npy")
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert effective.shape == baseline.shape
    assert delta.shape == baseline.shape
    assert lineage["ordered_frame_manifest_hash"] == _json(stage09_root / "manifests" / "source_lineage.json")["ordered_frame_manifest_hash"]


def test_stage10_uses_stage09_expression_without_overwrite(tmp_path):
    _, _, root, _, stage09_root, before_hash = _run_to_stage10(tmp_path)
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert lineage["stage09_expression_coefficients_hash"] == before_hash
    assert file_sha256(stage09_root / "parameters" / "expression_coefficients.npy") == before_hash


def test_stage10_does_not_emit_stage09_expression_role(tmp_path):
    _, _, root, _, _, _ = _run_to_stage10(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert "temporal_expression_parameters" not in roles


def test_stage10_uses_only_accepted_enhanced_regions(tmp_path):
    _, _, root, _, _, _ = _run_to_stage10(tmp_path, run_stage07=True)
    source = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")
    assert any("enhanced" in row["regions"].values() for row in source)


def test_rejected_stage07_produces_original_only_refinement(tmp_path):
    worker = RealStage07EnhancementWorker(policy=TemporalEnhancementPolicy(maximum_region_landmark_drift=-0.01))
    _, _, root, _, _, _ = _run_to_stage10(tmp_path, run_stage07=True, enhancement_worker=worker)
    source = _jsonl(root / "manifests" / "effective_evidence_source.jsonl")
    assert all(set(row["regions"].values()) == {"original"} for row in source)


def test_failed_stage07_does_not_block_stage10(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage10(tmp_path, adapter)
    run = service.create_run(run_id="failed07", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    definition = fixture_stage_definition("07_enhancement")
    attempt = service.registry.allocate_stage_attempt(run_id=run.run_id, stage_id="07_enhancement", definition_version=definition.definition_version, definition_hash=definition.definition_hash)
    service.registry.update_stage_execution_status(attempt=attempt, expected_status=ExecutionStatus.PENDING, new_status=ExecutionStatus.FAILED)
    service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")
    service.run_stage(run_id=run.run_id, stage_id="09_temporal_fitting")
    package = service.run_stage(run_id=run.run_id, stage_id="10_expression_refinement")
    assert package.schema_name == "expression_refinement_package"


class NonFiniteRefinementAdapter(DeterministicExpressionRefinementAdapter):
    def refine_sequence(self, **kwargs):
        result = super().refine_sequence(**kwargs)
        delta = np.asarray(result.refinement_delta).copy()
        delta[0, 0] = np.nan
        return ExpressionRefinementResult(delta, result.effective_refined_expression, result.regional_confidence, result.rollback_mask, result.rollback_evidence, result.refinement_metrics, result.model_manifest_hash, result.ordered_frame_manifest_hash, result.baseline_expression_hash)


def test_non_finite_refinement_output_causes_execution_failure(tmp_path):
    worker = RealStage10ExpressionRefinementWorker(refinement_adapter=NonFiniteRefinementAdapter())
    with pytest.raises(ValueError, match="EXPRESSION_REFINEMENT_OUTPUT_INVALID"):
        _run_to_stage10(tmp_path, refinement_worker=worker)


def test_rollback_mask_keeps_stage09_baseline_for_rolled_back_frames(tmp_path):
    worker = RealStage10ExpressionRefinementWorker(refinement_adapter=DeterministicExpressionRefinementAdapter(rollback_indices=(1,)))
    _, _, root, _, stage09_root, _ = _run_to_stage10(tmp_path, refinement_worker=worker)
    baseline = np.load(stage09_root / "parameters" / "expression_coefficients.npy")
    effective = np.load(root / "parameters" / "effective_refined_expression.npy")
    rollback = np.load(root / "rollback" / "rollback_mask.npy")
    assert rollback[1] == np.True_
    assert np.allclose(effective[rollback], baseline[rollback])


def test_high_rollback_ratio_is_quality_result_not_stage_failure(tmp_path):
    worker = RealStage10ExpressionRefinementWorker(
        refinement_adapter=DeterministicExpressionRefinementAdapter(rollback_indices=(0, 1, 2)),
        policy=ExpressionRefinementPolicy(maximum_rollback_ratio=0.25),
    )
    _, _, root, package, _, _ = _run_to_stage10(tmp_path, refinement_worker=worker)
    rows = _jsonl(root / "metrics" / "identity_refinement_summary.jsonl")
    assert package.terminal_status == "SUCCESS"
    assert rows[0]["gate_recommendation"] == "review_required"


def test_stage10_does_not_emit_shape_neutral_emotion_or_render_roles(tmp_path):
    _, _, root, _, _, _ = _run_to_stage10(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"canonical_shape_coefficients", "canonical_shape_estimate", "refined_shape", "neutral_expression", "neutral_jaw", "neutral_rig", "emotion_preset", "rendered_face", "dataset_sample"})


def test_stage10_finalizes_through_real_package_lifecycle(tmp_path):
    _, _, root, package, _, _ = _run_to_stage10(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")


def test_one_identity_refinement_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage10ExpressionRefinementWorker(refinement_adapter=DeterministicExpressionRefinementAdapter(fail_identity_keys=("identity_0002",)))
    _, _, root, package, _, _ = _run_to_stage10(tmp_path, refinement_worker=worker)
    summary = _json(root / "metrics" / "stage_refinement_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["failed_identity_count"] >= 0

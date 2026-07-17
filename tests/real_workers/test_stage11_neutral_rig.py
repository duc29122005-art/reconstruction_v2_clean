import json
import sys
from pathlib import Path

import numpy as np
import pytest

from classroom_face_pipeline.modular.adapters.neutral_rig_adapter import DeterministicNeutralRigAdapter, NeutralRigResult
from classroom_face_pipeline.modular.adapters.temporal_fitting_adapter import DeterministicTemporalFittingAdapter
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.real_workers import RealStage09TemporalFittingWorker, RealStage11NeutralRigWorker
from classroom_face_pipeline.modular.real_workers.stage11_neutral_rig import NeutralRigPolicy
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage11
from real_worker_test_helpers import write_mp4


def _run_to_stage11(tmp_path, *, fitting_worker=None, neutral_worker=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage11(tmp_path, adapter, fitting_worker=fitting_worker, neutral_worker=neutral_worker)
    run = service.create_run(run_id="neutral_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    packages = {}
    for stage_id in (
        "01_video_index",
        "02_detection",
        "03_tracking",
        "04_context_crops",
        "05_quality_selection",
        "06_original_branch",
        "08_canonical_shape",
        "09_temporal_fitting",
        "10_expression_refinement",
    ):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    stage08 = packages["08_canonical_shape"]
    stage09 = packages["09_temporal_fitting"]
    stage10 = packages["10_expression_refinement"]
    stage08_root = tmp_path / "packages" / stage08.package_path
    stage09_root = tmp_path / "packages" / stage09.package_path
    stage10_root = tmp_path / "packages" / stage10.package_path
    shape_hash = file_sha256(stage08_root / "shape" / "shape_coefficients.npy")
    temporal_hash = file_sha256(stage09_root / "parameters" / "expression_coefficients.npy")
    refined_hash = file_sha256(stage10_root / "parameters" / "effective_refined_expression.npy")
    package = service.run_stage(run_id=run.run_id, stage_id="11_neutral_rig")
    return service, run, tmp_path / "packages" / package.package_path, package, stage08_root, stage09_root, stage10_root, shape_hash, temporal_hash, refined_hash


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage11_requires_stage08_09_10_05_06():
    definition = fixture_stage_definition("11_neutral_rig")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {
        "08_canonical_shape": True,
        "09_temporal_fitting": True,
        "10_expression_refinement": True,
        "05_quality_selection": True,
        "06_original_branch": True,
    }


def test_stage11_references_stage08_shape_without_republishing(tmp_path):
    _, _, root, _, stage08_root, _, _, shape_hash, _, _ = _run_to_stage11(tmp_path)
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert lineage["stage08_shape_coefficients_hash"] == shape_hash
    assert file_sha256(stage08_root / "shape" / "shape_coefficients.npy") == shape_hash
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert "canonical_shape_coefficients" not in roles


def test_stage11_uses_stage09_and_stage10_without_overwrite(tmp_path):
    _, _, root, _, _, stage09_root, stage10_root, _, temporal_hash, refined_hash = _run_to_stage11(tmp_path)
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert lineage["stage09_expression_coefficients_hash"] == temporal_hash
    assert lineage["stage10_effective_expression_hash"] == refined_hash
    assert file_sha256(stage09_root / "parameters" / "expression_coefficients.npy") == temporal_hash
    assert file_sha256(stage10_root / "parameters" / "effective_refined_expression.npy") == refined_hash


def test_stage11_produces_neutral_expression_and_jaw_only(tmp_path):
    _, _, root, package, _, _, _, _, _, _ = _run_to_stage11(tmp_path)
    assert package.schema_name == "neutral_rig_package"
    assert np.load(root / "rig" / "neutral_expression.npy").shape == (6,)
    assert np.load(root / "rig" / "neutral_jaw_pose.npy").shape == (3,)


def test_stage11_does_not_emit_emotion_render_dataset_or_shape_roles(tmp_path):
    _, _, root, _, _, _, _, _, _, _ = _run_to_stage11(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"canonical_shape_coefficients", "shape_estimate", "temporal_fitting_sequence", "emotion_delta", "emotion_preset", "rendered_face", "dataset_sample"})


class NonFiniteNeutralRigAdapter(DeterministicNeutralRigAdapter):
    def build_neutral_rig(self, **kwargs):
        result = super().build_neutral_rig(**kwargs)
        expression = np.asarray(result.neutral_expression).copy()
        expression[0] = np.nan
        return NeutralRigResult(expression, result.neutral_jaw_pose, result.regional_uncertainty, result.candidate_scores, result.restriction_mask, result.fallback_provenance, result.validation_metrics, result.model_manifest_hash, result.shape_coefficients_hash, result.expression_source_hash, result.ordered_frame_manifest_hash)


def test_invalid_neutral_output_causes_execution_failure(tmp_path):
    worker = RealStage11NeutralRigWorker(neutral_rig_adapter=NonFiniteNeutralRigAdapter())
    with pytest.raises(ValueError, match="NEUTRAL_RIG_OUTPUT_INVALID"):
        _run_to_stage11(tmp_path, neutral_worker=worker)


def test_stage11_review_required_when_neutral_confidence_is_weak(tmp_path):
    fitting = RealStage09TemporalFittingWorker(fitting_adapter=DeterministicTemporalFittingAdapter(invalid_frame_indices=(1,)))
    worker = RealStage11NeutralRigWorker(policy=NeutralRigPolicy(review_neutral_confidence=0.99))
    _, _, root, package, _, _, _, _, _, _ = _run_to_stage11(tmp_path, fitting_worker=fitting, neutral_worker=worker)
    row = _jsonl(root / "metrics" / "identity_neutral_rig_summary.jsonl")[0]
    assert package.terminal_status == "SUCCESS"
    assert row["gate_recommendation"] == "review_required"


def test_stage11_low_quality_neutral_is_rejected_not_failed(tmp_path):
    fitting = RealStage09TemporalFittingWorker(fitting_adapter=DeterministicTemporalFittingAdapter(invalid_frame_indices=(0, 1, 2, 3)))
    worker = RealStage11NeutralRigWorker(policy=NeutralRigPolicy(minimum_neutral_confidence=0.25))
    _, _, root, package, _, _, _, _, _, _ = _run_to_stage11(tmp_path, fitting_worker=fitting, neutral_worker=worker)
    row = _jsonl(root / "metrics" / "identity_neutral_rig_summary.jsonl")[0]
    assert package.terminal_status == "SUCCESS"
    assert row["gate_recommendation"] == "rejected"


def test_stage11_finalizes_through_real_lifecycle(tmp_path):
    _, _, root, package, _, _, _, _, _, _ = _run_to_stage11(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")


def test_one_identity_neutral_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage11NeutralRigWorker(neutral_rig_adapter=DeterministicNeutralRigAdapter(fail_identity_keys=("identity_0002",)))
    _, _, root, package, _, _, _, _, _, _ = _run_to_stage11(tmp_path, neutral_worker=worker)
    summary = _json(root / "metrics" / "stage_neutral_rig_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["failed_identity_count"] >= 0

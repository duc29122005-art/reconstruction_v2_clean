import json

import numpy as np
import pytest

from classroom_face_pipeline.modular.adapters.canonical_shape_adapter import (
    DeterministicCanonicalShapeAdapter,
    ShapeEstimationResult,
)
from classroom_face_pipeline.modular.adapters.landmark_adapter import DeterministicOriginalLandmarkAdapter
from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.real_workers import RealStage06OriginalEvidenceWorker, RealStage08CanonicalShapeWorker
from classroom_face_pipeline.modular.real_workers.stage08_canonical_shape import CanonicalShapePolicy
from classroom_face_pipeline.modular.enhancement import TemporalEnhancementPolicy
from classroom_face_pipeline.modular.runtime import fixture_stage_definition
from classroom_face_pipeline.modular.real_workers import RealStage07EnhancementWorker
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage08
from real_worker_test_helpers import write_mp4


def _run_to_stage08(tmp_path, *, shape_worker=None, evidence_worker=None, run_stage07=False, enhancement_worker=None, detections=None):
    adapter = FakeDetectionAdapter(
        resource_manifest=resource(),
        detections_per_frame=detections or ((fake_detection(),),) * 4,
    )
    service = service_with_stage01_to_stage08(
        tmp_path,
        adapter,
        evidence_worker=evidence_worker,
        enhancement_worker=enhancement_worker,
        shape_worker=shape_worker,
    )
    run = service.create_run(run_id="shape_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection", "06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    if run_stage07:
        service.run_stage(run_id=run.run_id, stage_id="07_enhancement")
    package = service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")
    return service, run, tmp_path / "packages" / package.package_path, package


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_stage08_requires_approved_original_evidence(tmp_path):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage08(tmp_path, adapter)
    run = service.create_run(run_id="missing_original", video_path=write_mp4(tmp_path / "tiny.mp4"))
    for stage_id in ("01_video_index", "02_detection", "03_tracking", "04_context_crops", "05_quality_selection"):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    with pytest.raises(RuntimeError, match="06_original_branch"):
        service.run_stage(run_id=run.run_id, stage_id="08_canonical_shape")


def test_stage08_runs_without_stage07(tmp_path):
    _, _, root, package = _run_to_stage08(tmp_path)
    assert package.schema_name == "canonical_shape_package"
    branch = _json(root / "branches" / "branch_status.json")
    agreement = _json(root / "branches" / "cross_branch_agreement.json")
    assert branch["identities"][0]["enhanced_branch_status"] == "not_available"
    assert agreement["identities"][0]["status"] == "not_available"


def test_rejected_stage07_produces_original_only_shape(tmp_path):
    worker = RealStage07EnhancementWorker(policy=TemporalEnhancementPolicy(maximum_region_landmark_drift=-0.01))
    _, _, root, _ = _run_to_stage08(tmp_path, run_stage07=True, enhancement_worker=worker)
    branch = _json(root / "branches" / "branch_status.json")
    assert branch["identities"][0]["effective_source"] == "original"
    assert branch["identities"][0]["enhanced_branch_status"] == "rejected_unusable"


def test_only_accepted_enhanced_regions_are_consumed(tmp_path):
    _, _, root, _ = _run_to_stage08(tmp_path, run_stage07=True)
    manifest = _json(root / "branches" / "effective_source_manifest.json")
    assert any(row["enhanced_used"] for row in manifest["frames"])
    assert all(row["enhanced_used"] in {True, False} for row in manifest["frames"])


def test_shape_weights_match_stage06_sequence(tmp_path):
    _, _, root, _ = _run_to_stage08(tmp_path)
    weights = np.load(root / "shape" / "frame_aggregation_weights.npy")
    sequence = (root.parent.parent / "06_original_branch" / "v001" / "manifests" / "ordered_frame_manifest.jsonl").read_text().strip().splitlines()
    assert weights.shape == (len(sequence),)
    assert np.isclose(weights.sum(), 1.0)


def test_invalid_frames_receive_zero_weight(tmp_path):
    evidence_worker = RealStage06OriginalEvidenceWorker(
        landmark_adapter=DeterministicOriginalLandmarkAdapter(fail_indices=(1,))
    )
    _, _, root, _ = _run_to_stage08(tmp_path, evidence_worker=evidence_worker)
    weights = np.load(root / "shape" / "frame_aggregation_weights.npy")
    assert weights[1] == 0.0


class WrongDimensionAdapter(DeterministicCanonicalShapeAdapter):
    def estimate_shape(self, **kwargs):
        result = super().estimate_shape(**kwargs)
        return ShapeEstimationResult(
            shape_coefficients=np.zeros((self.model_descriptor.shape_dimension + 1,), dtype=np.float32),
            base_vertices=result.base_vertices,
            faces=result.faces,
            frame_weights=result.frame_weights,
            frame_support=result.frame_support,
            uncertainty=result.uncertainty,
            model_manifest_hash=result.model_manifest_hash,
        )


def test_shape_coefficient_dimension_matches_model_descriptor(tmp_path):
    worker = RealStage08CanonicalShapeWorker(shape_adapter=WrongDimensionAdapter())
    with pytest.raises(ValueError, match="NO_VALID_IDENTITIES|DIMENSION"):
        _run_to_stage08(tmp_path, shape_worker=worker)


class BadTopologyAdapter(DeterministicCanonicalShapeAdapter):
    def estimate_shape(self, **kwargs):
        result = super().estimate_shape(**kwargs)
        faces = np.asarray(result.faces).copy()
        faces[0, 0] = 4
        faces[0, 1] = 3
        return ShapeEstimationResult(result.shape_coefficients, result.base_vertices, faces, result.frame_weights, result.frame_support, result.uncertainty, result.model_manifest_hash)


def test_topology_hash_mismatch_is_rejected(tmp_path):
    worker = RealStage08CanonicalShapeWorker(shape_adapter=BadTopologyAdapter())
    with pytest.raises(ValueError, match="NO_VALID_IDENTITIES|TOPOLOGY"):
        _run_to_stage08(tmp_path, shape_worker=worker)


class NonFiniteAdapter(DeterministicCanonicalShapeAdapter):
    def estimate_shape(self, **kwargs):
        result = super().estimate_shape(**kwargs)
        coeff = np.asarray(result.shape_coefficients).copy()
        coeff[0] = np.nan
        return ShapeEstimationResult(coeff, result.base_vertices, result.faces, result.frame_weights, result.frame_support, result.uncertainty, result.model_manifest_hash)


def test_non_finite_shape_output_causes_execution_failure(tmp_path):
    worker = RealStage08CanonicalShapeWorker(shape_adapter=NonFiniteAdapter())
    with pytest.raises(ValueError, match="NO_VALID_IDENTITIES|NON_FINITE"):
        _run_to_stage08(tmp_path, shape_worker=worker)


def test_low_support_shape_is_rejected_not_failed(tmp_path):
    evidence_worker = RealStage06OriginalEvidenceWorker(
        landmark_adapter=DeterministicOriginalLandmarkAdapter(fail_indices=(1, 2, 3))
    )
    worker = RealStage08CanonicalShapeWorker(policy=CanonicalShapePolicy(minimum_effective_frame_count=2))
    _, _, root, package = _run_to_stage08(tmp_path, evidence_worker=evidence_worker, shape_worker=worker)
    summary = _json(root / "metrics" / "identity_shape_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["identities"][0]["gate_recommendation"] == "rejected"


def test_stage08_does_not_emit_neutral_roles(tmp_path):
    _, _, root, _ = _run_to_stage08(tmp_path)
    manifest = _json(root / "artifact_manifest.json")
    roles = {artifact["semantic_role"] for artifact in manifest["artifacts"]}
    assert roles.isdisjoint({"neutral_expression", "neutral_jaw", "neutral_rig", "emotion_preset", "temporal_expression", "rendered_face"})
    assert "neutral" not in json.dumps(manifest).lower()


def test_stage08_finalizes_through_real_package_lifecycle(tmp_path):
    _, _, root, package = _run_to_stage08(tmp_path)
    payload = _json(root / "outputs" / "canonical_shape_package.json")
    assert (root / "SUCCESS").exists()
    assert payload["semantic_boundary"] == "canonical_shape_only"
    assert package.content_hash.startswith("sha256:")


def test_one_identity_shape_failure_does_not_fail_other_identities(tmp_path):
    left = fake_detection()
    right = fake_detection()
    right = type(right)(
        bbox_xyxy=(50.0, 10.0, 90.0, 50.0),
        landmarks_5_xy=((55.0, 20.0), (85.0, 20.0), (70.0, 30.0), (60.0, 45.0), (82.0, 45.0)),
        detection_score=right.detection_score,
        embedding=right.embedding,
        embedding_valid=right.embedding_valid,
        embedding_quality_reason=right.embedding_quality_reason,
        face_width_pixels=40.0,
        face_height_pixels=40.0,
        detection_valid=True,
        landmarks_valid=True,
    )
    detections = ((left, right),) * 4
    worker = RealStage08CanonicalShapeWorker(shape_adapter=DeterministicCanonicalShapeAdapter(fail_identity_keys=("identity_0002",)))
    _, _, root, package = _run_to_stage08(tmp_path, shape_worker=worker, detections=detections)
    summary = _json(root / "metrics" / "stage_shape_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["successful_identity_count"] >= 1


def test_stage08_cannot_emit_neutral_expression(tmp_path):
    _, _, root, _ = _run_to_stage08(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert "neutral_expression" not in roles


def test_stage08_cannot_emit_neutral_rig(tmp_path):
    _, _, root, _ = _run_to_stage08(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert "neutral_rig" not in roles


def test_stage08_declares_stage05_required_and_stage07_optional():
    definition = fixture_stage_definition("08_canonical_shape")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps["05_quality_selection"] is True
    assert deps["06_original_branch"] is True
    assert deps["07_enhancement"] is False

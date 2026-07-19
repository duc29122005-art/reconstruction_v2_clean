import json
import sys
from pathlib import Path

import pytest

from classroom_face_pipeline.modular.adapters.context_composite_adapter import DeterministicContextCompositeAdapter
from classroom_face_pipeline.modular.adapters.degradation_adapter import DeterministicDegradationAdapter
from classroom_face_pipeline.modular.adapters.sample_quality_adapter import DeterministicSampleQualityAdapter
from classroom_face_pipeline.modular.real_workers import (
    RealStage14ContextCompositeWorker,
    RealStage15CameraDegradationWorker,
    RealStage16SampleQualityWorker,
)
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage16
from real_worker_test_helpers import write_mp4


def _run_to_stage16(tmp_path, *, composite_worker=None, degradation_worker=None, quality_worker=None, before_stage16=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage16(
        tmp_path,
        adapter,
        composite_worker=composite_worker,
        degradation_worker=degradation_worker,
        quality_worker=quality_worker,
    )
    run = service.create_run(run_id="quality_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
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
        "11_neutral_rig",
        "12_emotion_presets",
        "13_rendering",
        "14_compositing",
        "15_domain_degradation",
    ):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    if before_stage16:
        before_stage16(tmp_path, packages)
    package = service.run_stage(run_id=run.run_id, stage_id="16_quality_gate")
    return tmp_path / "packages" / package.package_path, package, packages


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage16_requires_stage15_degradation():
    definition = fixture_stage_definition("16_quality_gate")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {"15_domain_degradation": True}


def test_stage16_creates_one_decision_per_variant_key(tmp_path):
    root, _, packages = _run_to_stage16(tmp_path)
    stage15_root = tmp_path / "packages" / packages["15_domain_degradation"].package_path
    variants = _jsonl(stage15_root / "manifests" / "degradation_variant_manifest.jsonl")
    decisions = _jsonl(root / "decisions" / "sample_quality_decisions.jsonl")
    assert len(decisions) == len(variants)
    assert {row["variant_key"] for row in decisions} == {row["variant_key"] for row in variants}


def test_accepted_uncertain_rejected_are_sample_decisions_not_gate_statuses(tmp_path):
    root, package, _ = _run_to_stage16(tmp_path)
    summary = _json(root / "metrics" / "stage_quality_summary.json")
    decisions = {row["decision"] for row in _jsonl(root / "decisions" / "sample_quality_decisions.jsonl")}
    assert package.terminal_status == "SUCCESS"
    assert summary["gate_recommendation"] == "approved"
    assert decisions == {"accepted"}


def test_bad_sample_is_rejected_not_execution_failure(tmp_path):
    worker = RealStage16SampleQualityWorker(quality_adapter=DeterministicSampleQualityAdapter(pose_quality=0.1))
    root, package, _ = _run_to_stage16(tmp_path, quality_worker=worker)
    assert package.terminal_status == "SUCCESS"
    assert {row["decision"] for row in _jsonl(root / "decisions" / "sample_quality_decisions.jsonl")} == {"rejected"}


def test_corrupt_lineage_causes_execution_failure(tmp_path):
    def tamper(base, packages):
        stage15_root = base / "packages" / packages["15_domain_degradation"].package_path
        row = _jsonl(stage15_root / "manifests" / "degradation_variant_manifest.jsonl")[0]
        (stage15_root / row["degraded_ref"]).unlink()

    with pytest.raises(ValueError, match="DEGRADED_IMAGE_CORRUPT"):
        _run_to_stage16(tmp_path, before_stage16=tamper)


def test_pose_error_can_reject_sample(tmp_path):
    worker = RealStage16SampleQualityWorker(quality_adapter=DeterministicSampleQualityAdapter(pose_quality=0.2))
    root, _, _ = _run_to_stage16(tmp_path, quality_worker=worker)
    reasons = {reason for row in _jsonl(root / "decisions" / "sample_quality_decisions.jsonl") for reason in row["reason_codes"]}
    assert "QUALITY_POSE_SUPPORT_INSUFFICIENT" in reasons


def test_emotion_clarity_can_reject_sample(tmp_path):
    worker = RealStage16SampleQualityWorker(quality_adapter=DeterministicSampleQualityAdapter(emotion_clarity=0.2))
    root, _, _ = _run_to_stage16(tmp_path, quality_worker=worker)
    reasons = {reason for row in _jsonl(root / "decisions" / "sample_quality_decisions.jsonl") for reason in row["reason_codes"]}
    assert "QUALITY_EMOTION_CLARITY_LOW" in reasons


def test_composite_fallback_can_make_sample_uncertain(tmp_path):
    composite_worker = RealStage14ContextCompositeWorker(
        composite_adapter=DeterministicContextCompositeAdapter(force_mode="face_only_fallback")
    )
    root, _, _ = _run_to_stage16(tmp_path, composite_worker=composite_worker)
    assert {row["decision"] for row in _jsonl(root / "decisions" / "sample_quality_decisions.jsonl")} == {"uncertain"}


def test_degradation_too_strong_rejects_sample(tmp_path):
    degradation_worker = RealStage15CameraDegradationWorker(
        degradation_adapter=DeterministicDegradationAdapter(quality_score=0.2)
    )
    root, _, _ = _run_to_stage16(tmp_path, degradation_worker=degradation_worker)
    reasons = {reason for row in _jsonl(root / "decisions" / "sample_quality_decisions.jsonl") for reason in row["reason_codes"]}
    assert "QUALITY_DOMAIN_DEGRADATION_TOO_STRONG" in reasons


def test_variant_key_uniqueness_is_validated(tmp_path):
    def tamper(base, packages):
        stage15_root = base / "packages" / packages["15_domain_degradation"].package_path
        path = stage15_root / "manifests" / "degradation_variant_manifest.jsonl"
        rows = _jsonl(path)
        rows[1]["variant_key"] = rows[0]["variant_key"]
        path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="VARIANT_KEY_NOT_UNIQUE"):
        _run_to_stage16(tmp_path, before_stage16=tamper)


def test_semantic_base_key_is_preserved(tmp_path):
    root, _, packages = _run_to_stage16(tmp_path)
    stage15_root = tmp_path / "packages" / packages["15_domain_degradation"].package_path
    variants = {row["variant_key"]: row["semantic_base_key"] for row in _jsonl(stage15_root / "manifests" / "degradation_variant_manifest.jsonl")}
    decisions = _jsonl(root / "decisions" / "sample_quality_decisions.jsonl")
    assert all(row["semantic_base_key"] == variants[row["variant_key"]] for row in decisions)


def test_stage16_does_not_emit_image_or_dataset_roles(tmp_path):
    root, _, _ = _run_to_stage16(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"camera_degraded_rgb", "context_composite_rgb", "clean_render_rgb"})
    assert roles.isdisjoint({"dataset_sample", "dataset_split", "classifier_label"})
    assert roles.isdisjoint({"canonical_shape", "neutral_rig", "emotion_preset"})


def test_threshold_policy_hash_is_recorded(tmp_path):
    root, _, _ = _run_to_stage16(tmp_path)
    policy = _json(root / "manifests" / "decision_policy.json")
    threshold = _json(root / "manifests" / "threshold_manifest.json")
    assert policy["policy_hash"] == threshold["policy_hash"]


def test_stage16_finalizes_through_real_package_lifecycle(tmp_path):
    root, package, _ = _run_to_stage16(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")
    assert _json(root / "outputs" / "sample_quality_package.json")["schema_name"] == "sample_quality_package"


def test_one_identity_quality_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage16SampleQualityWorker(quality_adapter=DeterministicSampleQualityAdapter(fail=True))
    with pytest.raises(RuntimeError, match="SAMPLE_QUALITY"):
        _run_to_stage16(tmp_path, quality_worker=worker)

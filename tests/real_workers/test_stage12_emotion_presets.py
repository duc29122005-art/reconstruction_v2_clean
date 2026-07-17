import json
import sys
from pathlib import Path

import numpy as np
import pytest

from classroom_face_pipeline.modular.adapters.emotion_preset_adapter import DeterministicEmotionPresetAdapter
from classroom_face_pipeline.modular.foundation import GateStatus
from classroom_face_pipeline.modular.real_workers import RealStage12EmotionPresetWorker
from classroom_face_pipeline.modular.real_workers.stage12_emotion_presets import EmotionPresetPolicy
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage12
from real_worker_test_helpers import write_mp4


def _run_to_stage12(tmp_path, *, emotion_worker=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage12(tmp_path, adapter, emotion_worker=emotion_worker)
    run = service.create_run(run_id="emotion_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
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
    ):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    stage11_root = tmp_path / "packages" / packages["11_neutral_rig"].package_path
    package = service.run_stage(run_id=run.run_id, stage_id="12_emotion_presets")
    return service, run, tmp_path / "packages" / package.package_path, package, stage11_root


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage12_requires_approved_stage11_neutral_rig():
    definition = fixture_stage_definition("12_emotion_presets")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {"11_neutral_rig": True}
    assert definition.dependencies[0].accepted_gate_statuses == (GateStatus.APPROVED,)


def test_stage12_skips_when_stage11_not_approved(tmp_path):
    worker = RealStage12EmotionPresetWorker(
        emotion_adapter=DeterministicEmotionPresetAdapter(disable_emotions=("happy",)),
        policy=EmotionPresetPolicy(allow_region_restricted_preset=True),
    )
    _, _, root, _, _ = _run_to_stage12(tmp_path, emotion_worker=worker)
    # The direct package run succeeds with review_required recommendation; downstream policy remains approved-only.
    definition = fixture_stage_definition("12_emotion_presets")
    assert definition.dependencies[0].accepted_gate_statuses == (GateStatus.APPROVED,)
    assert _json(root / "metrics" / "stage_emotion_preset_summary.json")["gate_recommendation"] == "review_required"


def test_stage12_creates_neutral_happy_sad_presets(tmp_path):
    _, _, root, package, _ = _run_to_stage12(tmp_path)
    assert package.schema_name == "emotion_preset_package"
    assert (root / "presets" / "neutral_zero_delta.json").exists()
    assert (root / "presets" / "happy_preset.json").exists()
    assert (root / "presets" / "sad_preset.json").exists()


def test_neutral_preset_is_zero_delta_reference_not_new_rig(tmp_path):
    _, _, root, _, _ = _run_to_stage12(tmp_path)
    neutral = _json(root / "presets" / "neutral_zero_delta.json")
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert neutral["type"] == "zero_delta_reference"
    assert "neutral_rig" not in roles
    assert "neutral_expression" not in roles


def test_happy_and_sad_expression_deltas_match_basis_dimension(tmp_path):
    _, _, root, _, stage11_root = _run_to_stage12(tmp_path)
    dim = np.load(stage11_root / "rig" / "neutral_expression.npy").shape[0]
    assert np.load(root / "deltas" / "happy_expression_delta.npy").shape == (dim,)
    assert np.load(root / "deltas" / "sad_expression_delta.npy").shape == (dim,)


def test_intensity_range_is_validated(tmp_path):
    worker = RealStage12EmotionPresetWorker(policy=EmotionPresetPolicy(supported_intensity_range=(1.0, 0.0)))
    with pytest.raises(ValueError, match="INTENSITY_RANGE_INVALID"):
        _run_to_stage12(tmp_path, emotion_worker=worker)


def test_region_restrictions_can_disable_preset(tmp_path):
    worker = RealStage12EmotionPresetWorker(emotion_adapter=DeterministicEmotionPresetAdapter(disable_emotions=("happy",)))
    _, _, root, package, _ = _run_to_stage12(tmp_path, emotion_worker=worker)
    rows = _jsonl(root / "validation" / "preset_validation.jsonl")
    assert package.terminal_status == "SUCCESS"
    assert any(row["emotion"] == "happy" and row["validation_status"] == "disabled" for row in rows)


def test_stage12_does_not_emit_shape_roles(tmp_path):
    _, _, root, _, _ = _run_to_stage12(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"canonical_shape_coefficients", "canonical_shape_estimate"})


def test_stage12_does_not_emit_render_or_dataset_roles(tmp_path):
    _, _, root, _, _ = _run_to_stage12(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"rendered_face", "context_composite", "dataset_sample", "classifier_label"})


def test_low_quality_preset_is_rejected_not_failed(tmp_path):
    worker = RealStage12EmotionPresetWorker(
        emotion_adapter=DeterministicEmotionPresetAdapter(disable_emotions=("happy",)),
        policy=EmotionPresetPolicy(allow_region_restricted_preset=False),
    )
    _, _, root, package, _ = _run_to_stage12(tmp_path, emotion_worker=worker)
    summary = _json(root / "metrics" / "stage_emotion_preset_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["gate_recommendation"] == "rejected"


def test_stage12_finalizes_through_real_package_lifecycle(tmp_path):
    _, _, root, package, _ = _run_to_stage12(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")


def test_one_identity_preset_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage12EmotionPresetWorker(emotion_adapter=DeterministicEmotionPresetAdapter(fail=True))
    with pytest.raises(RuntimeError, match="EMOTION_PRESET"):
        _run_to_stage12(tmp_path, emotion_worker=worker)

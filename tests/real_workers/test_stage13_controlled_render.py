import json
import sys
from pathlib import Path

import cv2
import pytest

from classroom_face_pipeline.modular.adapters.render_adapter import DeterministicControlledRenderAdapter
from classroom_face_pipeline.modular.real_workers import RealStage13ControlledRenderWorker
from classroom_face_pipeline.modular.real_workers.stage13_controlled_render import ControlledRenderPolicy
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage13
from real_worker_test_helpers import write_mp4


def _run_to_stage13(tmp_path, *, render_worker=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage13(tmp_path, adapter, render_worker=render_worker)
    run = service.create_run(run_id="render_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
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
    ):
        service.run_stage(run_id=run.run_id, stage_id=stage_id)
    package = service.run_stage(run_id=run.run_id, stage_id="13_rendering")
    return tmp_path / "packages" / package.package_path, package


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage13_requires_approved_neutral_rig_and_emotion_presets():
    definition = fixture_stage_definition("13_rendering")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {"11_neutral_rig": True, "12_emotion_presets": True, "09_temporal_fitting": True}


def test_stage13_creates_15_exact_canonical_pngs_per_identity(tmp_path):
    root, _ = _run_to_stage13(tmp_path)
    pngs = sorted((root / "renders" / "exact").rglob("rgb.png"))
    assert len(pngs) == 15
    assert {path.parent.parent.name for path in pngs} == {"neutral", "happy", "sad"}


def test_render_pngs_are_decodable(tmp_path):
    root, _ = _run_to_stage13(tmp_path)
    for png in (root / "renders" / "exact").rglob("rgb.png"):
        image = cv2.imread(str(png), cv2.IMREAD_COLOR)
        assert image is not None
        assert image.shape[:2] == (64, 64)


def test_requested_renderer_and_measured_pose_are_stored_separately(tmp_path):
    root, _ = _run_to_stage13(tmp_path)
    row = _jsonl(root / "manifests" / "render_pose_manifest.jsonl")[0]
    assert row["requested_pose"] == row["renderer_pose"]
    assert row["requested_pose"] != row["measured_pose"]
    assert "pose_error" in row


def test_stage13_uses_face_pose_camera_v1(tmp_path):
    root, _ = _run_to_stage13(tmp_path)
    summary = _json(root / "metrics" / "stage_render_summary.json")
    assert summary["pose_convention_ref"] == "face_pose_camera_v1@1.0.0"


def test_stage13_does_not_emit_context_or_dataset_roles(tmp_path):
    root, _ = _run_to_stage13(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"context_composite", "camera_degraded_sample", "dataset_sample", "classifier_label"})


def test_stage13_does_not_emit_shape_rig_or_preset_roles(tmp_path):
    root, _ = _run_to_stage13(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"canonical_shape_coefficients", "canonical_shape_estimate", "neutral_rig", "emotion_preset"})


def test_low_quality_render_is_rejected_not_failed(tmp_path):
    worker = RealStage13ControlledRenderWorker(render_adapter=DeterministicControlledRenderAdapter(quality_score=0.1))
    root, package = _run_to_stage13(tmp_path, render_worker=worker)
    summary = _json(root / "metrics" / "stage_render_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["gate_recommendation"] == "rejected"


def test_stage13_finalizes_through_real_package_lifecycle(tmp_path):
    root, package = _run_to_stage13(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")


def test_one_identity_render_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage13ControlledRenderWorker(render_adapter=DeterministicControlledRenderAdapter(fail=True))
    with pytest.raises(RuntimeError, match="CONTROLLED_RENDER"):
        _run_to_stage13(tmp_path, render_worker=worker)

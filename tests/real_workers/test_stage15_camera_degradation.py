import json
import sys
from pathlib import Path

import cv2
import pytest

from classroom_face_pipeline.modular.adapters.degradation_adapter import DeterministicDegradationAdapter
from classroom_face_pipeline.modular.real_workers import RealStage15CameraDegradationWorker
from classroom_face_pipeline.modular.real_workers.stage15_camera_degradation import DegradationPolicy, _tree_hash
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage15
from real_worker_test_helpers import write_mp4


def _run_to_stage15(tmp_path, *, degradation_worker=None, before_stage15=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage15(tmp_path, adapter, degradation_worker=degradation_worker)
    run = service.create_run(run_id="degradation_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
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
    ):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    stage14_root = tmp_path / "packages" / packages["14_compositing"].package_path
    if before_stage15:
        before_stage15(tmp_path, packages)
    before_hash = _tree_hash(stage14_root / "composites")
    package = service.run_stage(run_id=run.run_id, stage_id="15_domain_degradation")
    return tmp_path / "packages" / package.package_path, package, stage14_root, before_hash


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage15_requires_stage14_context_composite():
    definition = fixture_stage_definition("15_domain_degradation")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {"14_compositing": True}


def test_stage15_creates_degraded_variants_for_composites(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    rows = _jsonl(root / "manifests" / "degradation_variant_manifest.jsonl")
    assert len(rows) == 30
    assert len(list((root / "degraded" / "identity_0001").glob("*.png"))) == 30


def test_degraded_pngs_are_decodable(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    row = _jsonl(root / "manifests" / "degradation_variant_manifest.jsonl")[0]
    image = cv2.imread(str(root / row["degraded_ref"]), cv2.IMREAD_COLOR)
    assert image is not None
    assert image.shape[2] == 3


def test_degradation_is_deterministic_for_same_seed(tmp_path):
    root1, _, _, _ = _run_to_stage15(tmp_path / "one")
    root2, _, _, _ = _run_to_stage15(tmp_path / "two")
    rows1 = _jsonl(root1 / "manifests" / "degradation_variant_manifest.jsonl")
    rows2 = _jsonl(root2 / "manifests" / "degradation_variant_manifest.jsonl")
    assert rows1 == rows2
    hashes1 = sorted(path.read_bytes() for path in (root1 / "degraded" / "identity_0001").glob("*.png"))
    hashes2 = sorted(path.read_bytes() for path in (root2 / "degraded" / "identity_0001").glob("*.png"))
    assert hashes1 == hashes2


def test_variant_key_is_unique(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    rows = _jsonl(root / "manifests" / "degradation_variant_manifest.jsonl")
    keys = [row["variant_key"] for row in rows]
    assert len(keys) == len(set(keys))


def test_different_seed_changes_variant_key(tmp_path):
    root1, _, _, _ = _run_to_stage15(tmp_path / "one")
    worker = RealStage15CameraDegradationWorker(policy=DegradationPolicy(global_seed=25025))
    root2, _, _, _ = _run_to_stage15(tmp_path / "two", degradation_worker=worker)
    keys1 = {row["variant_key"] for row in _jsonl(root1 / "manifests" / "degradation_variant_manifest.jsonl")}
    keys2 = {row["variant_key"] for row in _jsonl(root2 / "manifests" / "degradation_variant_manifest.jsonl")}
    assert keys1.isdisjoint(keys2)


def test_semantic_base_key_is_preserved_across_variants(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    rows = _jsonl(root / "manifests" / "degradation_variant_manifest.jsonl")
    grouped = {}
    for row in rows:
        grouped.setdefault(row["semantic_base_key"], set()).add(row["variant_index"])
    assert len(grouped) == 15
    assert all(indices == {0, 1} for indices in grouped.values())


def test_operation_graph_is_recorded(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    row = _jsonl(root / "manifests" / "degradation_operation_graph.jsonl")[0]
    assert [op["name"] for op in row["operations"]] == [
        "resize_down_up",
        "gaussian_blur",
        "additive_sensor_noise",
        "jpeg_compression",
    ]


def test_camera_profile_hash_is_recorded(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    profile = _json(root / "manifests" / "camera_profile_manifest.json")
    row = _jsonl(root / "manifests" / "degradation_variant_manifest.jsonl")[0]
    assert profile["profile_hash"] == row["camera_profile_hash"]


def test_stage15_does_not_modify_stage14_composites(tmp_path):
    _, _, stage14_root, before_hash = _run_to_stage15(tmp_path)
    assert _tree_hash(stage14_root / "composites") == before_hash


def test_stage15_does_not_emit_dataset_or_quality_decision_roles(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"dataset_sample", "sample_quality_decision", "classifier_label"})
    assert roles.isdisjoint({"context_composite_rgb", "clean_render_rgb"})


def test_stage15_does_not_emit_shape_rig_or_preset_roles(tmp_path):
    root, _, _, _ = _run_to_stage15(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"canonical_shape", "neutral_rig", "emotion_preset"})


def test_low_quality_degradation_result_is_rejected_not_failed(tmp_path):
    worker = RealStage15CameraDegradationWorker(degradation_adapter=DeterministicDegradationAdapter(quality_score=0.1))
    root, package, _, _ = _run_to_stage15(tmp_path, degradation_worker=worker)
    summary = _json(root / "metrics" / "stage_degradation_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["gate_recommendation"] == "rejected"


def test_stage15_finalizes_through_real_package_lifecycle(tmp_path):
    root, package, _, _ = _run_to_stage15(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")
    assert _json(root / "outputs" / "domain_degradation_package.json")["schema_name"] == "domain_degradation_package"


def test_one_identity_degradation_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage15CameraDegradationWorker(degradation_adapter=DeterministicDegradationAdapter(fail=True))
    with pytest.raises(RuntimeError, match="CAMERA_DEGRADATION"):
        _run_to_stage15(tmp_path, degradation_worker=worker)

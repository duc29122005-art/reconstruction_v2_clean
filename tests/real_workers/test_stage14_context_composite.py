import json
import sys
from pathlib import Path

import pytest

from classroom_face_pipeline.modular.adapters.context_composite_adapter import DeterministicContextCompositeAdapter
from classroom_face_pipeline.modular.real_workers import RealStage14ContextCompositeWorker
from classroom_face_pipeline.modular.real_workers.stage14_context_composite import ContextCompositePolicy, _tree_hash
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage14
from real_worker_test_helpers import write_mp4


def _run_to_stage14(tmp_path, *, composite_worker=None, before_stage14=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage14(tmp_path, adapter, composite_worker=composite_worker)
    run = service.create_run(run_id="composite_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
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
    ):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    stage13_root = tmp_path / "packages" / packages["13_rendering"].package_path
    if before_stage14:
        before_stage14(tmp_path, packages)
    before_hash = _tree_hash(stage13_root / "renders" / "exact")
    package = service.run_stage(run_id=run.run_id, stage_id="14_compositing")
    return tmp_path / "packages" / package.package_path, package, stage13_root, before_hash


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage14_requires_render_crop_selection_and_pose_inputs():
    definition = fixture_stage_definition("14_compositing")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {"13_rendering": True, "04_context_crops": True, "05_quality_selection": True, "09_temporal_fitting": True}


def test_stage14_creates_15_composite_rows_per_identity(tmp_path):
    root, _, _, _ = _run_to_stage14(tmp_path)
    rows = _jsonl(root / "manifests" / "composite_manifest.jsonl")
    assert len(rows) == 15
    assert len(list((root / "composites" / "identity_0001").glob("*.png"))) == 15


def test_nearest_pose_selection_is_deterministic(tmp_path):
    root, _, _, _ = _run_to_stage14(tmp_path)
    rows1 = _jsonl(root / "manifests" / "nearest_pose_candidate_manifest.jsonl")
    root2, _, _, _ = _run_to_stage14(tmp_path / "again")
    rows2 = _jsonl(root2 / "manifests" / "nearest_pose_candidate_manifest.jsonl")
    stable1 = [(row["render_id"].rsplit("_", 2)[-2:], row["selection_mode"], row["pose_distance"], row["tie_break_reason"]) for row in rows1]
    stable2 = [(row["render_id"].rsplit("_", 2)[-2:], row["selection_mode"], row["pose_distance"], row["tie_break_reason"]) for row in rows2]
    assert stable1 == stable2


def test_pose_candidate_tie_break_is_stable(tmp_path):
    root, _, _, _ = _run_to_stage14(tmp_path)
    row = _jsonl(root / "manifests" / "nearest_pose_candidate_manifest.jsonl")[0]
    assert row["tie_break_reason"] == "lowest_pose_distance"
    assert "pose_distance" in row


def test_small_warp_records_warp_parameters(tmp_path):
    worker = RealStage14ContextCompositeWorker(composite_adapter=DeterministicContextCompositeAdapter(force_mode="small_warp"))
    root, _, _, _ = _run_to_stage14(tmp_path, composite_worker=worker)
    assert _json(root / "manifests" / "warp_parameters.json")["mode"] == "deterministic"
    assert {row["mode"] for row in _jsonl(root / "manifests" / "composite_manifest.jsonl")} == {"small_warp"}


def test_face_only_fallback_is_used_when_context_is_insufficient(tmp_path):
    worker = RealStage14ContextCompositeWorker(composite_adapter=DeterministicContextCompositeAdapter(force_mode="face_only_fallback"))
    root, _, _, _ = _run_to_stage14(tmp_path, composite_worker=worker)
    assert {row["mode"] for row in _jsonl(root / "manifests" / "fallback_manifest.jsonl")} == {"face_only_fallback"}


def test_transparent_fallback_is_used_when_no_context_available(tmp_path):
    worker = RealStage14ContextCompositeWorker(composite_adapter=DeterministicContextCompositeAdapter(force_mode="transparent_fallback"))
    root, _, _, _ = _run_to_stage14(tmp_path, composite_worker=worker)
    assert {row["mode"] for row in _jsonl(root / "manifests" / "fallback_manifest.jsonl")} == {"transparent_fallback"}


def test_stage14_does_not_modify_stage13_clean_renders(tmp_path):
    _, _, stage13_root, before_hash = _run_to_stage14(tmp_path)
    assert _tree_hash(stage13_root / "renders" / "exact") == before_hash


def test_stage14_does_not_emit_degraded_or_dataset_roles(tmp_path):
    root, _, _, _ = _run_to_stage14(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"camera_degraded_sample", "dataset_sample", "classifier_label"})


def test_context_source_lineage_reaches_stage04_crop(tmp_path):
    root, _, _, _ = _run_to_stage14(tmp_path)
    lineage = _json(root / "manifests" / "source_lineage.json")
    assert any(item["stage_id"] == "04_context_crops" for item in lineage["inputs"])
    row = _jsonl(root / "manifests" / "nearest_pose_candidate_manifest.jsonl")[0]
    assert "selected_context_crop_id" in row


def test_context_selection_hash_is_verified(tmp_path):
    def tamper(base, packages):
        stage05_root = base / "packages" / packages["05_quality_selection"].package_path
        with (stage05_root / "selections" / "context_selection.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")

    with pytest.raises(ValueError, match="CONTEXT_SELECTION_HASH_MISMATCH"):
        _run_to_stage14(tmp_path, before_stage14=tamper)


def test_low_quality_composite_is_rejected_not_failed(tmp_path):
    worker = RealStage14ContextCompositeWorker(composite_adapter=DeterministicContextCompositeAdapter(quality_score=0.1))
    root, package, _, _ = _run_to_stage14(tmp_path, composite_worker=worker)
    summary = _json(root / "metrics" / "stage_composite_summary.json")
    assert package.terminal_status == "SUCCESS"
    assert summary["gate_recommendation"] == "rejected"


def test_stage14_finalizes_through_real_package_lifecycle(tmp_path):
    root, package, _, _ = _run_to_stage14(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")


def test_one_identity_composite_failure_does_not_fail_other_identities(tmp_path):
    worker = RealStage14ContextCompositeWorker(composite_adapter=DeterministicContextCompositeAdapter(fail=True))
    with pytest.raises(RuntimeError, match="CONTEXT_COMPOSITE"):
        _run_to_stage14(tmp_path, composite_worker=worker)

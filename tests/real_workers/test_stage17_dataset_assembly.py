import json
import sys
from pathlib import Path

import pytest

from classroom_face_pipeline.modular.adapters.context_composite_adapter import DeterministicContextCompositeAdapter
from classroom_face_pipeline.modular.adapters.dataset_assembly_adapter import DeterministicDatasetAssemblyAdapter
from classroom_face_pipeline.modular.adapters.degradation_adapter import DeterministicDegradationAdapter
from classroom_face_pipeline.modular.adapters.sample_quality_adapter import DeterministicSampleQualityAdapter
from classroom_face_pipeline.modular.real_workers import (
    RealStage14ContextCompositeWorker,
    RealStage15CameraDegradationWorker,
    RealStage16SampleQualityWorker,
    RealStage17DatasetAssemblyWorker,
)
from classroom_face_pipeline.modular.runtime import fixture_stage_definition

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage17
from real_worker_test_helpers import write_mp4


def _run_to_stage17(tmp_path, *, composite_worker=None, degradation_worker=None, quality_worker=None, dataset_worker=None, before_stage17=None):
    adapter = FakeDetectionAdapter(resource_manifest=resource(), detections_per_frame=((fake_detection(),),) * 4)
    service = service_with_stage01_to_stage17(
        tmp_path,
        adapter,
        composite_worker=composite_worker,
        degradation_worker=degradation_worker,
        quality_worker=quality_worker,
        dataset_worker=dataset_worker,
    )
    run = service.create_run(run_id="dataset_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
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
        "16_quality_gate",
    ):
        packages[stage_id] = service.run_stage(run_id=run.run_id, stage_id=stage_id)
    if before_stage17:
        before_stage17(tmp_path, packages)
    package = service.run_stage(run_id=run.run_id, stage_id="17_dataset")
    return tmp_path / "packages" / package.package_path, package, packages


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_stage17_requires_stage16_quality_package():
    definition = fixture_stage_definition("17_dataset")
    deps = {dependency.stage_id: dependency.required for dependency in definition.dependencies}
    assert deps == {"16_quality_gate": True}


def test_stage17_only_accepts_accepted_samples_into_main_dataset(tmp_path):
    root, _, packages = _run_to_stage17(tmp_path)
    stage16_root = tmp_path / "packages" / packages["16_quality_gate"].package_path
    accepted = {row["variant_key"] for row in _jsonl(stage16_root / "decisions" / "accepted_samples.jsonl")}
    dataset = _jsonl(root / "manifests" / "dataset_rows.jsonl")
    assert {row["variant_key"] for row in dataset} == accepted
    assert {row["decision"] for row in dataset} == {"accepted"}


def test_stage17_routes_uncertain_samples_to_quarantine(tmp_path):
    composite_worker = RealStage14ContextCompositeWorker(
        composite_adapter=DeterministicContextCompositeAdapter(force_mode="face_only_fallback")
    )
    root, _, _ = _run_to_stage17(tmp_path, composite_worker=composite_worker)
    assert _jsonl(root / "manifests" / "dataset_rows.jsonl") == []
    quarantine = _jsonl(root / "manifests" / "quarantine_rows.jsonl")
    assert len(quarantine) == 30
    assert {row["decision"] for row in quarantine} == {"uncertain"}


def test_stage17_excludes_rejected_samples_from_main_dataset(tmp_path):
    degradation_worker = RealStage15CameraDegradationWorker(
        degradation_adapter=DeterministicDegradationAdapter(quality_score=0.2)
    )
    root, _, _ = _run_to_stage17(tmp_path, degradation_worker=degradation_worker)
    assert _jsonl(root / "manifests" / "dataset_rows.jsonl") == []
    assert len(_jsonl(root / "manifests" / "rejected_rows.jsonl")) == 30


def test_stage17_creates_train_val_test_splits(tmp_path):
    root, _, _ = _run_to_stage17(tmp_path)
    split = _json(root / "manifests" / "split_manifest.json")
    assert set(split["splits"]) == {"train", "val", "test"}
    assert (root / "dataset" / "train" / "manifest.json").exists()
    assert (root / "dataset" / "val" / "manifest.json").exists()
    assert (root / "dataset" / "test" / "manifest.json").exists()


def test_stage17_prevents_identity_leakage_across_splits(tmp_path):
    root, _, _ = _run_to_stage17(tmp_path)
    leakage = _json(root / "metrics" / "leakage_check_report.json")
    assert leakage["identity_leakage"] is False
    split_by_identity = {}
    for row in _jsonl(root / "manifests" / "dataset_rows.jsonl"):
        split_by_identity.setdefault(row["identity_key"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in split_by_identity.values())


def test_stage17_prevents_duplicate_variant_keys(tmp_path):
    def tamper(base, packages):
        stage16_root = base / "packages" / packages["16_quality_gate"].package_path
        path = stage16_root / "decisions" / "sample_quality_decisions.jsonl"
        rows = _jsonl(path)
        rows[1]["variant_key"] = rows[0]["variant_key"]
        path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="VARIANT_KEY_DUPLICATE"):
        _run_to_stage17(tmp_path, before_stage17=tamper)


def test_stage17_records_full_lineage_for_each_dataset_row(tmp_path):
    root, _, _ = _run_to_stage17(tmp_path)
    row = _jsonl(root / "manifests" / "dataset_rows.jsonl")[0]
    assert "stage15_degradation" in row["lineage"]
    assert "stage16_quality" in row["lineage"]


def test_stage17_emits_dataset_manifests_and_summary(tmp_path):
    root, _, _ = _run_to_stage17(tmp_path)
    assert _json(root / "manifests" / "dataset_manifest.json")["schema_name"] == "synthetic_dataset_package"
    assert _json(root / "metrics" / "dataset_summary.json")["accepted"] == 30
    coverage = _json(root / "metrics" / "coverage_report.json")
    assert coverage["missing_emotions"] == []
    assert coverage["missing_views"] == []


def test_stage17_does_not_emit_model_or_render_roles(tmp_path):
    root, _, _ = _run_to_stage17(tmp_path)
    roles = {artifact["semantic_role"] for artifact in _json(root / "artifact_manifest.json")["artifacts"]}
    assert roles.isdisjoint({"camera_degraded_rgb", "context_composite_rgb", "clean_render_rgb"})
    assert roles.isdisjoint({"sample_quality_decision", "classifier_model", "evaluation_report"})
    assert roles.isdisjoint({"canonical_shape", "neutral_rig", "emotion_preset"})


def test_stage17_finalizes_through_real_package_lifecycle(tmp_path):
    root, package, _ = _run_to_stage17(tmp_path)
    assert (root / "SUCCESS").exists()
    assert package.content_hash.startswith("sha256:")
    assert _json(root / "outputs" / "synthetic_dataset_package.json")["schema_name"] == "synthetic_dataset_package"


def test_one_identity_issue_does_not_fail_entire_dataset_assembly(tmp_path):
    worker = RealStage17DatasetAssemblyWorker(assembly_adapter=DeterministicDatasetAssemblyAdapter(fail=True))
    with pytest.raises(RuntimeError, match="DATASET_ASSEMBLY"):
        _run_to_stage17(tmp_path, dataset_worker=worker)

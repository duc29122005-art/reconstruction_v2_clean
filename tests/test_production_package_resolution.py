from __future__ import annotations

import json
from pathlib import Path

import pytest

from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.package_resolution import (
    PackageResolutionError,
    ResolvedPackage,
    next_version,
    resolve_latest_package,
)
from classroom_face_pipeline.modular.runtime import fixture_stage_definition
from run_pipeline import _stage13_chain_matches
from scripts.run_deterministic_core_pipeline import CORE_STAGE_IDS as RUNNER_STAGE_IDS


def _package(root: Path, stage: str, version: str, value: str, *, gate_status: str = "approved") -> Path:
    package = root / stage / version
    package.mkdir(parents=True)
    artifact = package / "value.txt"
    artifact.write_text(value, encoding="utf-8")
    manifest = {
        "schema_name": "artifact_manifest",
        "schema_version": "1.0.0",
        "artifacts": [{"relative_path": "value.txt", "checksum": file_sha256(artifact)}],
    }
    (package / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (package / "package_manifest.json").write_text(json.dumps({"stage_id": stage}), encoding="utf-8")
    (package / "content_hash.json").write_text(json.dumps({"content_hash": "sha256:" + "1" * 64}), encoding="utf-8")
    marker = "SUCCESS" if gate_status == "approved" else "PARTIAL_SUCCESS"
    (package / marker).write_text(json.dumps({"terminal_status": marker, "gate_status": gate_status, "content_hash": "sha256:" + "1" * 64}), encoding="utf-8")
    return package


def test_next_version_never_reuses_existing_directory(tmp_path: Path) -> None:
    (tmp_path / "v001").mkdir()
    (tmp_path / "v004").mkdir()
    assert next_version(tmp_path) == "v005"


def test_resolver_selects_latest_checksum_valid_package(tmp_path: Path) -> None:
    _package(tmp_path, "13_rendering", "v001", "old")
    latest = _package(tmp_path, "13_rendering", "v002", "new")
    resolved = resolve_latest_package(tmp_path, "13_rendering")
    assert resolved.root == latest


def test_resolver_rejects_mutated_artifact(tmp_path: Path) -> None:
    package = _package(tmp_path, "13_rendering", "v001", "original")
    (package / "value.txt").write_text("mutated", encoding="utf-8")
    with pytest.raises(PackageResolutionError, match="checksum mismatch"):
        resolve_latest_package(tmp_path, "13_rendering")


def test_review_required_dependency_needs_explicit_opt_in(tmp_path: Path) -> None:
    package = _package(tmp_path, "13_rendering", "v001", "review", gate_status="review_required")
    with pytest.raises(PackageResolutionError, match="requires review"):
        resolve_latest_package(tmp_path, "13_rendering")
    assert resolve_latest_package(
        tmp_path,
        "13_rendering",
        allow_review_required=True,
    ).root == package


def test_every_stage_02_through_13_depends_on_immediate_predecessor() -> None:
    stages = (
        "01_video_index",
        "02_detection",
        "03_tracking",
        "04_context_crops",
        "05_quality_selection",
        "06_original_branch",
        "07_enhancement",
        "08_canonical_shape",
        "09_temporal_fitting",
        "10_expression_refinement",
        "11_neutral_rig",
        "12_emotion_presets",
        "13_rendering",
    )
    for previous, current in zip(stages, stages[1:]):
        dependencies = fixture_stage_definition(current).dependencies
        dependency_ids = {item.stage_id for item in dependencies}
        assert previous in dependency_ids, f"{current} does not consume {previous}"
        immediate = next(item for item in dependencies if item.stage_id == previous)
        assert immediate.required, f"{current} treats immediate predecessor {previous} as optional"
    assert RUNNER_STAGE_IDS[: len(stages)] == stages


def test_stage13_resume_rejects_mismatched_dependency_chain(tmp_path: Path) -> None:
    def package(stage: str, suffix: str) -> ResolvedPackage:
        root = tmp_path / stage / suffix
        root.mkdir(parents=True)
        return ResolvedPackage(stage, suffix, root, f"sha256:{stage}", "SUCCESS")

    stage08 = package("08_canonical_shape", "v001")
    stage09 = package("09_temporal_fitting", "v001")
    stage10 = package("10_expression_refinement", "v001")
    stage11 = package("11_neutral_rig", "v001")
    stage12 = package("12_emotion_presets", "v001")
    stage13 = package("13_rendering", "v001")
    dependencies = {
        key: {"path": str(item.root), "content_hash": item.content_hash}
        for key, item in {
            "stage08": stage08,
            "stage09": stage09,
            "stage10": stage10,
            "stage11": stage11,
            "stage12_emotion_presets": stage12,
        }.items()
    }
    lineage = stage13.root / "manifests" / "source_lineage.json"
    lineage.parent.mkdir(parents=True)
    lineage.write_text(json.dumps({"dependencies": dependencies}), encoding="utf-8")
    assert _stage13_chain_matches(
        stage13,
        stage08=stage08,
        stage09=stage09,
        stage10=stage10,
        stage11=stage11,
        stage12=stage12,
    )
    dependencies["stage12_emotion_presets"]["content_hash"] = "sha256:wrong"
    lineage.write_text(json.dumps({"dependencies": dependencies}), encoding="utf-8")
    assert not _stage13_chain_matches(
        stage13,
        stage08=stage08,
        stage09=stage09,
        stage10=stage10,
        stage11=stage11,
        stage12=stage12,
    )

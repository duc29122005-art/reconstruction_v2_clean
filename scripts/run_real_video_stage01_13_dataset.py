from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from classroom_face_pipeline.modular.stage13_contract import (
    EMOTION_INTENSITIES,
    EXPECTED_IMAGES_PER_IDENTITY,
    VIEWS,
    emotion_provenance,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = tuple(EMOTION_INTENSITIES)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run real video reconstruction through Stage 13 and stop at the "
            "Stage 13 rendering package."
        )
    )
    parser.add_argument("--video", type=Path, default=Path("data/videos/classroom_input_h264.mp4"))
    parser.add_argument("--output-root", type=Path, default=Path("output/real_video_stage01_13_dataset"))
    parser.add_argument("--run-id", default="real_video_stage01_13_dataset")
    parser.add_argument("--dataset-version", default=None, help="Stage 13 dataset version. Defaults to the next vNNN.")
    parser.add_argument(
        "--assemble-stage13-dataset",
        action="store_true",
        help="Optionally assemble the Stage 13 renders into a separate 13_rendering_dataset package.",
    )
    parser.add_argument("--stage02-sample-one-per-n-frames", type=int, default=30)
    parser.add_argument("--stage02-first-minute-limit-seconds", type=float, default=60.0)
    parser.add_argument("--stage02-sampling-timeline-fps", type=float, default=30.0)
    args = parser.parse_args()

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    _run(
        "run_pipeline.py",
        "--input-video",
        str(args.video.resolve()),
        "--output-root",
        str(output_root),
        "--run-id",
        args.run_id,
        *("--assemble-stage13-dataset",) if args.assemble_stage13_dataset else (),
    )

    package_root = output_root / "packages" / args.run_id
    stage13 = _latest_version_root(package_root / "13_rendering")
    _require_success(stage13)
    if not args.assemble_stage13_dataset:
        print()
        print("=== Stage 13 Output Summary ===")
        print(f"Stage 13 package: {stage13}")
        print(f"Canonical views: {stage13 / 'outputs' / 'canonical_views'}")
        print(f"Render manifest: {stage13 / 'manifests' / 'render_manifest.jsonl'}")
        print(f"Visual report: {stage13 / 'report.html'}")
        return 0

    if args.assemble_stage13_dataset:
        print("Stage 13 dataset was assembled by the canonical runner.")
        return 0
    dataset_version = args.dataset_version or _next_version(package_root / "13_rendering_dataset")
    dataset_root = package_root / "13_rendering_dataset" / dataset_version
    if dataset_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 13 dataset package: {dataset_root}")
    _assemble_stage13_dataset(package_root=package_root, stage13=stage13, dataset_root=dataset_root)

    print()
    print("=== Stage 13 Dataset Summary ===")
    print(f"Stage 13 package: {stage13}")
    print(f"Stage 13 dataset: {dataset_root}")
    print(f"Images: {dataset_root / 'images'}")
    print(f"Gallery: {dataset_root / 'reports' / 'stage13_dataset_gallery.html'}")
    print(f"Manifest: {dataset_root / 'manifests' / 'stage13_dataset_manifest.json'}")
    return 0


def _assemble_stage13_dataset(*, package_root: Path, stage13: Path, dataset_root: Path) -> None:
    if dataset_root.exists():
        raise FileExistsError(f"Refusing to overwrite immutable Stage 13 dataset package: {dataset_root}")
    dataset_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = dataset_root.parent / f".{dataset_root.name}.staging-{uuid.uuid4().hex}"
    try:
        _assemble_stage13_dataset_in_place(
            package_root=package_root,
            stage13=stage13,
            dataset_root=staging_root,
            published_version=dataset_root.name,
        )
        staging_root.rename(dataset_root)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def _assemble_stage13_dataset_in_place(
    *,
    package_root: Path,
    stage13: Path,
    dataset_root: Path,
    published_version: str,
) -> None:
    images_root = dataset_root / "images"
    manifests_root = dataset_root / "manifests"
    reports_root = dataset_root / "reports"
    model_root = dataset_root / "model"
    for path in (images_root, manifests_root, reports_root, model_root):
        path.mkdir(parents=True, exist_ok=True)

    run_id = package_root.name
    created_version = published_version
    identities = _stage13_identities(package_root, stage13)
    identities = _with_person_ids(identities)
    rows: list[dict[str, object]] = []
    identity_summaries: list[dict[str, object]] = []
    completeness_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []
    sample_specs = [
        (emotion, intensity, view)
        for emotion in EMOTIONS
        for intensity in EMOTION_INTENSITIES[emotion]
        for view in VIEWS
    ]
    expected_keys = [f"{emotion}/{intensity:.1f}/{view}" for emotion, intensity, view in sample_specs]
    if len(expected_keys) != EXPECTED_IMAGES_PER_IDENTITY:
        raise RuntimeError("Stage 13 contract drift: expected 55 required samples")
    stage_hashes = _stage_hashes(package_root, stage13)

    for identity in identities:
        identity_key = str(identity["identity_key"])
        person_id = str(identity["person_id"])
        actual_keys: list[str] = []
        missing_keys: list[str] = []
        invalid_keys: list[str] = []
        duplicate_keys: list[str] = []
        seen: set[str] = set()
        for emotion, intensity, view in sample_specs:
            sample_key = f"{emotion}/{intensity:.1f}/{view}"
            src = _stage13_render_source(
                stage13=stage13,
                identity_key=identity_key,
                emotion=emotion,
                intensity=intensity,
                view=view,
                use_legacy_layout=False,
            )
            if src is None or not src.is_file():
                missing_keys.append(sample_key)
                continue
            if sample_key in seen:
                duplicate_keys.append(sample_key)
                continue
            seen.add(sample_key)
            if emotion == "neutral":
                filename = f"neutral_{view}.png"
            else:
                filename = f"{emotion}_i{intensity:.1f}_{view}.png"
            dst = images_root / identity_key / emotion / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            width, height = _image_size(dst)
            image_checksum = _sha256(dst)
            sample_id = _sample_id(run_id, identity_key, emotion, f"{intensity:.1f}/{view}", stage_hashes["render_config_hash"])
            render_metadata = _stage13_render_metadata(
                stage13=stage13,
                identity_key=identity_key,
                emotion=emotion,
                intensity=intensity,
                view=view,
            )
            provenance = emotion_provenance(emotion)
            row = {
                "sample_id": sample_id,
                "sample_key": f"{emotion}_{intensity:.1f}_{view}",
                "run_id": run_id,
                "person_id": person_id,
                "identity_key": identity_key,
                "source_track_ids": identity.get("tracklet_ids", []),
                "source_detection_count": identity.get("source_crop_count", 0),
                "minimum_source_face_size": 60,
                "emotion": emotion,
                "emotion_source": render_metadata.get("emotion_source", provenance["emotion_source"]),
                "emotion_observed": bool(render_metadata.get("emotion_observed", provenance["emotion_observed"])),
                "intensity": intensity,
                "intensity_level": _intensity_level(emotion, intensity),
                "view": view,
                "requested_yaw": _requested_pose(view)[0],
                "requested_pitch": _requested_pose(view)[1],
                "requested_roll": 0.0,
                "effective_yaw": _requested_pose(view)[0],
                "effective_pitch": _requested_pose(view)[1],
                "effective_roll": 0.0,
                "image_path": dst.relative_to(dataset_root).as_posix(),
                "image_checksum": image_checksum,
                "width": width,
                "height": height,
                **stage_hashes,
                "render_status": "succeeded",
                "validation_status": render_metadata.get("closure_status", "review_required"),
                "created_version": created_version,
                "source_stage13_path": src.relative_to(stage13).as_posix(),
                "source_stage13_package": str(stage13),
                "canonical_shape_path": render_metadata.get("canonical_shape_path"),
                "canonical_shape_hash": render_metadata.get("canonical_shape_hash"),
                "neutral_expression_path": render_metadata.get("neutral_expression_path"),
                "neutral_jaw_pose_path": render_metadata.get("neutral_jaw_pose_path"),
                "neutral_rig_path": render_metadata.get("neutral_rig_path"),
                "neutral_rig_hash": render_metadata.get("neutral_rig_hash"),
                "emotion_preset_path": render_metadata.get("emotion_preset_path"),
                "emotion_preset_hash": render_metadata.get("emotion_preset_hash"),
                "neutral_expression_hash": render_metadata.get("neutral_expression_hash"),
                "neutral_jaw_pose_hash": render_metadata.get("neutral_jaw_pose_hash"),
                "effective_expression_hash": render_metadata.get("effective_expression_hash"),
                "effective_jaw_pose_hash": render_metadata.get("effective_jaw_pose_hash"),
                "mouth_closure_policy": render_metadata.get("mouth_closure_policy"),
                "center_lip_gap_3d": render_metadata.get("center_lip_gap_3d"),
                "mean_inner_lip_gap_3d": render_metadata.get("mean_inner_lip_gap_3d"),
                "max_inner_lip_gap_3d": render_metadata.get("max_inner_lip_gap_3d"),
                "lip_gap_ratio": render_metadata.get("lip_gap_ratio"),
                "projected_lip_gap_px": render_metadata.get("projected_lip_gap_px"),
                "mouth_cavity_area_px": render_metadata.get("mouth_cavity_area_px"),
            }
            rows.append(row)
            actual_keys.append(sample_key)
        complete = not missing_keys and not duplicate_keys and not invalid_keys and len(actual_keys) == len(expected_keys)
        status = "complete" if complete else "incomplete"
        reason_codes = []
        if missing_keys:
            reason_codes.append("CANONICAL_VIEW_MISSING")
        if duplicate_keys:
            reason_codes.append("DUPLICATE_SAMPLE")
        if invalid_keys:
            reason_codes.append("STAGE13_RENDER_FAILED")
        completeness = {
            "identity_key": identity_key,
            "person_id": person_id,
            "source_detection_count": identity.get("source_crop_count", 0),
            "minimum_source_face_size": 60,
            "expected_count": len(expected_keys),
            "actual_count": len(actual_keys),
            "missing_samples": missing_keys,
            "duplicate_samples": duplicate_keys,
            "invalid_samples": invalid_keys,
            "complete": complete,
            "status": status,
            "reason_codes": reason_codes,
        }
        completeness_rows.append(completeness)
        if not complete:
            failure_rows.append({"identity_key": identity_key, "status": status, "reason_codes": reason_codes, "missing_samples": missing_keys})
        identity_summaries.append(
            {
                **identity,
                "sample_count": len(actual_keys),
                "expected_sample_count": len(expected_keys),
                "complete": complete,
                "status": status,
                "image_root": (images_root / identity_key).relative_to(dataset_root).as_posix(),
            }
        )

    stage11_root = _latest_version_root(package_root / "11_neutral_rig")
    mesh_src = (stage11_root / "previews" / "neutral_preview_mesh.obj") if stage11_root else Path()
    if mesh_src.is_file():
        shutil.copy2(mesh_src, model_root / "neutral_preview_mesh.obj")

    metadata_root = dataset_root / "metadata"
    previews_root = dataset_root / "previews" / "identity_contact_sheets"
    metadata_root.mkdir(parents=True, exist_ok=True)
    previews_root.mkdir(parents=True, exist_ok=True)
    _write_upstream_audit_metadata(package_root=package_root, dataset_root=dataset_root, metadata_root=metadata_root, reports_root=reports_root)
    _write_parquet(
        metadata_root / "person_identity_mapping.parquet",
        [
            {
                "person_id": row["person_id"],
                "identity_key": row["identity_key"],
                "source_track_ids": row.get("tracklet_ids", []),
                "mapping_version": "person_identity_mapping_v1",
                "mapping_hash": _sample_id(run_id, str(row["identity_key"]), str(row["person_id"]), "mapping", "v1"),
            }
            for row in identity_summaries
        ],
    )
    _write_jsonl(manifests_root / "stage13_dataset_rows.jsonl", rows)
    _write_jsonl(manifests_root / "identities.jsonl", identity_summaries)
    _write_jsonl(metadata_root / "failures.jsonl", failure_rows)
    _write_csv(manifests_root / "stage13_dataset_rows.csv", rows)
    _write_parquet(metadata_root / "samples.parquet", rows)
    _write_parquet(metadata_root / "identities.parquet", identity_summaries)
    _write_parquet(metadata_root / "completeness.parquet", completeness_rows)
    _write_parquet(metadata_root / "rejected_identities.parquet", [row for row in identity_summaries if not row["complete"]])
    _write_identity_contact_sheets(previews_root, dataset_root, rows, completeness_rows)
    _write_overview(dataset_root / "previews" / "all_identities_overview.png", dataset_root, rows, identity_summaries)
    grouping_manifest = {
        "schema_name": "stage13_identity_grouping_manifest",
        "schema_version": "1.0.0",
        "split_policy": "none",
        "grouping_key": "identity_key",
        "identity_reference_field": "identity_key",
        "identities": {
            row["person_id"]: [sample["sample_key"] for sample in rows if sample["person_id"] == row["person_id"]]
            for row in identity_summaries
        },
    }
    (manifests_root / "identity_grouping_manifest.json").write_text(json.dumps(grouping_manifest, indent=2, sort_keys=True), encoding="utf-8")
    dataset_manifest = {
        "schema_name": "stage13_rendering_dataset",
        "schema_version": "1.0.0",
        "dataset_role": "stage13_intermediate_rendering",
        "source_stage": "13_rendering",
        "source_package": str(stage13),
        "image_count": len(rows),
        "person_count": len(identity_summaries),
        "identity_count": len(identity_summaries),
        "complete_person_count": sum(1 for row in completeness_rows if row["complete"]),
        "incomplete_person_count": sum(1 for row in completeness_rows if not row["complete"]),
        "rejected_person_count": 0,
        "failed_person_count": len(failure_rows),
        "complete_identity_count": sum(1 for row in completeness_rows if row["complete"]),
        "incomplete_identity_count": sum(1 for row in completeness_rows if not row["complete"]),
        "expected_images_per_person": len(expected_keys),
        "expected_images_per_identity": len(expected_keys),
        "grouping_key": "identity_key",
        "identity_reference_field": "identity_key",
        "label_fields": ["emotion", "intensity", "view"],
        "emotions": list(EMOTIONS),
        "emotion_intensities": {key: list(values) for key, values in EMOTION_INTENSITIES.items()},
        "views": list(VIEWS),
        "dataset_kind": "3d_model_canonical_geometry_renders",
        "layout": "images/<identity_key>/<emotion>/<emotion>_i<intensity>_<view>.png (neutral omits intensity)",
        "split_policy": "none",
        "minimum_source_face_size": 60,
        "texture_required": False,
        "context_required": False,
        "degradation_required": False,
        "samples": "metadata/samples.parquet",
        "identities": "metadata/identities.parquet",
        "completeness": "metadata/completeness.parquet",
    }
    (manifests_root / "stage13_dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2, sort_keys=True), encoding="utf-8")
    (metadata_root / "dataset_summary.json").write_text(json.dumps(dataset_manifest, indent=2, sort_keys=True), encoding="utf-8")
    (dataset_root / "input_manifest.json").write_text(json.dumps({"source_stage13": str(stage13), "source_package_root": str(package_root)}, indent=2, sort_keys=True), encoding="utf-8")
    (dataset_root / "schema_manifest.json").write_text(json.dumps({"schema_name": "stage13_rendering_dataset", "schema_version": "1.0.0"}, indent=2, sort_keys=True), encoding="utf-8")
    (dataset_root / "config_snapshot.yaml").write_text(
        f"split_policy: none\nexpected_images_per_identity: {len(expected_keys)}\n",
        encoding="utf-8",
    )
    _write_gallery(reports_root / "identity_summary.html", rows, identity_summaries=identity_summaries)
    _write_gallery(reports_root / "incomplete_identity_gallery.html", rows, identity_summaries=[row for row in identity_summaries if not row["complete"]])
    _write_failure_report(reports_root / "failure_report.html", failure_rows)
    review_count = sum(1 for row in rows if row.get("validation_status") != "passed")
    complete_count = sum(1 for row in completeness_rows if row["complete"])
    approved = complete_count == len(identity_summaries) and review_count == 0 and not failure_rows
    terminal_status = "SUCCESS" if approved else "PARTIAL_SUCCESS"
    gate_status = "approved" if approved else "review_required"
    dataset_manifest["review_required_sample_count"] = review_count
    dataset_manifest["gate_status"] = gate_status
    dataset_manifest["terminal_status"] = terminal_status
    (manifests_root / "stage13_dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2, sort_keys=True), encoding="utf-8")
    (metadata_root / "dataset_summary.json").write_text(json.dumps(dataset_manifest, indent=2, sort_keys=True), encoding="utf-8")
    (dataset_root / terminal_status).write_text(json.dumps({"terminal_status": terminal_status, "gate_status": gate_status, "image_count": len(rows), "person_count": len(identity_summaries)}, sort_keys=True), encoding="utf-8")
    _write_gallery(reports_root / "stage13_dataset_gallery.html", rows)
    (dataset_root / "package_hash.txt").write_text(_tree_hash(dataset_root), encoding="utf-8")


def _write_upstream_audit_metadata(*, package_root: Path, dataset_root: Path, metadata_root: Path, reports_root: Path) -> None:
    stage02 = _latest_version_root(package_root / "02_detection") or package_root / "02_detection" / "missing"
    stage03 = _latest_version_root(package_root / "03_tracking") or package_root / "03_tracking" / "missing"
    detections_jsonl = stage02 / "detections" / "detections.jsonl"
    detections_rows = _read_jsonl(detections_jsonl) if detections_jsonl.is_file() else []
    if detections_rows:
        _write_parquet(metadata_root / "detections.parquet", detections_rows)
    detections_parquet = stage02 / "detections" / "detections.parquet"
    if detections_parquet.is_file():
        shutil.copy2(detections_parquet, metadata_root / "detections.parquet")

    identity_registry = stage03 / "tracking" / "identity_registry.parquet"
    if identity_registry.is_file():
        shutil.copy2(identity_registry, metadata_root / "identity_registry.parquet")
    else:
        _write_parquet(metadata_root / "identity_registry.parquet", _synthesize_identity_registry(stage03))

    person_mapping = stage03 / "tracking" / "person_identity_mapping.parquet"
    if person_mapping.is_file():
        shutil.copy2(person_mapping, metadata_root / "person_identity_mapping.parquet")

    lineage = stage03 / "tracking" / "detection_identity_lineage.parquet"
    if lineage.is_file():
        shutil.copy2(lineage, metadata_root / "detection_identity_lineage.parquet")
    else:
        _write_parquet(metadata_root / "detection_identity_lineage.parquet", _synthesize_detection_identity_lineage(stage03))

    _copy_optional_tree(stage02 / "reports", reports_root)
    _copy_optional_tree(stage03 / "reports", reports_root)
    _copy_optional_tree(stage02 / "previews", dataset_root / "previews")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _synthesize_identity_registry(stage03: Path) -> list[dict[str, object]]:
    identities_path = stage03 / "tracking" / "identity_candidates.jsonl"
    tracklets_path = stage03 / "tracking" / "tracklets.jsonl"
    identities = _read_jsonl(identities_path) if identities_path.is_file() else []
    tracklets = {str(row["tracklet_id"]): row for row in _read_jsonl(tracklets_path)} if tracklets_path.is_file() else {}
    rows = []
    for identity in sorted(identities, key=lambda row: str(row.get("identity_key", ""))):
        track_ids = [str(item) for item in identity.get("member_tracklet_ids", [])]
        frame_ids = []
        detections = []
        for track_id in track_ids:
            track = tracklets.get(track_id, {})
            frame_ids.extend([int(track["start_frame"]), int(track["end_frame"])] if "start_frame" in track and "end_frame" in track else [])
            detections.extend(track.get("observation_detection_ids", []))
        rows.append(
            {
                "identity_key": identity.get("identity_key"),
                "source_track_ids": track_ids,
                "representative_track_id": track_ids[0] if track_ids else None,
                "identity_status": "approved" if identity.get("ambiguity_status") == "unambiguous" else "review_required",
                "tracking_confidence": identity.get("grouping_confidence"),
                "id_switch_risk": 0.0,
                "frame_count": len(set(frame_ids)),
                "valid_frame_count": len(set(frame_ids)),
                "detection_count": len(detections),
                "max_face_size": None,
                "median_face_size": None,
                "pose_coverage": "unknown",
                "eligible_for_reconstruction": identity.get("ambiguity_status") == "unambiguous",
                "eligibility_reason": None,
                "stage_03_package_hash": _package_hash(stage03),
            }
        )
    return rows


def _synthesize_detection_identity_lineage(stage03: Path) -> list[dict[str, object]]:
    identities_path = stage03 / "tracking" / "identity_candidates.jsonl"
    observations_path = stage03 / "tracking" / "track_observations.jsonl"
    identities = _read_jsonl(identities_path) if identities_path.is_file() else []
    observations = _read_jsonl(observations_path) if observations_path.is_file() else []
    identity_by_track = {
        str(track_id): str(identity.get("identity_key"))
        for identity in identities
        for track_id in identity.get("member_tracklet_ids", [])
    }
    return [
        {
            "video_id": None,
            "frame_id": row.get("frame_index"),
            "detection_id": row.get("detection_id"),
            "track_id": row.get("tracklet_id"),
            "identity_key": identity_by_track.get(str(row.get("tracklet_id"))),
            "stage02_status": "tracked",
            "stage03_status": "assigned",
            "stage04_status": "not_evaluated",
            "stage05_selected_for_reconstruction": False,
            "stage05_selected_for_context": False,
            "stage08_used_for_shape": False,
            "stage09_used_for_fitting": False,
            "stage13_identity_status": "not_evaluated",
            "stage13_dataset_path": None,
            "exclusion_reason": None,
        }
        for row in observations
    ]


def _copy_optional_tree(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.rglob("*"):
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def _stage13_identities(package_root: Path, stage13: Path) -> list[dict[str, object]]:
    stage13_identity_root = stage13 / "outputs" / "canonical_views"
    rendered_identity_keys = sorted(
        path.name
        for path in stage13_identity_root.iterdir()
        if path.is_dir() and path.name.startswith("identity_")
    ) if stage13_identity_root.is_dir() else []
    stage09_root = _latest_version_root(package_root / "09_temporal_fitting")
    stage09_manifest = (
        stage09_root / "manifests" / "frame_sequence_manifest.json"
        if stage09_root is not None
        else Path("__missing_stage09_manifest__")
    )
    if stage09_manifest.is_file():
        payload = json.loads(stage09_manifest.read_text(encoding="utf-8"))
        frames = payload.get("frames", [])
        identities: dict[str, dict[str, object]] = {}
        for frame in frames:
            identity_key = str(frame.get("identity_key", "identity_unknown"))
            entry = identities.setdefault(
                identity_key,
                {
                    "identity_key": identity_key,
                    "tracklet_ids": set(),
                    "source_frame_indices": [],
                    "source_crop_count": 0,
                },
            )
            entry["source_crop_count"] = int(entry["source_crop_count"]) + 1
            if frame.get("tracklet_id") is not None:
                entry["tracklet_ids"].add(str(frame["tracklet_id"]))
            if frame.get("source_frame_index") is not None:
                entry["source_frame_indices"].append(int(frame["source_frame_index"]))
        if identities:
            rows = []
            for entry in identities.values():
                rows.append(
                    {
                        **entry,
                        "tracklet_ids": sorted(entry["tracklet_ids"]),
                        "source_frame_indices": sorted(entry["source_frame_indices"]),
                    }
                )
            by_key = {str(row["identity_key"]): row for row in rows}
            if rendered_identity_keys:
                return [
                    by_key.get(
                        identity_key,
                        {
                            "identity_key": identity_key,
                            "tracklet_ids": [],
                            "source_frame_indices": [],
                            "source_crop_count": 0,
                        },
                    )
                    for identity_key in rendered_identity_keys
                ]
            return sorted(rows, key=lambda row: str(row["identity_key"]))
    if rendered_identity_keys:
        return [
            {
                "identity_key": identity_key,
                "tracklet_ids": [],
                "source_frame_indices": [],
                "source_crop_count": 0,
            }
            for identity_key in rendered_identity_keys
        ]
    return [{"identity_key": "identity_unknown", "tracklet_ids": [], "source_frame_indices": [], "source_crop_count": 0}]


def _with_person_ids(identities: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for index, identity in enumerate(sorted(identities, key=lambda row: str(row["identity_key"])), start=1):
        rows.append({**identity, "person_id": f"person_{index:04d}"})
    return rows


def _has_legacy_single_identity_layout(stage13: Path) -> bool:
    return all((stage13 / "outputs" / "canonical_views" / emotion / f"{view}.png").is_file() for emotion in EMOTIONS for view in VIEWS)


def _has_intensity_layout(stage13: Path, identities: list[dict[str, object]]) -> bool:
    return any(
        (
            stage13
            / "outputs"
            / "canonical_views"
            / str(identity["identity_key"])
            / "happy"
            / "intensity_0.5"
            / "front.png"
        ).is_file()
        for identity in identities
    )


def _stage13_render_source(*, stage13: Path, identity_key: str, emotion: str, intensity: float, view: str, use_legacy_layout: bool) -> Path | None:
    intensity_key = _stage13_intensity_directory(intensity)
    intensity_layout = (
        stage13
        / "outputs"
        / "canonical_views"
        / identity_key
        / emotion
        / intensity_key
        / f"{view}.png"
    )
    if intensity_layout.is_file():
        return intensity_layout
    identity_layout = stage13 / "outputs" / "canonical_views" / identity_key / emotion / f"{view}.png"
    if identity_layout.is_file():
        return identity_layout
    if use_legacy_layout:
        return stage13 / "outputs" / "canonical_views" / emotion / f"{view}.png"
    return None


def _stage13_render_metadata(*, stage13: Path, identity_key: str, emotion: str, intensity: float, view: str) -> dict[str, object]:
    intensity_path = stage13 / "renders" / "exact" / identity_key / emotion / _stage13_intensity_directory(intensity) / view / "render_metadata.json"
    path = intensity_path if intensity_path.is_file() else stage13 / "renders" / "exact" / identity_key / emotion / view / "render_metadata.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _stage13_intensity_directory(intensity: float) -> str:
    return f"intensity_{float(intensity):g}"


def _stage_hashes(package_root: Path, stage13: Path) -> dict[str, object]:
    stage08 = _latest_version_root(package_root / "08_canonical_shape")
    stage09 = _latest_version_root(package_root / "09_temporal_fitting")
    stage10 = _latest_version_root(package_root / "10_expression_refinement")
    stage11 = _latest_version_root(package_root / "11_neutral_rig")
    stage12 = _latest_version_root(package_root / "12_emotion_presets")
    return {
        "canonical_shape_hash": _file_hash_or_none(stage08 / "shape" / "shape_coefficients.npy") if stage08 else None,
        "topology_hash": _file_hash_or_none(stage08 / "shape" / "topology_faces.npy") if stage08 else None,
        "stage_08_hash": _package_hash(stage08) if stage08 else None,
        "stage_09_hash": _package_hash(stage09) if stage09 is not None else None,
        "stage_10_hash": _package_hash(stage10) if stage10 else None,
        "stage_11_hash": _package_hash(stage11) if stage11 is not None else None,
        "stage_12_hash": _package_hash(stage12) if stage12 else None,
        "stage_13_hash": _package_hash(stage13),
        "render_config_hash": _file_hash_or_none(stage13 / "canonical_pose_validation.json") or _tree_hash(stage13),
    }


def _latest_version_root(stage_root: Path) -> Path | None:
    versions = sorted(
        (
            path
            for path in stage_root.iterdir()
            if path.is_dir() and path.name.startswith("v") and path.name[1:].isdigit()
        ),
        key=lambda path: int(path.name[1:]),
    ) if stage_root.is_dir() else []
    return versions[-1] if versions else None


def _package_hash(root: Path) -> str | None:
    for rel in ("package_hash.txt", "content_hash.json", "SUCCESS", "PARTIAL_SUCCESS"):
        path = root / rel
        if path.is_file():
            if path.suffix == ".txt":
                return path.read_text(encoding="utf-8").strip()
            return _sha256(path)
    return None


def _file_hash_or_none(path: Path) -> str | None:
    return _sha256(path) if path.is_file() else None


def _requested_pose(view: str) -> tuple[float, float]:
    poses = {
        "front": (0.0, 0.0),
        "right_15": (15.0, 0.0),
        "left_15": (-15.0, 0.0),
        "up_15": (0.0, -15.0),
        "down_15": (0.0, 15.0),
    }
    return poses[view]


def _intensity(emotion: str) -> float:
    return {"neutral": 0.0, "happy": 0.8, "sad": 0.9}[emotion]


def _intensity_level(emotion: str, intensity: float) -> str:
    if emotion == "neutral":
        return "neutral"
    return {
        0.5: "mild",
        0.8: "moderate",
        1.0: "standard",
        1.3: "strong",
        1.5: "very_strong",
    }.get(float(intensity), "legacy_default")


def _sample_id(run_id: str, identity_key: str, emotion: str, view: str, config_hash: object) -> str:
    payload = "|".join([run_id, identity_key, emotion, view, str(config_hash)])
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _image_size(path: Path) -> tuple[int, int]:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return int(image.shape[1]), int(image.shape[0])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "package_hash.txt"):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return "sha256:" + digest.hexdigest()


def _next_version(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    versions = []
    for child in root.iterdir():
        if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
            versions.append(int(child.name[1:]))
    return f"v{(max(versions) + 1) if versions else 1:03d}"


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = []
    for row in rows:
        normalized.append({key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    pd.DataFrame(normalized).to_parquet(path, index=False, engine="fastparquet")


def _write_identity_contact_sheets(root: Path, dataset_root: Path, rows: list[dict[str, object]], completeness_rows: list[dict[str, object]]) -> None:
    import cv2
    import numpy as np

    by_person = {row["person_id"]: row for row in completeness_rows}
    rows_by_person: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        rows_by_person.setdefault(str(row["person_id"]), []).append(row)
    for person_id, person_rows in rows_by_person.items():
        cells = []
        labels = []
        state_rows = sorted(
            {(str(row["emotion"]), float(row.get("intensity", _intensity(str(row["emotion"]))))) for row in person_rows},
            key=lambda item: (
                EMOTIONS.index(item[0]),
                item[1],
            ),
        )
        for emotion, intensity in state_rows:
            for view in VIEWS:
                match = next(
                    (
                        row
                        for row in person_rows
                        if row["emotion"] == emotion
                        and float(row.get("intensity", _intensity(emotion))) == intensity
                        and row["view"] == view
                    ),
                    None,
                )
                if match is None:
                    image = np.zeros((256, 256, 3), dtype=np.uint8)
                    label = f"{emotion} i={intensity:.1f}/{view}\nMISSING"
                else:
                    image = cv2.imread(str(dataset_root / str(match["image_path"])))
                    label = (
                        f"{person_id}\n{str(match['identity_key'])[:12]}\n"
                        f"{emotion} i={intensity:.1f}/{view}\n"
                        f"{by_person.get(person_id, {}).get('status', '')}"
                    )
                cells.append(image)
                labels.append(label)
        _write_sheet(root / f"{person_id}_{len(cells)}_views.png", cells, labels, cols=5)


def _write_overview(path: Path, dataset_root: Path, rows: list[dict[str, object]], identities: list[dict[str, object]]) -> None:
    import cv2
    import numpy as np

    cells = []
    labels = []
    for identity in identities:
        identity_key = str(identity["identity_key"])
        person_id = str(identity["person_id"])
        front = next((row for row in rows if row["person_id"] == person_id and row["emotion"] == "neutral" and row["view"] == "front"), None)
        image = cv2.imread(str(dataset_root / str(front["image_path"]))) if front else np.zeros((256, 256, 3), dtype=np.uint8)
        cells.append(image)
        labels.append(f"{person_id}\n{identity_key[:12]}\nframes={identity.get('source_crop_count')}\n{identity.get('status')}")
    _write_sheet(path, cells, labels, cols=min(5, max(1, len(cells))))


def _write_sheet(path: Path, images: list[object], labels: list[str], *, cols: int) -> None:
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, label_h = 240, 240, 54
    rows = int((len(images) + cols - 1) / cols)
    canvas = np.full((rows * (cell_h + label_h), cols * cell_w, 3), 24, dtype=np.uint8)
    for idx, image in enumerate(images):
        if image is None:
            image = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        h, w = image.shape[:2]
        scale = min(cell_w / max(w, 1), cell_h / max(h, 1))
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        row, col = divmod(idx, cols)
        y0 = row * (cell_h + label_h)
        x0 = col * cell_w
        y = y0 + (cell_h - resized.shape[0]) // 2
        x = x0 + (cell_w - resized.shape[1]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized[:, :, :3]
        for line_idx, line in enumerate(labels[idx].split("\n")):
            cv2.putText(canvas, line, (x0 + 8, y0 + cell_h + 16 + line_idx * 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def _write_failure_report(path: Path, failures: list[dict[str, object]]) -> None:
    rows = "".join(f"<tr><td>{row['identity_key']}</td><td>{','.join(row.get('reason_codes', []))}</td><td>{','.join(row.get('missing_samples', []))}</td></tr>" for row in failures)
    path.write_text(f"<!doctype html><html><body><h1>Stage 13 Identity Failures</h1><table>{rows}</table></body></html>", encoding="utf-8")


def _write_gallery(path: Path, rows: list[dict[str, object]], *, identity_summaries: list[dict[str, object]] | None = None) -> None:
    cells = []
    for row in rows:
        label = f"{row.get('person_id')} / {row['identity_key']} / {row['emotion']} / {row['view']}"
        cells.append(
            "<figure>"
            f"<img src='../{row['image_path']}' alt='{label}'>"
            f"<figcaption>{label}</figcaption>"
            "</figure>"
        )
    html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Stage 13 Canonical Render Dataset</title>
  <style>
    body { background: #111; color: #eee; font-family: Arial, sans-serif; margin: 24px; }
    .grid { display: grid; grid-template-columns: repeat(5, minmax(160px, 1fr)); gap: 14px; }
    figure { margin: 0; background: #1c1c1c; padding: 8px; border: 1px solid #333; }
    img { width: 100%; height: auto; display: block; background: #000; }
    figcaption { margin-top: 6px; font-size: 13px; color: #ddd; }
  </style>
</head>
<body>
  <h1>Stage 13 Canonical Render Dataset</h1>
  <p>Geometry/clay renders grouped by identity. No train/val/test split.</p>
  <div class="grid">
""" + "\n".join(cells) + """
  </div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _run(script: str, *args: str) -> None:
    command = [sys.executable, str(REPO_ROOT / script), *args]
    print("RUN", " ".join(command))
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _require_success(path: Path) -> None:
    if not any((path / marker).is_file() for marker in ("SUCCESS", "PARTIAL_SUCCESS")):
        raise FileNotFoundError(f"Missing terminal marker: {path}")


if __name__ == "__main__":
    raise SystemExit(main())

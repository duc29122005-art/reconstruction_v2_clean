from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classroom_face_pipeline.modular.adapters.expression_refinement_adapter import (
    ExpressionRefinementResult,
    TemporalSmoothingExpressionRefinementAdapter,
)
from classroom_face_pipeline.modular.foundation import canonical_hash, canonical_json_bytes, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.packages.artifact_manifest import build_artifact_manifest
from classroom_face_pipeline.modular.packages.hashing import calculate_archive_hash, calculate_content_hash
from classroom_face_pipeline.modular.package_resolution import next_version, resolve_latest_package


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 10 from an immutable Stage 09 package without loading DECA.")
    parser.add_argument("--output-root", type=Path, default=Path("output/stage10_real_probe"))
    parser.add_argument("--run-id", default="stage10_real_probe")
    parser.add_argument("--reuse-package-root", type=Path, required=True, help="Root containing upstream packages, e.g. output/.../packages/<run_id>")
    parser.add_argument("--stage09-version", required=True)
    parser.add_argument("--stage10-backend", choices=("temporal_smoothing", "smoothing"), default="temporal_smoothing")
    parser.add_argument("--package-version", default=None)
    args = parser.parse_args()

    upstream_root = args.reuse_package_root.resolve()
    stage09 = _resolve_stage09_dependency(upstream_root, args.stage09_version)
    output_root = args.output_root.resolve()
    stage_root = output_root / "packages" / args.run_id / "10_expression_refinement"
    version = args.package_version or next_version(stage_root)
    package_root = stage_root / version
    if package_root.exists():
        raise FileExistsError(f"Refusing to overwrite immutable Stage 10 package: {package_root}")
    package_root.mkdir(parents=True, exist_ok=False)

    adapter = TemporalSmoothingExpressionRefinementAdapter()
    expression = np.load(stage09["expression"])
    frame_valid = np.load(stage09["frame_valid"])
    sequence_payload = json.loads(stage09["sequence"].read_text(encoding="utf-8"))
    frames = sequence_payload["frames"]
    source_frame_indices = [int(row["source_frame_index"]) for row in frames]
    expression_checksum_before = file_sha256(stage09["expression"])
    identity_results: dict[str, ExpressionRefinementResult] = {}
    effective = np.full_like(expression, np.nan, dtype=np.float32)
    delta = np.full_like(expression, np.nan, dtype=np.float32)
    rollback = np.ones((len(frames),), dtype=np.bool_)
    regional = np.zeros((len(frames), 7), dtype=np.float32)
    by_identity: dict[str, list[int]] = {}
    for index, frame in enumerate(frames):
        by_identity.setdefault(str(frame["identity_key"]), []).append(index)
    for identity_key in sorted(by_identity):
        indices = np.asarray(by_identity[identity_key], dtype=np.int64)
        local = adapter.refine_sequence(
            temporal_fit={
                "identity_key": identity_key,
                "expression_coefficients": expression[indices],
                "frame_valid": frame_valid[indices],
                "ordered_frame_manifest_hash": sequence_payload["ordered_frame_manifest_hash"],
                "baseline_expression_hash": expression_checksum_before,
                "source_frame_indices": [source_frame_indices[index] for index in indices],
            },
            original_evidence={"identity_key": identity_key, "sequence_length": len(indices)},
            enhanced_evidence=None,
            device_context=None,
        )
        identity_results[identity_key] = local
        effective[indices] = np.asarray(local.effective_refined_expression, dtype=np.float32)
        delta[indices] = np.asarray(local.refinement_delta, dtype=np.float32)
        rollback[indices] = np.asarray(local.rollback_mask, dtype=np.bool_)
        local_regional = np.asarray(local.regional_confidence, dtype=np.float32)
        if local_regional.shape == regional[indices].shape:
            regional[indices] = local_regional
    result = ExpressionRefinementResult(
        refinement_delta=delta,
        effective_refined_expression=effective,
        regional_confidence=regional,
        rollback_mask=rollback,
        rollback_evidence={"identity_count": len(identity_results)},
        refinement_metrics={
            "identity_count": len(identity_results),
            "failed_identity_count": 0,
            "filter_scope": "identity_partition_and_contiguous_valid_segments",
        },
        model_manifest_hash=adapter.model_descriptor.manifest_hash,
        ordered_frame_manifest_hash=sequence_payload["ordered_frame_manifest_hash"],
        baseline_expression_hash=expression_checksum_before,
    )
    if file_sha256(stage09["expression"]) != expression_checksum_before:
        raise RuntimeError("LINEAGE_TEMPORAL_EXPRESSION_HASH_MISMATCH")

    _write_stage10_package(
        package_root=package_root,
        output_root=output_root,
        run_id=args.run_id,
        stage09=stage09,
        upstream_root=upstream_root,
        adapter=adapter,
        result=result,
        identity_results=identity_results,
        frames=frames,
    )
    archive_hash = calculate_archive_hash(package_root)
    print(f"Stage10 package: {package_root}")
    print(f"Archive hash: {archive_hash}")
    print(f"Preview: {package_root / 'previews' / 'raw_vs_refined_expression.png'}")
    print(f"Video: {package_root / 'previews' / 'raw_vs_refined_expression.mp4'}")
    return 0


def _resolve_stage09_dependency(upstream_root: Path, version: str) -> dict[str, Path]:
    package_dir = upstream_root / "09_temporal_fitting" / version
    required = {
        "package_dir": package_dir,
        "artifact_manifest": package_dir / "artifact_manifest.json",
        "expression": package_dir / "parameters" / "expression_coefficients.npy",
        "jaw": package_dir / "parameters" / "jaw_pose.npy",
        "frame_valid": package_dir / "confidence" / "frame_valid.npy",
        "sequence": package_dir / "manifests" / "frame_sequence_manifest.json",
        "source_lineage": package_dir / "manifests" / "source_lineage.json",
    }
    missing = [str(path) for key, path in required.items() if key != "package_dir" and not path.is_file()]
    if missing:
        raise FileNotFoundError("Stage 09 dependency is incomplete:\n" + "\n".join(missing))
    return required


def _write_stage10_package(
    *,
    package_root: Path,
    output_root: Path,
    run_id: str,
    stage09: dict[str, Path],
    upstream_root: Path,
    adapter: TemporalSmoothingExpressionRefinementAdapter,
    result,
    identity_results: dict[str, ExpressionRefinementResult],
    frames: list[dict[str, object]],
) -> None:
    _write_npy(package_root / "parameters" / "refinement_delta.npy", np.asarray(result.refinement_delta, dtype=np.float32))
    _write_npy(package_root / "parameters" / "effective_refined_expression.npy", np.asarray(result.effective_refined_expression, dtype=np.float32))
    _write_npy(package_root / "rollback" / "rollback_mask.npy", np.asarray(result.rollback_mask, dtype=np.bool_))
    for identity_key, identity_result in sorted(identity_results.items()):
        identity_root = package_root / "parameters" / "identities" / identity_key
        _write_npy(
            identity_root / "effective_refined_expression.npy",
            np.asarray(identity_result.effective_refined_expression, dtype=np.float32),
        )
        _write_npy(
            identity_root / "refinement_delta.npy",
            np.asarray(identity_result.refinement_delta, dtype=np.float32),
        )
        _write_npy(
            identity_root / "rollback_mask.npy",
            np.asarray(identity_result.rollback_mask, dtype=np.bool_),
        )
    (package_root / "metrics").mkdir(parents=True, exist_ok=True)
    (package_root / "metrics" / "refinement_metrics.json").write_text(json.dumps(_plain(result.refinement_metrics), sort_keys=True), encoding="utf-8")
    (package_root / "metrics" / "stage_refinement_summary.json").write_text(
        json.dumps(
            {
                "schema_name": "expression_refinement_package",
                "sequence_length": len(frames),
                "failed_identity_count": 0,
                "stage10_only_external_dependency": True,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        package_root / "rollback" / "rollback_evidence.jsonl",
        [
            {
                "sequence_index": idx,
                "source_frame_index": int(frames[idx]["source_frame_index"]),
                "rollback": bool(np.asarray(result.rollback_mask, dtype=np.bool_)[idx]),
            }
            for idx in range(len(frames))
        ],
    )
    _write_previews(
        package_root / "previews",
        frames,
        np.load(stage09["expression"]),
        np.asarray(result.effective_refined_expression, dtype=np.float32),
        np.asarray(result.refinement_delta, dtype=np.float32),
        np.asarray(result.rollback_mask, dtype=np.bool_),
        upstream_root=upstream_root,
    )
    dependency_reference = {
        "schema_name": "external_stage_dependency_reference",
        "schema_version": "1.0.0",
        "source_run_id": upstream_root.name,
        "source_stage": "09_temporal_fitting",
        "source_version": stage09["package_dir"].name,
        "source_package": str(stage09["package_dir"]),
        "artifact_manifest_checksum": file_sha256(stage09["artifact_manifest"]),
        "expression_checksum": file_sha256(stage09["expression"]),
        "jaw_pose_checksum": file_sha256(stage09["jaw"]),
        "frame_valid_checksum": file_sha256(stage09["frame_valid"]),
        "frame_sequence_manifest_checksum": file_sha256(stage09["sequence"]),
        "immutable": True,
    }
    (package_root / "manifests").mkdir(parents=True, exist_ok=True)
    (package_root / "manifests" / "stage09_dependency_reference.json").write_text(json.dumps(dependency_reference, sort_keys=True), encoding="utf-8")
    (package_root / "manifests" / "source_lineage.json").write_text(
        json.dumps(
            {
                "stage09_external_dependency": dependency_reference,
                "ordered_frame_manifest_hash": result.ordered_frame_manifest_hash,
                "stage09_expression_coefficients_hash": result.baseline_expression_hash,
                "stage10_stage_local_consumer": True,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (package_root / "manifests" / "refinement_policy.json").write_text(
        json.dumps(
            {
                "schema_name": "stage10_refinement_policy",
                "schema_version": "1.0.0",
                "window_radius": adapter.window_radius,
                "filter_scope": "contiguous_valid_segments",
                "maximum_allowed_delta_l2": adapter.maximum_delta_l2,
                "maximum_allowed_rollback_ratio": 0.25,
                "preserve_stage09_raw_output": True,
                "modify_shape": False,
                "modify_head_pose": False,
                "modify_camera": False,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (package_root / "outputs").mkdir(parents=True, exist_ok=True)
    (package_root / "outputs" / "expression_refinement_package.json").write_text(
        json.dumps(
            {
                "schema_name": "expression_refinement_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "baseline_expression_source": "external_stage09_immutable_reference",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    descriptors = _descriptors(package_root)
    artifact_manifest = build_artifact_manifest(package_root, descriptors)
    (package_root / "artifact_manifest.json").write_bytes(canonical_json_bytes(artifact_manifest))
    package_manifest = {
        "schema_name": "stage_package",
        "schema_version": "1.0.0",
        "run_id": run_id,
        "stage_id": "10_expression_refinement",
        "version": int(package_root.name[1:]),
        "display_version": package_root.name,
        "attempt_id": f"{run_id}:10_expression_refinement:{package_root.name}:stage_local",
        "stage_definition_hash": canonical_hash({"stage_id": "10_expression_refinement", "stage_local_external_dependency": True}),
        "output_schema": {"name": "expression_refinement_package", "version": "1.0.0"},
    }
    (package_root / "package_manifest.json").write_bytes(canonical_json_bytes(package_manifest))
    semantic_manifest = SemanticManifest(
        stage_definition_hash=package_manifest["stage_definition_hash"],
        resolved_inputs=(dependency_reference,),
        input_identity_hashes=(
            dependency_reference["artifact_manifest_checksum"],
            dependency_reference["expression_checksum"],
            dependency_reference["frame_valid_checksum"],
            dependency_reference["frame_sequence_manifest_checksum"],
        ),
    )
    content_hash = calculate_content_hash(
        package_root=package_root,
        artifact_manifest=artifact_manifest,
        semantic_manifest=semantic_manifest,
    )
    (package_root / "content_hash.json").write_bytes(canonical_json_bytes({"hash_algorithm": "sha256", "content_hash": content_hash}))
    (package_root / "SUCCESS").write_bytes(canonical_json_bytes({"terminal_status": "SUCCESS", "content_hash": content_hash, "package_schema_version": "1.0.0"}))


def _descriptors(root: Path) -> list[ArtifactDescriptor]:
    roles = {
        "parameters/refinement_delta.npy": "refinement_delta",
        "parameters/effective_refined_expression.npy": "effective_refined_expression",
        "rollback/rollback_mask.npy": "rollback_mask",
        "rollback/rollback_evidence.jsonl": "rollback_evidence",
        "metrics/refinement_metrics.json": "refinement_metrics",
        "metrics/stage_refinement_summary.json": "refinement_metrics",
        "previews/raw_vs_refined_expression.png": "refinement_preview",
        "previews/raw_vs_refined_expression.mp4": "refinement_preview",
        "previews/expression_delta_plot.png": "refinement_preview",
        "previews/raw_vs_refined_face_overlay.mp4": "refinement_preview",
        "previews/raw_vs_refined_face_overlay.png": "refinement_preview",
        "manifests/stage09_dependency_reference.json": "effective_evidence_source_manifest",
        "manifests/source_lineage.json": "effective_evidence_source_manifest",
        "manifests/refinement_policy.json": "refinement_metrics",
        "outputs/expression_refinement_package.json": "expression_refinement_package",
    }
    descriptors = []
    for relative, role in roles.items():
        path = root / relative
        media = _media_type(path)
        shape = dtype = None
        if path.suffix == ".npy":
            array = np.load(path)
            shape = tuple(array.shape)
            dtype = str(array.dtype)
        descriptors.append(
            ArtifactDescriptor(
                relative_path=relative,
                semantic_role=role,
                media_type=media,
                checksum=file_sha256(path),
                size_bytes=path.stat().st_size,
                shape=shape,
                dtype=dtype,
            )
        )
    return descriptors


def _write_previews(
    out: Path,
    frames: list[dict[str, object]],
    baseline: np.ndarray,
    refined: np.ndarray,
    delta: np.ndarray,
    rollback: np.ndarray,
    *,
    upstream_root: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw_norm = np.linalg.norm(baseline, axis=1)
    refined_norm = np.linalg.norm(refined, axis=1)
    delta_norm = np.linalg.norm(delta, axis=1)
    jaw = _load_optional_npy(upstream_root / "09_temporal_fitting" / "v001" / "parameters" / "jaw_pose.npy")
    jaw_norm = np.linalg.norm(jaw, axis=1) if jaw is not None else np.zeros_like(raw_norm)
    max_value = max(float(np.nanmax(raw_norm)), float(np.nanmax(refined_norm)), 1e-6)
    max_delta = max(float(np.nanmax(delta_norm)), 1e-6)
    images = []
    for idx, row in enumerate(frames):
        canvas = np.full((460, 820, 3), 24, dtype=np.uint8)
        _draw_text(canvas, "Stage 10 Expression Refinement Package", 30, 36, 0.7)
        _draw_text(canvas, f"row {idx:03d} -> source frame {int(row['source_frame_index'])}  rollback={bool(rollback[idx])}", 30, 66, 0.5)
        _draw_bar(canvas, "Stage09 raw expression norm", float(raw_norm[idx]), max_value, 80, 135, (62, 114, 255))
        _draw_bar(canvas, "Stage10 refined expression norm", float(refined_norm[idx]), max_value, 80, 200, (40, 190, 90))
        _draw_bar(canvas, "refinement delta norm", float(delta_norm[idx]), max_delta, 80, 265, (0, 160, 255))
        _draw_text(canvas, "raw first 8:     " + np.array2string(baseline[idx, :8], precision=3, suppress_small=True), 80, 350, 0.43)
        _draw_text(canvas, "refined first 8: " + np.array2string(refined[idx, :8], precision=3, suppress_small=True), 80, 380, 0.43)
        _draw_text(canvas, "delta first 8:   " + np.array2string(delta[idx, :8], precision=3, suppress_small=True), 80, 410, 0.43)
        images.append(canvas)
    cols = 3
    rows = int(np.ceil(len(images) / cols))
    sheet = np.full((rows * 230, cols * 410, 3), 18, dtype=np.uint8)
    for idx, image in enumerate(images):
        thumb = cv2.resize(image, (410, 230), interpolation=cv2.INTER_AREA)
        r, c = divmod(idx, cols)
        sheet[r * 230 : (r + 1) * 230, c * 410 : (c + 1) * 410] = thumb
    cv2.imwrite(str(out / "raw_vs_refined_expression.png"), sheet)
    writer = cv2.VideoWriter(str(out / "raw_vs_refined_expression.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (820, 460))
    for image in images:
        writer.write(image)
    writer.release()
    _write_expression_plot(out / "expression_delta_plot.png", frames, raw_norm, refined_norm, jaw_norm, delta_norm, rollback)
    _write_face_overlay(out, frames, baseline, refined, delta_norm, rollback, upstream_root)


def _write_expression_plot(
    path: Path,
    frames: list[dict[str, object]],
    raw_norm: np.ndarray,
    refined_norm: np.ndarray,
    jaw_norm: np.ndarray,
    delta_norm: np.ndarray,
    rollback: np.ndarray,
) -> None:
    width, height = 1280, 720
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    _draw_text(canvas, "Stage 10 temporal refinement plot", 40, 45, 0.9)
    x_values = np.arange(len(frames), dtype=np.float32)
    panels = [
        ("expression L2 norm", raw_norm, refined_norm, (62, 114, 255), (40, 190, 90), 105, 255),
        ("jaw pose norm", jaw_norm, None, (0, 160, 255), None, 285, 435),
        ("delta L2 per frame", delta_norm, None, (255, 170, 60), None, 465, 645),
    ]
    for title, primary, secondary, primary_color, secondary_color, y0, y1 in panels:
        _draw_text(canvas, title, 40, y0 - 16, 0.55)
        _plot_axes(canvas, 80, y0, width - 80, y1)
        max_y = max(float(np.nanmax(primary)), float(np.nanmax(secondary)) if secondary is not None else 0.0, 1e-6)
        _plot_line(canvas, x_values, primary, 80, y0, width - 80, y1, max_y, primary_color)
        if secondary is not None:
            _plot_line(canvas, x_values, secondary, 80, y0, width - 80, y1, max_y, secondary_color)
        for idx, value in enumerate(rollback):
            if bool(value):
                x = int(80 + (width - 160) * (idx / max(len(frames) - 1, 1)))
                cv2.line(canvas, (x, y0), (x, y1), (60, 60, 255), 1, cv2.LINE_AA)
        _draw_text(canvas, f"max={max_y:.3f}", width - 180, y0 + 22, 0.45)
    _draw_text(canvas, "blue=raw expression, green=refined expression, orange=delta, cyan=jaw, red vertical=rollback", 40, 690, 0.48, (220, 220, 220))
    cv2.imwrite(str(path), canvas)


def _write_face_overlay(
    out: Path,
    frames: list[dict[str, object]],
    baseline: np.ndarray,
    refined: np.ndarray,
    delta_norm: np.ndarray,
    rollback: np.ndarray,
    upstream_root: Path,
) -> None:
    try:
        stage06 = resolve_latest_package(upstream_root, "06_original_branch").root
    except Exception:
        stage06 = upstream_root / "06_original_branch" / "missing"
    landmarks_path = stage06 / "landmarks" / "landmarks_face.npy"
    valid_path = stage06 / "landmarks" / "landmark_valid.npy"
    landmarks = np.load(landmarks_path) if landmarks_path.exists() else None
    landmark_valid = np.load(valid_path) if valid_path.exists() else None
    images = []
    for idx, row in enumerate(frames):
        crop = cv2.imread(str(Path(row["crop_path"])))
        original_shape = crop.shape[:2] if crop is not None else (360, 360)
        if crop is None:
            crop = np.zeros((360, 360, 3), dtype=np.uint8)
        left = _face_panel(crop, original_shape, landmarks, landmark_valid, idx, "Stage09 raw", baseline[idx], (62, 114, 255))
        right = _face_panel(crop, original_shape, landmarks, landmark_valid, idx, "Stage10 refined", refined[idx], (40, 190, 90))
        canvas = np.full((520, 1040, 3), 24, dtype=np.uint8)
        canvas[80:440, 30:390] = left
        canvas[80:440, 650:1010] = right
        _draw_text(canvas, "Stage 10 raw-vs-refined face overlay", 30, 34, 0.72)
        _draw_text(canvas, f"row {idx:03d} -> source frame {int(row['source_frame_index'])}  delta_l2={float(delta_norm[idx]):.3f}  rollback={bool(rollback[idx])}", 30, 62, 0.48)
        _draw_text(canvas, "same crop and same landmark evidence; values show expression coefficients before/after refinement", 30, 475, 0.43, (210, 210, 210))
        _draw_text(canvas, "RAW", 178, 468, 0.58, (150, 180, 255))
        _draw_text(canvas, "REFINED", 780, 468, 0.58, (150, 255, 180))
        images.append(canvas)
    if images:
        cv2.imwrite(str(out / "raw_vs_refined_face_overlay.png"), _contact_sheet(images, thumb=(520, 260), cols=2))
        writer = cv2.VideoWriter(str(out / "raw_vs_refined_face_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (1040, 520))
        for image in images:
            writer.write(image)
        writer.release()


def _face_panel(
    crop: np.ndarray,
    original_shape: tuple[int, int],
    landmarks: np.ndarray | None,
    landmark_valid: np.ndarray | None,
    idx: int,
    title: str,
    expression: np.ndarray,
    color: tuple[int, int, int],
) -> np.ndarray:
    panel = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_CUBIC)
    if landmarks is not None and idx < landmarks.shape[0]:
        sx = 360.0 / max(float(original_shape[1]), 1.0)
        sy = 360.0 / max(float(original_shape[0]), 1.0)
        for point_idx, point in enumerate(landmarks[idx]):
            ok = True if landmark_valid is None else bool(landmark_valid[idx, point_idx])
            point_color = (45, 235, 80) if ok else (60, 60, 255)
            x = int(round(float(point[0]) * sx))
            y = int(round(float(point[1]) * sy))
            cv2.circle(panel, (x, y), 4, point_color, -1, cv2.LINE_AA)
            cv2.circle(panel, (x, y), 6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (359, 28), (20, 20, 20), -1)
    _draw_text(panel, title, 8, 20, 0.55, color)
    cv2.rectangle(panel, (0, 310), (359, 359), (20, 20, 20), -1)
    _draw_text(panel, "expr[0:4] " + np.array2string(expression[:4], precision=2, suppress_small=True), 8, 333, 0.42, (245, 245, 245))
    _draw_text(panel, f"L2={float(np.linalg.norm(expression)):.3f}", 8, 353, 0.42, (245, 245, 245))
    return panel


def _plot_axes(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)


def _plot_line(canvas: np.ndarray, x_values: np.ndarray, y_values: np.ndarray, x0: int, y0: int, x1: int, y1: int, max_y: float, color: tuple[int, int, int]) -> None:
    points = []
    for idx, value in enumerate(y_values):
        x = int(x0 + (x1 - x0) * (idx / max(len(x_values) - 1, 1)))
        y = int(y1 - (y1 - y0) * min(max(float(value) / max_y, 0.0), 1.0))
        points.append((x, y))
    for a, b in zip(points, points[1:]):
        cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(canvas, point, 3, color, -1, cv2.LINE_AA)


def _contact_sheet(images: list[np.ndarray], *, thumb: tuple[int, int], cols: int) -> np.ndarray:
    rows = int(np.ceil(len(images) / cols))
    sheet = np.full((rows * thumb[1], cols * thumb[0], 3), 18, dtype=np.uint8)
    for idx, image in enumerate(images):
        tile = cv2.resize(image, thumb, interpolation=cv2.INTER_AREA)
        row, col = divmod(idx, cols)
        sheet[row * thumb[1] : (row + 1) * thumb[1], col * thumb[0] : (col + 1) * thumb[0]] = tile
    return sheet


def _load_optional_npy(path: Path) -> np.ndarray | None:
    return np.load(path) if path.exists() else None


def _write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def _media_type(path: Path) -> str:
    if path.suffix == ".npy":
        return "application/x-npy"
    if path.suffix == ".jsonl":
        return "application/x-jsonlines"
    if path.suffix == ".png":
        return "image/png"
    if path.suffix == ".mp4":
        return "video/mp4"
    return "application/json"


def _draw_text(image: np.ndarray, text: str, x: int, y: int, scale: float = 0.5, color: tuple[int, int, int] = (245, 245, 245)) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _draw_bar(image: np.ndarray, label: str, value: float, maximum: float, x: int, y: int, color: tuple[int, int, int]) -> None:
    _draw_text(image, f"{label}: {value:.3f}", x, y - 8, 0.46)
    width, height = 260, 16
    cv2.rectangle(image, (x, y), (x + width, y + height), (72, 72, 72), 1)
    fill = int(width * min(max(float(value) / maximum, 0.0), 1.0))
    cv2.rectangle(image, (x, y), (x + fill, y + height), color, -1)


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())

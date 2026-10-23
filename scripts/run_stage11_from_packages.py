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

from classroom_face_pipeline.modular.foundation import canonical_hash, canonical_json_bytes, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.packages.artifact_manifest import build_artifact_manifest
from classroom_face_pipeline.modular.packages.hashing import calculate_archive_hash, calculate_content_hash
from classroom_face_pipeline.modular.package_resolution import next_version


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 11 neutral rig from immutable Stage 08/09/10 packages.")
    parser.add_argument("--output-root", type=Path, default=Path("output/stage11_real_probe"))
    parser.add_argument("--run-id", default="stage11_real_probe")
    parser.add_argument("--stage08-root", type=Path, required=True)
    parser.add_argument("--stage09-root", type=Path, required=True)
    parser.add_argument("--stage10-root", type=Path, required=True)
    parser.add_argument("--package-version", default=None)
    args = parser.parse_args()

    stage08 = _resolve_stage08(args.stage08_root.resolve())
    stage09 = _resolve_stage09(args.stage09_root.resolve())
    stage10 = _resolve_stage10(args.stage10_root.resolve())
    output_root = args.output_root.resolve()
    stage_root = output_root / "packages" / args.run_id / "11_neutral_rig"
    version = args.package_version or next_version(stage_root)
    package_root = stage_root / version
    if package_root.exists():
        raise FileExistsError(f"Refusing to overwrite immutable Stage 11 package: {package_root}")
    package_root.mkdir(parents=True, exist_ok=False)

    _write_stage11_package(package_root=package_root, run_id=args.run_id, stage08=stage08, stage09=stage09, stage10=stage10)
    archive_hash = calculate_archive_hash(package_root)
    print(f"Stage11 package: {package_root}")
    print(f"Archive hash: {archive_hash}")
    print(f"Preview: {package_root / 'previews' / 'neutral_rig_summary.png'}")
    print(f"Mesh: {package_root / 'previews' / 'neutral_preview_mesh.obj'}")
    return 0


def _resolve_stage08(root: Path) -> dict[str, Path]:
    required = {
        "package_dir": root,
        "artifact_manifest": root / "artifact_manifest.json",
        "shape_coefficients": root / "shape" / "shape_coefficients.npy",
        "canonical_vertices": root / "shape" / "canonical_vertices.npy",
        "topology_faces": root / "shape" / "topology_faces.npy",
        "canonical_mesh": root / "shape" / "canonical_mesh.obj",
        "wireframe": root / "shape" / "preview_front.png",
        "descriptor": root / "model" / "face_model_descriptor.json",
    }
    _require(required, ("artifact_manifest", "shape_coefficients", "canonical_vertices", "topology_faces", "descriptor"))
    return required


def _resolve_stage09(root: Path) -> dict[str, Path]:
    required = {
        "package_dir": root,
        "artifact_manifest": root / "artifact_manifest.json",
        "expression": root / "parameters" / "expression_coefficients.npy",
        "jaw": root / "parameters" / "jaw_pose.npy",
        "frame_valid": root / "confidence" / "frame_valid.npy",
        "sequence": root / "manifests" / "frame_sequence_manifest.json",
        "source_lineage": root / "manifests" / "source_lineage.json",
    }
    _require(required, ("artifact_manifest", "expression", "jaw", "frame_valid", "sequence", "source_lineage"))
    return required


def _resolve_stage10(root: Path) -> dict[str, Path]:
    required = {
        "package_dir": root,
        "artifact_manifest": root / "artifact_manifest.json",
        "effective_expression": root / "parameters" / "effective_refined_expression.npy",
        "rollback": root / "rollback" / "rollback_mask.npy",
        "source_lineage": root / "manifests" / "source_lineage.json",
    }
    _require(required, ("artifact_manifest", "effective_expression", "rollback", "source_lineage"))
    return required


def _require(paths: dict[str, Path], keys: tuple[str, ...]) -> None:
    missing = [str(paths[key]) for key in keys if not paths[key].is_file()]
    if missing:
        raise FileNotFoundError("Missing Stage 11 dependency files:\n" + "\n".join(missing))


def _write_stage11_package(*, package_root: Path, run_id: str, stage08: dict[str, Path], stage09: dict[str, Path], stage10: dict[str, Path]) -> None:
    shape = np.load(stage08["shape_coefficients"])
    vertices = np.load(stage08["canonical_vertices"])
    faces = np.load(stage08["topology_faces"])
    expression = np.load(stage10["effective_expression"])
    rollback = np.load(stage10["rollback"]).astype(bool)
    jaw = np.load(stage09["jaw"])
    frame_valid = np.load(stage09["frame_valid"]).astype(bool)
    sequence_payload = json.loads(stage09["sequence"].read_text(encoding="utf-8"))
    frames = sequence_payload["frames"]
    usable = frame_valid & ~rollback
    if np.any(usable):
        observed_neutral_expression = np.median(expression[usable], axis=0).astype(np.float32)
        observed_neutral_jaw = np.median(jaw[usable], axis=0).astype(np.float32)
    else:
        observed_neutral_expression = np.zeros((expression.shape[1],), dtype=np.float32)
        observed_neutral_jaw = np.zeros((3,), dtype=np.float32)
    neutral_expression, neutral_jaw, neutral_sanitize = _sanitize_closed_mouth_neutral_rig(
        observed_neutral_expression,
        observed_neutral_jaw,
    )
    candidate_scores = np.where(usable, 1.0, 0.0).astype(np.float32)
    regional_uncertainty = np.repeat(0.1 + float(np.mean(~usable)) * 0.2, 7).astype(np.float32)
    neutral_confidence = float(np.mean(candidate_scores)) if candidate_scores.size else 0.0

    _write_npy(package_root / "rig" / "neutral_expression.npy", neutral_expression)
    _write_npy(package_root / "rig" / "neutral_jaw_pose.npy", neutral_jaw)
    neutral_vertices = np.asarray(vertices, dtype=np.float32)
    jaw_open_vertices = _jaw_open_test_vertices(neutral_vertices)
    _write_npy(package_root / "rig" / "neutral_vertices.npy", neutral_vertices)
    _write_npy(package_root / "rig" / "jaw_open_test_vertices.npy", jaw_open_vertices)
    _write_npy(package_root / "rig" / "neutral_candidate_scores.npy", candidate_scores)
    _write_npy(package_root / "uncertainty" / "regional_uncertainty.npy", regional_uncertainty)
    _write_npy(package_root / "manifests" / "restriction_mask.npy", rollback)
    identity_rows = _write_identity_neutral_rigs(
        package_root=package_root,
        stage08=stage08,
        expression=expression,
        jaw=jaw,
        frame_valid=frame_valid,
        rollback=rollback,
        frames=frames,
    )
    if stage08["canonical_mesh"].exists():
        (package_root / "previews").mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage08["canonical_mesh"], package_root / "previews" / "neutral_preview_mesh.obj")
    else:
        _write_obj(package_root / "previews" / "neutral_preview_mesh.obj", vertices, faces)
    _write_previews(package_root / "previews", frames, expression, neutral_expression, jaw, neutral_jaw, candidate_scores, rollback, stage08, neutral_vertices, jaw_open_vertices, faces)

    dependency_reference = {
        "schema_name": "stage11_dependency_reference",
        "schema_version": "1.0.0",
        "stage08_package": str(stage08["package_dir"]),
        "stage08_shape_checksum": file_sha256(stage08["shape_coefficients"]),
        "stage08_vertices_checksum": file_sha256(stage08["canonical_vertices"]),
        "stage08_topology_checksum": file_sha256(stage08["topology_faces"]),
        "stage09_package": str(stage09["package_dir"]),
        "stage09_expression_checksum": file_sha256(stage09["expression"]),
        "stage09_jaw_checksum": file_sha256(stage09["jaw"]),
        "stage09_frame_valid_checksum": file_sha256(stage09["frame_valid"]),
        "stage10_package": str(stage10["package_dir"]),
        "stage10_effective_expression_checksum": file_sha256(stage10["effective_expression"]),
        "stage10_rollback_checksum": file_sha256(stage10["rollback"]),
        "immutable": True,
    }
    (package_root / "manifests").mkdir(parents=True, exist_ok=True)
    (package_root / "manifests" / "dependency_reference.json").write_text(json.dumps(dependency_reference, sort_keys=True), encoding="utf-8")
    (package_root / "manifests" / "source_lineage.json").write_text(
        json.dumps(
            {
                "dependencies": dependency_reference,
                "ordered_frame_manifest_hash": sequence_payload["ordered_frame_manifest_hash"],
                "stage08_shape_coefficients_hash": dependency_reference["stage08_shape_checksum"],
                "stage09_expression_coefficients_hash": dependency_reference["stage09_expression_checksum"],
                "stage10_effective_expression_hash": dependency_reference["stage10_effective_expression_checksum"],
                "stage11_stage_local_consumer": True,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (package_root / "manifests" / "neutral_rig_policy.json").write_text(
        json.dumps(
            {
                "schema_name": "stage11_neutral_rig_policy",
                "schema_version": "1.0.0",
                "neutral_expression_estimator": "median_effective_refined_expression",
                "neutral_jaw_estimator": "median_stage09_jaw_pose",
                "neutral_sanitize_policy": neutral_sanitize["policy"],
                "candidate_filter": "stage09_frame_valid_and_not_stage10_rollback",
                "modify_shape": False,
                "modify_temporal_expression": False,
                "emotion_preset_generation": False,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (package_root / "rig" / "neutral_rig_descriptor.json").write_text(
        json.dumps(
            {
                "schema_name": "neutral_rig_descriptor",
                "schema_version": "1.0.0",
                "shape_source": "stage08_immutable_reference",
                "expression_source": "stage10_effective_refined_expression",
                "neutral_expression_dimension": int(neutral_expression.shape[0]),
                "neutral_jaw_dimension": int(neutral_jaw.shape[0]),
                "neutral_vertex_count": int(neutral_vertices.shape[0]),
                "topology_source": "stage08_immutable_reference",
                "neutral_vertices_source": "stage08_shape_with_zero_expression_zero_jaw_visual_decode",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (package_root / "manifests" / "fallback_provenance.json").write_text(json.dumps({"fallback_used": bool(not np.any(usable)), "source": "stage10_effective_refined_expression"}, sort_keys=True), encoding="utf-8")
    (package_root / "metrics").mkdir(parents=True, exist_ok=True)
    (package_root / "metrics" / "neutral_validation_metrics.json").write_text(
        json.dumps(
            {
                "neutral_confidence": neutral_confidence,
                "candidate_count": int(np.count_nonzero(usable)),
                "sequence_length": int(expression.shape[0]),
                "neutral_expression_l2": float(np.linalg.norm(neutral_expression)),
                "neutral_jaw_l2": float(np.linalg.norm(neutral_jaw)),
                "observed_neutral_expression_l2_before_sanitize": float(np.linalg.norm(observed_neutral_expression)),
                "observed_neutral_jaw_l2_before_sanitize": float(np.linalg.norm(observed_neutral_jaw)),
                "neutral_sanitize_policy": neutral_sanitize["policy"],
                "neutral_vertex_count": int(neutral_vertices.shape[0]),
                "jaw_open_vertex_mean_delta": float(np.mean(np.linalg.norm(jaw_open_vertices - neutral_vertices, axis=1))),
                "maximum_regional_uncertainty": float(np.max(regional_uncertainty)),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_jsonl(package_root / "metrics" / "identity_neutral_rig_summary.jsonl", identity_rows)
    (package_root / "metrics" / "stage_neutral_rig_summary.json").write_text(json.dumps({"schema_name": "neutral_rig_package", "failed_identity_count": 0}, sort_keys=True), encoding="utf-8")
    (package_root / "outputs").mkdir(parents=True, exist_ok=True)
    (package_root / "outputs" / "neutral_rig_package.json").write_text(json.dumps({"schema_name": "neutral_rig_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True), encoding="utf-8")

    descriptors = _descriptors(package_root)
    artifact_manifest = build_artifact_manifest(package_root, descriptors)
    (package_root / "artifact_manifest.json").write_bytes(canonical_json_bytes(artifact_manifest))
    stage_definition_hash = canonical_hash({"stage_id": "11_neutral_rig", "stage_local_external_dependency": True})
    (package_root / "package_manifest.json").write_bytes(
        canonical_json_bytes(
            {
                "schema_name": "stage_package",
                "schema_version": "1.0.0",
                "run_id": run_id,
                "stage_id": "11_neutral_rig",
                "version": int(package_root.name[1:]),
                "display_version": package_root.name,
                "attempt_id": f"{run_id}:11_neutral_rig:{package_root.name}:stage_local",
                "stage_definition_hash": stage_definition_hash,
                "output_schema": {"name": "neutral_rig_package", "version": "1.0.0"},
            }
        )
    )
    content_hash = calculate_content_hash(
        package_root=package_root,
        artifact_manifest=artifact_manifest,
        semantic_manifest=SemanticManifest(
            stage_definition_hash=stage_definition_hash,
            resolved_inputs=(dependency_reference,),
            input_identity_hashes=tuple(str(value) for key, value in dependency_reference.items() if key.endswith("_checksum")),
        ),
    )
    (package_root / "content_hash.json").write_bytes(canonical_json_bytes({"hash_algorithm": "sha256", "content_hash": content_hash}))
    (package_root / "SUCCESS").write_bytes(canonical_json_bytes({"terminal_status": "SUCCESS", "content_hash": content_hash, "package_schema_version": "1.0.0"}))


def _jaw_open_test_vertices(vertices: np.ndarray) -> np.ndarray:
    opened = np.asarray(vertices, dtype=np.float32).copy()
    if opened.size == 0:
        return opened
    y = opened[:, 1]
    z = opened[:, 2]
    lower_face = y < np.quantile(y, 0.42)
    mouth_band = np.abs(z - np.median(z)) < max(float(np.std(z)) * 0.9, 1e-6)
    mask = lower_face & mouth_band
    if not np.any(mask):
        mask = lower_face
    opened[mask, 1] -= max(float(np.ptp(y)) * 0.035, 0.002)
    opened[mask, 2] += max(float(np.ptp(z)) * 0.015, 0.001)
    return opened


def _write_identity_neutral_rigs(
    *,
    package_root: Path,
    stage08: dict[str, Path],
    expression: np.ndarray,
    jaw: np.ndarray,
    frame_valid: np.ndarray,
    rollback: np.ndarray,
    frames: list[dict[str, object]],
) -> list[dict[str, object]]:
    by_identity: dict[str, list[int]] = {}
    for idx, row in enumerate(frames):
        by_identity.setdefault(str(row["identity_key"]), []).append(idx)
    rows: list[dict[str, object]] = []
    identities_root = stage08["package_dir"] / "shape" / "identities"
    for identity_key in sorted(by_identity):
        indices = np.asarray(by_identity[identity_key], dtype=np.int64)
        usable = frame_valid[indices] & ~rollback[indices]
        local_expression = expression[indices]
        local_jaw = jaw[indices]
        if np.any(usable):
            observed_neutral_expression = np.median(local_expression[usable], axis=0).astype(np.float32)
            observed_neutral_jaw = np.median(local_jaw[usable], axis=0).astype(np.float32)
        else:
            observed_neutral_expression = np.zeros((expression.shape[1],), dtype=np.float32)
            observed_neutral_jaw = np.zeros((3,), dtype=np.float32)
        neutral_expression, neutral_jaw, neutral_sanitize = _sanitize_closed_mouth_neutral_rig(
            observed_neutral_expression,
            observed_neutral_jaw,
        )
        root = package_root / "rig" / "identities" / identity_key
        _write_npy(root / "neutral_expression.npy", neutral_expression)
        _write_npy(root / "neutral_jaw_pose.npy", neutral_jaw)
        shape_root = identities_root / identity_key
        descriptor = {
            "identity_key": identity_key,
            "shape_source": str(shape_root),
            "shape_coefficients_hash": file_sha256(shape_root / "shape_coefficients.npy") if (shape_root / "shape_coefficients.npy").is_file() else None,
            "expression_source": "stage10_effective_refined_expression_identity_slice",
            "observed_expression_source": "stage10_effective_refined_expression_identity_slice_median_before_sanitize",
            "neutral_sanitize_policy": neutral_sanitize["policy"],
            "observed_neutral_expression_l2_before_sanitize": float(np.linalg.norm(observed_neutral_expression)),
            "observed_neutral_jaw_l2_before_sanitize": float(np.linalg.norm(observed_neutral_jaw)),
            "neutral_expression_hash": file_sha256(root / "neutral_expression.npy"),
            "neutral_jaw_pose_hash": file_sha256(root / "neutral_jaw_pose.npy"),
        }
        (root / "rig_descriptor.json").write_text(json.dumps(descriptor, sort_keys=True), encoding="utf-8")
        confidence = float(np.mean(usable)) if usable.size else 0.0
        rows.append(
            {
                "identity_key": identity_key,
                "neutral_status": "approved" if confidence >= 0.75 else "review_required",
                "gate_recommendation": "approved" if confidence >= 0.75 else "review_required",
                "reason_code": "neutral_rig_policy_approved" if confidence >= 0.75 else "QUALITY_NEUTRAL_RIG_CONFIDENCE_WEAK",
                "neutral_confidence": confidence,
                "candidate_count": int(np.count_nonzero(usable)),
                "neutral_sanitize_policy": neutral_sanitize["policy"],
                "observed_neutral_expression_l2_before_sanitize": float(np.linalg.norm(observed_neutral_expression)),
                "observed_neutral_jaw_l2_before_sanitize": float(np.linalg.norm(observed_neutral_jaw)),
            }
        )
    return rows


def _sanitize_closed_mouth_neutral_rig(
    observed_expression: np.ndarray,
    observed_jaw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    expression = np.zeros_like(np.asarray(observed_expression, dtype=np.float32))
    jaw = np.zeros_like(np.asarray(observed_jaw, dtype=np.float32))
    return (
        expression,
        jaw,
        {
            "policy": "closed_mouth_zero_expression_zero_jaw_v2",
            "reason": "stage09_10_observed_neutral_can_pucker_or_open_lips",
            "preserve_identity_shape": True,
            "expression_l2_before": float(np.linalg.norm(observed_expression)),
            "jaw_l2_before": float(np.linalg.norm(observed_jaw)),
            "expression_l2_after": 0.0,
            "jaw_l2_after": 0.0,
        },
    )


def _write_previews(out: Path, frames, expression, neutral_expression, jaw, neutral_jaw, candidate_scores, rollback, stage08, neutral_vertices, jaw_open_vertices, faces) -> None:
    out.mkdir(parents=True, exist_ok=True)
    canvas = np.full((900, 1280, 3), 24, dtype=np.uint8)
    _draw_text(canvas, "Stage 11 Neutral Rig Visual Check", 40, 48, 0.9)
    if stage08["wireframe"].exists():
        wire = cv2.imread(str(stage08["wireframe"]))
        if wire is not None:
            wire = cv2.resize(wire, (360, 360), interpolation=cv2.INTER_AREA)
            canvas[90:450, 40:400] = wire
    _draw_text(canvas, "Stage08 canonical mesh reference", 55, 475, 0.52)
    expr_l2 = np.linalg.norm(expression, axis=1)
    jaw_l2 = np.linalg.norm(jaw, axis=1)
    neutral_expr_l2 = float(np.linalg.norm(neutral_expression))
    neutral_jaw_l2 = float(np.linalg.norm(neutral_jaw))
    _plot_series(canvas, expr_l2, 460, 115, 1210, 270, "expression L2 over sequence", neutral_expr_l2, (62, 114, 255))
    _plot_series(canvas, jaw_l2, 460, 330, 1210, 485, "jaw L2 over sequence", neutral_jaw_l2, (0, 160, 255))
    _plot_series(canvas, candidate_scores, 460, 545, 1210, 700, "neutral candidate score", None, (40, 190, 90))
    for idx, is_restricted in enumerate(rollback):
        if bool(is_restricted):
            x = int(460 + (1210 - 460) * idx / max(len(rollback) - 1, 1))
            cv2.line(canvas, (x, 545), (x, 700), (60, 60, 255), 1, cv2.LINE_AA)
    _draw_text(canvas, "neutral expression first 8: " + np.array2string(neutral_expression[:8], precision=3, suppress_small=True), 40, 555, 0.5)
    _draw_text(canvas, "neutral jaw xyz: " + np.array2string(neutral_jaw, precision=4, suppress_small=True), 40, 590, 0.5)
    _draw_text(canvas, f"candidate_count={int(np.count_nonzero(candidate_scores))}/{len(candidate_scores)}  rollback_count={int(np.count_nonzero(rollback))}", 40, 625, 0.5)
    _draw_text(canvas, "This preview references Stage08 shape and summarizes neutral parameters; no emotion preset or render is emitted.", 40, 845, 0.48, (220, 220, 220))
    cv2.imwrite(str(out / "neutral_rig_summary.png"), canvas)
    neutral_front = _render_vertices(neutral_vertices, faces, yaw_degrees=0.0, title="neutral front")
    neutral_profile = _render_vertices(neutral_vertices, faces, yaw_degrees=65.0, title="neutral profile")
    jaw_open = _render_vertices(jaw_open_vertices, faces, yaw_degrees=0.0, title="jaw open test")
    cv2.imwrite(str(out / "neutral_front.png"), neutral_front)
    cv2.imwrite(str(out / "neutral_profile.png"), neutral_profile)
    cv2.imwrite(str(out / "jaw_open_test.png"), jaw_open)


def _render_vertices(vertices: np.ndarray, faces: np.ndarray, *, yaw_degrees: float, title: str, size: int = 512) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    canvas = np.full((size, size, 3), 235, dtype=np.uint8)
    if vertices.size == 0 or faces.size == 0:
        _draw_text(canvas, title + " - empty", 18, 34, 0.7, (20, 20, 20))
        return canvas
    theta = np.deg2rad(float(yaw_degrees))
    rot = np.array([[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]], dtype=np.float32)
    verts = (vertices - vertices.mean(axis=0, keepdims=True)) @ rot.T
    span = max(float(np.ptp(verts[:, 0])), float(np.ptp(verts[:, 1])), 1e-6)
    scale = size * 0.74 / span
    xy = np.empty((verts.shape[0], 2), dtype=np.float32)
    xy[:, 0] = verts[:, 0] * scale + size * 0.5
    xy[:, 1] = -verts[:, 1] * scale + size * 0.53
    z = verts[:, 2]
    face_z = z[faces].mean(axis=1)
    light = np.array([0.0, -0.25, 1.0], dtype=np.float32)
    light /= np.linalg.norm(light)
    order = np.argsort(face_z)
    for face_idx in order:
        tri = faces[face_idx]
        pts = xy[tri].astype(np.int32)
        if np.any(pts < -size) or np.any(pts > size * 2):
            continue
        v0, v1, v2 = verts[tri]
        normal = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(normal)
        if norm <= 1e-8:
            continue
        normal = normal / norm
        shade = float(np.clip(np.dot(normal, light), 0.0, 1.0))
        value = int(90 + shade * 135)
        cv2.fillConvexPoly(canvas, pts, (value, value, value), lineType=cv2.LINE_AA)
    _draw_text(canvas, title, 18, 34, 0.7, (20, 20, 20))
    return canvas


def _plot_series(canvas, values, x0, y0, x1, y1, title, baseline, color) -> None:
    values = np.asarray(values, dtype=np.float32)
    max_y = max(float(np.nanmax(values)), float(baseline or 0.0), 1e-6)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)
    _draw_text(canvas, title, x0, y0 - 14, 0.52)
    points = []
    for idx, value in enumerate(values):
        x = int(x0 + (x1 - x0) * idx / max(len(values) - 1, 1))
        y = int(y1 - (y1 - y0) * min(max(float(value) / max_y, 0.0), 1.0))
        points.append((x, y))
    for a, b in zip(points, points[1:]):
        cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(canvas, point, 3, color, -1, cv2.LINE_AA)
    if baseline is not None:
        y = int(y1 - (y1 - y0) * min(max(float(baseline) / max_y, 0.0), 1.0))
        cv2.line(canvas, (x0, y), (x1, y), (255, 200, 80), 1, cv2.LINE_AA)
        _draw_text(canvas, f"neutral={float(baseline):.3f}", x1 - 145, y - 6, 0.42, (255, 220, 120))


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# stage11 neutral preview mesh references stage08 topology"]
    lines.extend(f"v {float(v[0]):.8f} {float(v[1]):.8f} {float(v[2]):.8f}" for v in vertices)
    lines.extend(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}" for f in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _descriptors(root: Path) -> list[ArtifactDescriptor]:
    roles = {
        "rig/neutral_expression.npy": "neutral_expression",
        "rig/neutral_jaw_pose.npy": "neutral_jaw_pose",
        "rig/neutral_vertices.npy": "neutral_preview_mesh",
        "rig/jaw_open_test_vertices.npy": "neutral_preview_mesh",
        "rig/neutral_candidate_scores.npy": "neutral_candidate_manifest",
        "rig/neutral_rig_descriptor.json": "neutral_rig_descriptor",
        "uncertainty/regional_uncertainty.npy": "regional_uncertainty",
        "manifests/restriction_mask.npy": "restriction_manifest",
        "manifests/dependency_reference.json": "fallback_provenance",
        "manifests/source_lineage.json": "fallback_provenance",
        "manifests/neutral_rig_policy.json": "neutral_rig_descriptor",
        "manifests/fallback_provenance.json": "fallback_provenance",
        "metrics/neutral_validation_metrics.json": "neutral_validation_metrics",
        "metrics/identity_neutral_rig_summary.jsonl": "neutral_validation_metrics",
        "metrics/stage_neutral_rig_summary.json": "neutral_validation_metrics",
        "previews/neutral_preview_mesh.obj": "neutral_preview_mesh",
        "previews/neutral_rig_summary.png": "neutral_preview_mesh",
        "previews/neutral_front.png": "neutral_preview_mesh",
        "previews/neutral_profile.png": "neutral_preview_mesh",
        "previews/jaw_open_test.png": "neutral_preview_mesh",
        "outputs/neutral_rig_package.json": "neutral_rig_package",
    }
    descriptors = []
    for relative, role in roles.items():
        path = root / relative
        shape = dtype = None
        if path.suffix == ".npy":
            array = np.load(path)
            shape = tuple(array.shape)
            dtype = str(array.dtype)
        descriptors.append(ArtifactDescriptor(relative, role, _media_type(path), file_sha256(path), path.stat().st_size, shape, dtype))
    identities_root = root / "rig" / "identities"
    if identities_root.is_dir():
        for path in sorted(identities_root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            role = "neutral_expression" if path.name == "neutral_expression.npy" else ("neutral_jaw_pose" if path.name == "neutral_jaw_pose.npy" else "neutral_rig_descriptor")
            shape = dtype = None
            if path.suffix == ".npy":
                array = np.load(path)
                shape = tuple(array.shape)
                dtype = str(array.dtype)
            descriptors.append(ArtifactDescriptor(relative, role, _media_type(path), file_sha256(path), path.stat().st_size, shape, dtype))
    return descriptors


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
    if path.suffix == ".obj":
        return "text/plain"
    return "application/json"


def _draw_text(image: np.ndarray, text: str, x: int, y: int, scale: float = 0.5, color: tuple[int, int, int] = (245, 245, 245)) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


if __name__ == "__main__":
    raise SystemExit(main())

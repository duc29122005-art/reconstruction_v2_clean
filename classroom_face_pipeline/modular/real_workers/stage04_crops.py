from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.video_decoder import (
    OpenCvVideoDecoderAdapter,
    VideoDecoderAdapter,
    frame_identity_hash,
)
from classroom_face_pipeline.modular.cropping import CropPolicy, affine_rect_to_crop, compose, invert_affine, round_trip_error
from classroom_face_pipeline.modular.foundation import canonical_hash, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


class RealStage04CropContextWorker:
    worker_name = "real_stage04_crop_context"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        decoder: VideoDecoderAdapter | None = None,
        policy: CropPolicy | None = None,
    ) -> None:
        self.decoder = decoder or OpenCvVideoDecoderAdapter()
        self.policy = policy or CropPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage01, stage02, stage03 = _required_refs(context)
        roots = {
            package.stage_id: context.package_store.joinpath(*package.package_path.split("/"))
            for package in (stage01, stage02, stage03)
        }
        video_index = json.loads((roots["01_video_index"] / "outputs" / "video_index_package.json").read_text())
        source_video = Path(context.resolved_input.run.primary_video.source_uri)
        if file_sha256(source_video) != video_index["source_video"]["checksum"]:
            raise ValueError("LINEAGE_SOURCE_VIDEO_CHECKSUM_MISMATCH")
        frames_by_index = {int(row["frame_index"]): row for row in video_index["frames"]}
        detections_by_id = {
            row["detection_id"]: row
            for row in _read_jsonl(roots["02_detection"] / "detections" / "detections.jsonl")
        }
        tracklets = _read_jsonl(roots["03_tracking"] / "tracking" / "tracklets.jsonl")
        identities = _read_jsonl(roots["03_tracking"] / "tracking" / "identity_candidates.jsonl")
        identity_by_tracklet = _identity_by_tracklet(identities)
        eligible_identity_keys = _eligible_identity_keys(roots["03_tracking"])
        crop_records: list[dict[str, object]] = []
        transform_rows: list[dict[str, object]] = []
        paths: list[tuple[str, Path]] = []
        decoded_cache: dict[int, Any] = {}

        for tracklet in tracklets:
            tracklet_id = str(tracklet["tracklet_id"])
            identity_key = identity_by_tracklet.get(tracklet_id, f"identity_for_{tracklet_id}")
            if identity_key not in eligible_identity_keys:
                continue
            for detection_id in tracklet["observation_detection_ids"]:
                if detection_id not in detections_by_id:
                    raise ValueError("CONTRACT_UNKNOWN_DETECTION_REFERENCE")
                detection = detections_by_id[detection_id]
                frame_index = int(detection["frame_index"])
                frame_record = frames_by_index.get(frame_index)
                if frame_record is None:
                    raise ValueError("LINEAGE_FRAME_REFERENCE_INVALID")
                if detection["frame_checksum"] != frame_record.get("frame_checksum"):
                    raise ValueError("LINEAGE_FRAME_CHECKSUM_MISMATCH")
                stage02_crop_ref = detection.get("aligned_face_crop_ref") or detection.get("crop_path")
                stage02_crop_path = roots["02_detection"] / str(stage02_crop_ref) if stage02_crop_ref else None
                if stage02_crop_path is not None and stage02_crop_path.is_file():
                    crop_record, crop_paths, transforms = _crop_from_stage02_face_crop(
                        context=context,
                        stage02_crop_path=stage02_crop_path,
                        detection=detection,
                        tracklet_id=tracklet_id,
                        identity_key=identity_key,
                        stage03_hash=stage03.content_hash,
                        policy=self.policy,
                        source_frame_orientation=video_index["stream_metadata"].get("rotation_degrees", 0),
                    )
                    crop_records.append(crop_record)
                    transform_rows.extend(transforms)
                    paths.extend(crop_paths)
                    continue
                frame = decoded_cache.get(frame_index)
                if frame is None:
                    frame = self.decoder.decode_frame(source_video, frame_index)
                    expected_checksum = frame_record.get("frame_checksum")
                    if expected_checksum and frame_identity_hash(frame, frame_index) != expected_checksum:
                        raise ValueError("LINEAGE_FRAME_CHECKSUM_MISMATCH")
                    decoded_cache[frame_index] = frame
                crop_record, crop_paths, transforms = _crop_detection(
                    context=context,
                    frame=frame,
                    detection=detection,
                    tracklet_id=tracklet_id,
                    identity_key=identity_key,
                    stage03_hash=stage03.content_hash,
                    policy=self.policy,
                    source_frame_orientation=video_index["stream_metadata"].get("rotation_degrees", 0),
                )
                crop_records.append(crop_record)
                transform_rows.extend(transforms)
                paths.extend(crop_paths)

        manifest_path = _write_jsonl(context.workspace_capability, "manifests/crop_manifest.jsonl", crop_records)
        transforms_path = _write_jsonl(context.workspace_capability, "transforms/crop_transforms.jsonl", transform_rows)
        policy_path = context.workspace_capability.write_text(
            "manifests/crop_policy.json",
            json.dumps(_plain(self.policy), sort_keys=True),
        )
        lineage_path = context.workspace_capability.write_text(
            "manifests/source_lineage.json",
            json.dumps(
                {
                    "stage01": _package_lineage(stage01),
                    "stage02": _package_lineage(stage02),
                    "stage03": _package_lineage(stage03),
                    "source_video_checksum": video_index["source_video"]["checksum"],
                },
                sort_keys=True,
            ),
        )
        metrics_path = context.workspace_capability.write_text(
            "metrics/crop_summary.json",
            json.dumps(_crop_summary(crop_records), sort_keys=True),
        )
        summary_path = context.workspace_capability.write_text(
            "outputs/crop_context_package.json",
            json.dumps(
                {
                    "schema_name": "crop_context_package",
                    "schema_version": "1.0.0",
                    "fixture_only": False,
                    "publication_eligible": True,
                    "crop_policy_hash": self.policy.policy_hash,
                    "crop_count": len(crop_records),
                    "valid_crop_count": sum(1 for row in crop_records if row["crop_valid"]),
                },
                sort_keys=True,
            ),
        )
        paths.extend(
            (
                ("crop_manifest", manifest_path),
                ("crop_transform", transforms_path),
                ("crop_policy", policy_path),
                ("source_lineage", lineage_path),
                ("crop_quality_metrics", metrics_path),
                ("crop_context_package", summary_path),
            )
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(
                _package_lineage(stage01),
                _package_lineage(stage02),
                _package_lineage(stage03),
            ),
            input_identity_hashes=(stage01.content_hash, stage02.content_hash, stage03.content_hash),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                **_crop_summary(crop_records),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="crop_context_package",
        )


def _required_refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"01_video_index", "02_detection", "03_tracking"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["01_video_index"], refs["02_detection"], refs["03_tracking"]


def _eligible_identity_keys(stage03_root: Path) -> set[str]:
    jsonl_path = stage03_root / "tracking" / "identity_registry.jsonl"
    if jsonl_path.exists():
        rows = _read_jsonl(jsonl_path)
        return {
            str(row["identity_key"])
            for row in rows
            if bool(row.get("eligible_for_reconstruction", False))
        }
    registry_path = stage03_root / "tracking" / "identity_registry.parquet"
    if not registry_path.exists():
        return set()
    import pandas as pd

    registry = pd.read_parquet(registry_path)
    if "eligible_for_reconstruction" not in registry.columns:
        return set(str(value) for value in registry.get("identity_key", []) if value)
    eligible = registry[registry["eligible_for_reconstruction"].astype(bool)]
    return set(str(value) for value in eligible["identity_key"].tolist())


def _crop_detection(
    *,
    context: WorkerExecutionContext,
    frame: np.ndarray,
    detection: dict[str, object],
    tracklet_id: str,
    identity_key: str,
    stage03_hash: str,
    policy: CropPolicy,
    source_frame_orientation: int,
) -> tuple[dict[str, object], list[tuple[str, Path]], list[dict[str, object]]]:
    bbox = tuple(float(value) for value in detection["bbox_xyxy"])
    face_rect = _expanded_face_rect(bbox, policy.face_bbox_expansion)
    context_rect = _expanded_context_rect(bbox, policy)
    face_transform = affine_rect_to_crop(
        rect_xyxy=face_rect,
        output_size=policy.face_output_size,
        source_coordinate_system="video_pixel_v1",
        target_coordinate_system="face_crop_pixel_v1",
    )
    context_transform = affine_rect_to_crop(
        rect_xyxy=context_rect,
        output_size=policy.context_output_size,
        source_coordinate_system="video_pixel_v1",
        target_coordinate_system="context_crop_pixel_v1",
    )
    face_to_context = compose(context_transform.matrix_3x3, face_transform.inverse_matrix_3x3)
    context_to_face = invert_affine(face_to_context)
    face_context_roundtrip = round_trip_error(face_to_context, context_to_face)
    if max(face_transform.round_trip_error, context_transform.round_trip_error, face_context_roundtrip) > policy.transform_round_trip_tolerance:
        raise ValueError("SYSTEM_CROP_TRANSFORM_SINGULAR")
    crop_id = _crop_id(stage03_hash, str(detection["detection_id"]), policy)
    safe_identity = _safe_key(identity_key)
    face_crop, face_mask = _warp_crop(frame, face_transform.matrix_3x3, policy.face_output_size, policy)
    context_crop, context_mask = _warp_crop(frame, context_transform.matrix_3x3, policy.context_output_size, policy)
    face_path = _write_png(context, f"crops/{safe_identity}/face/{crop_id}.png", face_crop)
    context_path = _write_png(context, f"crops/{safe_identity}/context/{crop_id}.png", context_crop)
    face_mask_path = _write_png(context, f"masks/{safe_identity}/face_valid/{crop_id}.png", face_mask)
    context_mask_path = _write_png(context, f"masks/{safe_identity}/context_valid/{crop_id}.png", context_mask)
    out_of_frame_ratio = 1.0 - float(np.mean(context_mask > 0))
    source_face_width = bbox[2] - bbox[0]
    source_face_height = bbox[3] - bbox[1]
    crop_valid = (
        min(source_face_width, source_face_height) >= policy.minimum_source_face_size
        and out_of_frame_ratio <= policy.maximum_out_of_frame_ratio
    )
    invalid_reason = None
    if min(source_face_width, source_face_height) < policy.minimum_source_face_size:
        invalid_reason = "QUALITY_SOURCE_FACE_TOO_SMALL"
    elif out_of_frame_ratio > policy.maximum_out_of_frame_ratio:
        invalid_reason = "QUALITY_CROP_TOO_MUCH_PADDING"
    transform_rows = [
        _transform_row(crop_id, "frame_to_face", face_transform.matrix_3x3, face_transform.inverse_matrix_3x3, face_transform.round_trip_error, "video_pixel_v1", "face_crop_pixel_v1"),
        _transform_row(crop_id, "face_to_frame", face_transform.inverse_matrix_3x3, face_transform.matrix_3x3, face_transform.round_trip_error, "face_crop_pixel_v1", "video_pixel_v1"),
        _transform_row(crop_id, "frame_to_context", context_transform.matrix_3x3, context_transform.inverse_matrix_3x3, context_transform.round_trip_error, "video_pixel_v1", "context_crop_pixel_v1"),
        _transform_row(crop_id, "context_to_frame", context_transform.inverse_matrix_3x3, context_transform.matrix_3x3, context_transform.round_trip_error, "context_crop_pixel_v1", "video_pixel_v1"),
        _transform_row(crop_id, "face_to_context", face_to_context, context_to_face, face_context_roundtrip, "face_crop_pixel_v1", "context_crop_pixel_v1"),
        _transform_row(crop_id, "context_to_face", context_to_face, face_to_context, face_context_roundtrip, "context_crop_pixel_v1", "face_crop_pixel_v1"),
    ]
    record = {
        "crop_id": crop_id,
        "identity_key": identity_key,
        "tracklet_id": tracklet_id,
        "detection_id": detection["detection_id"],
        "frame_index": detection["frame_index"],
        "frame_checksum": detection["frame_checksum"],
        "face_crop_ref": face_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "context_crop_ref": context_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "face_mask_ref": face_mask_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "context_mask_ref": context_mask_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "face_transform_ref": "transforms/crop_transforms.jsonl#frame_to_face",
        "context_transform_ref": "transforms/crop_transforms.jsonl#frame_to_context",
        "source_face_width": source_face_width,
        "source_face_height": source_face_height,
        "landmarks_5_xy": detection.get("landmarks_5_xy", []),
        "output_face_size": list(policy.face_output_size),
        "output_context_size": list(policy.context_output_size),
        "effective_face_upscale_factor": max(policy.face_output_size) / max(1.0, max(source_face_width, source_face_height)),
        "interpolation": policy.interpolation,
        "out_of_frame_ratio": round(out_of_frame_ratio, 6),
        "crop_valid": crop_valid,
        "invalid_reason": invalid_reason,
        "source_frame_orientation": source_frame_orientation,
        "rotation_applied": "stage02_display_oriented_frame",
        "source_coordinate_system": "video_pixel_v1",
    }
    return record, [
        ("face_crop", face_path),
        ("context_crop", context_path),
        ("face_validity_mask", face_mask_path),
        ("context_validity_mask", context_mask_path),
    ], transform_rows


def _crop_from_stage02_face_crop(
    *,
    context: WorkerExecutionContext,
    stage02_crop_path: Path,
    detection: dict[str, object],
    tracklet_id: str,
    identity_key: str,
    stage03_hash: str,
    policy: CropPolicy,
    source_frame_orientation: int,
) -> tuple[dict[str, object], list[tuple[str, Path]], list[dict[str, object]]]:
    source = cv2.imread(str(stage02_crop_path), cv2.IMREAD_COLOR)
    if source is None:
        raise ValueError("LINEAGE_STAGE02_CROP_ARTIFACT_UNREADABLE")
    face_crop = cv2.resize(source, policy.face_output_size, interpolation=cv2.INTER_LINEAR)
    context_crop = cv2.resize(source, policy.context_output_size, interpolation=cv2.INTER_LINEAR)
    face_mask = np.full((policy.face_output_size[1], policy.face_output_size[0]), 255, dtype=np.uint8)
    context_mask = np.full((policy.context_output_size[1], policy.context_output_size[0]), 255, dtype=np.uint8)
    crop_id = _crop_id(stage03_hash, str(detection["detection_id"]), policy)
    safe_identity = _safe_key(identity_key)
    face_path = _write_png(context, f"crops/{safe_identity}/face/{crop_id}.png", face_crop)
    context_path = _write_png(context, f"crops/{safe_identity}/context/{crop_id}.png", context_crop)
    face_mask_path = _write_png(context, f"masks/{safe_identity}/face_valid/{crop_id}.png", face_mask)
    context_mask_path = _write_png(context, f"masks/{safe_identity}/context_valid/{crop_id}.png", context_mask)
    source_face_width = float(detection.get("face_width", detection.get("face_width_pixels", source.shape[1])))
    source_face_height = float(detection.get("face_height", detection.get("face_height_pixels", source.shape[0])))
    crop_valid = min(source_face_width, source_face_height) >= policy.minimum_source_face_size
    invalid_reason = None if crop_valid else "QUALITY_SOURCE_FACE_TOO_SMALL"
    identity_matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    transform_rows = [
        _transform_row(crop_id, "frame_to_face", identity_matrix, identity_matrix, 0.0, "stage02_face_crop_pixel_v1", "face_crop_pixel_v1"),
        _transform_row(crop_id, "face_to_frame", identity_matrix, identity_matrix, 0.0, "face_crop_pixel_v1", "stage02_face_crop_pixel_v1"),
        _transform_row(crop_id, "frame_to_context", identity_matrix, identity_matrix, 0.0, "stage02_face_crop_pixel_v1", "context_crop_pixel_v1"),
        _transform_row(crop_id, "context_to_frame", identity_matrix, identity_matrix, 0.0, "context_crop_pixel_v1", "stage02_face_crop_pixel_v1"),
        _transform_row(crop_id, "face_to_context", identity_matrix, identity_matrix, 0.0, "face_crop_pixel_v1", "context_crop_pixel_v1"),
        _transform_row(crop_id, "context_to_face", identity_matrix, identity_matrix, 0.0, "context_crop_pixel_v1", "face_crop_pixel_v1"),
    ]
    record = {
        "crop_id": crop_id,
        "identity_key": identity_key,
        "tracklet_id": tracklet_id,
        "detection_id": detection["detection_id"],
        "frame_index": detection["frame_index"],
        "frame_checksum": detection["frame_checksum"],
        "face_crop_ref": face_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "context_crop_ref": context_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "face_mask_ref": face_mask_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "context_mask_ref": context_mask_path.relative_to(context.workspace_capability.root_path).as_posix(),
        "face_transform_ref": "transforms/crop_transforms.jsonl#frame_to_face",
        "context_transform_ref": "transforms/crop_transforms.jsonl#frame_to_context",
        "source_face_width": source_face_width,
        "source_face_height": source_face_height,
        "landmarks_5_xy": detection.get("landmarks_5_xy", []),
        "output_face_size": list(policy.face_output_size),
        "output_context_size": list(policy.context_output_size),
        "effective_face_upscale_factor": max(policy.face_output_size) / max(1.0, max(source_face_width, source_face_height)),
        "interpolation": policy.interpolation,
        "out_of_frame_ratio": 0.0,
        "crop_valid": crop_valid,
        "invalid_reason": invalid_reason,
        "source_frame_orientation": source_frame_orientation,
        "rotation_applied": "stage02_aligned_face_crop",
        "source_coordinate_system": "stage02_face_crop_pixel_v1",
    }
    return record, [
        ("face_crop", face_path),
        ("context_crop", context_path),
        ("face_validity_mask", face_mask_path),
        ("context_validity_mask", context_mask_path),
    ], transform_rows


def _expanded_face_rect(bbox: tuple[float, float, float, float], expansion: float) -> tuple[float, float, float, float]:
    left, top, right, bottom = bbox
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    side = max(right - left, bottom - top) * expansion
    return (cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0)


def _expanded_context_rect(bbox: tuple[float, float, float, float], policy: CropPolicy) -> tuple[float, float, float, float]:
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top
    cx = (left + right) / 2.0
    return (
        cx - width * policy.context_bbox_expansion_x / 2.0,
        top - height * (policy.context_bbox_expansion_top - 1.0),
        cx + width * policy.context_bbox_expansion_x / 2.0,
        bottom + height * (policy.context_bbox_expansion_bottom - 1.0),
    )


def _warp_crop(frame: np.ndarray, matrix_3x3, output_size: tuple[int, int], policy: CropPolicy) -> tuple[np.ndarray, np.ndarray]:
    out_w, out_h = output_size
    affine = np.asarray([matrix_3x3[0], matrix_3x3[1]], dtype=np.float32)
    interpolation = cv2.INTER_LINEAR if policy.interpolation == "linear" else cv2.INTER_NEAREST
    crop = cv2.warpAffine(
        frame,
        affine,
        (out_w, out_h),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=policy.border_value,
    )
    source_mask = np.full(frame.shape[:2], 255, dtype=np.uint8)
    mask = cv2.warpAffine(
        source_mask,
        affine,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return crop, mask


def _write_png(context: WorkerExecutionContext, relative_path: str, image: np.ndarray) -> Path:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("SYSTEM_CROP_WRITE_FAILED")
    return context.workspace_capability.write_bytes(relative_path, encoded.tobytes())


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [json.loads(line) for line in text.splitlines()]


def _identity_by_tracklet(identities: list[dict[str, object]]) -> dict[str, str]:
    result = {}
    for identity in identities:
        for tracklet_id in identity.get("member_tracklet_ids", []):
            result[str(tracklet_id)] = str(identity["identity_key"])
    return result


def _transform_row(crop_id: str, name: str, matrix, inverse, error: float, source: str, target: str) -> dict[str, object]:
    return {
        "crop_id": crop_id,
        "transform_name": name,
        "source_coordinate_system": source,
        "target_coordinate_system": target,
        "matrix_3x3": matrix,
        "inverse_matrix_3x3": inverse,
        "round_trip_error": error,
    }


def _crop_id(stage03_hash: str, detection_id: str, policy: CropPolicy) -> str:
    digest = canonical_hash(
        {
            "stage03_content_hash": stage03_hash,
            "detection_id": detection_id,
            "crop_policy_hash": policy.policy_hash,
        }
    ).split(":", 1)[1]
    return f"crop_{digest[:20]}"


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    return ArtifactDescriptor(
        relative_path=path.relative_to(root).as_posix(),
        semantic_role=role,
        media_type="image/png" if path.suffix == ".png" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json"),
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
        coordinate_system_ref=_coordinate_role(role),
    )


def _coordinate_role(role: str) -> str | None:
    if role in {"face_crop", "face_validity_mask"}:
        return "face_crop_pixel_v1@1.0.0"
    if role in {"context_crop", "context_validity_mask"}:
        return "context_crop_pixel_v1@1.0.0"
    return None


def _crop_summary(records: list[dict[str, object]]) -> dict[str, object]:
    return {
        "crop_count": len(records),
        "valid_crop_count": sum(1 for row in records if row["crop_valid"]),
        "invalid_crop_count": sum(1 for row in records if not row["crop_valid"]),
        "mean_out_of_frame_ratio": round(sum(float(row["out_of_frame_ratio"]) for row in records) / max(1, len(records)), 6),
    }


def _package_lineage(package) -> dict[str, str]:
    return {
        "stage_id": package.stage_id,
        "version": package.version,
        "content_hash": package.content_hash,
        "archive_hash": package.archive_hash,
        "schema_name": package.schema_name,
    }


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


def _safe_key(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)

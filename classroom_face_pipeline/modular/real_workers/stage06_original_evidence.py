from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.landmark_adapter import (
    DeterministicOriginalLandmarkAdapter,
    OriginalLandmarkAdapter,
    validate_landmark_batch,
)
from classroom_face_pipeline.modular.cropping.transforms import transform_point
from classroom_face_pipeline.modular.evidence import OriginalEvidencePolicy, regional_confidence_rows, temporal_motion
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


class RealStage06OriginalEvidenceWorker:
    worker_name = "real_stage06_original_evidence"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        landmark_adapter: OriginalLandmarkAdapter | None = None,
        policy: OriginalEvidencePolicy | None = None,
    ) -> None:
        self.landmark_adapter = landmark_adapter or DeterministicOriginalLandmarkAdapter()
        if self.landmark_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or OriginalEvidencePolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage04, stage05 = _required_refs(context)
        roots = {
            package.stage_id: context.package_store.joinpath(*package.package_path.split("/"))
            for package in (stage04, stage05)
        }
        selection_manifest = json.loads(
            (roots["05_quality_selection"] / "manifests" / "reconstruction_selection_manifest.json").read_text()
        )
        selection_hash = selection_manifest["selection_hash"]
        reconstruction_rows = _read_jsonl(roots["05_quality_selection"] / "selections" / "reconstruction_selection.jsonl")
        if file_sha256(roots["05_quality_selection"] / "selections" / "reconstruction_selection.jsonl") != selection_hash:
            raise ValueError("LINEAGE_RECONSTRUCTION_SELECTION_HASH_MISMATCH")
        crop_rows = {
            row["crop_id"]: row
            for row in _read_jsonl(roots["04_context_crops"] / "manifests" / "crop_manifest.jsonl")
        }
        transform_rows = _read_jsonl(roots["04_context_crops"] / "transforms" / "crop_transforms.jsonl")
        transforms = {
            (row["crop_id"], row["transform_name"]): row
            for row in transform_rows
        }
        sequence_rows = _sequence_rows(reconstruction_rows, crop_rows, selection_hash)
        face_crops = []
        face_masks = []
        for row in sequence_rows:
            crop_row = crop_rows[row["crop_id"]]
            crop_path = roots["04_context_crops"] / str(crop_row["face_crop_ref"])
            mask_path = roots["04_context_crops"] / str(crop_row["face_mask_ref"])
            face = cv2.imread(str(crop_path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if face is None or mask is None:
                raise ValueError("LINEAGE_CROP_ARTIFACT_HASH_MISMATCH")
            face_crops.append(face)
            face_masks.append(mask)
        landmark_result = self.landmark_adapter.estimate_batch(face_crops, device_context=context.device_context)
        validate_landmark_batch(landmark_result, adapter=self.landmark_adapter, frame_count=len(face_crops))
        landmarks_face = landmark_result.points.astype(np.float32)
        confidence = landmark_result.confidences.astype(np.float32)
        landmarks_video = np.zeros_like(landmarks_face)
        visibility = np.zeros(confidence.shape, dtype=np.float32)
        valid = np.zeros(confidence.shape, dtype=np.bool_)
        failure_codes: list[dict[str, object]] = []
        for seq_idx, row in enumerate(sequence_rows):
            face_to_frame = tuple(tuple(float(v) for v in line) for line in transforms[(row["crop_id"], "face_to_frame")]["matrix_3x3"])
            frame_to_face = tuple(tuple(float(v) for v in line) for line in transforms[(row["crop_id"], "frame_to_face")]["matrix_3x3"])
            mask = face_masks[seq_idx]
            h, w = mask.shape[:2]
            for lm_idx, point in enumerate(landmarks_face[seq_idx]):
                x, y = float(point[0]), float(point[1])
                in_bounds = -self.policy.maximum_out_of_crop_tolerance_pixels <= x < w + self.policy.maximum_out_of_crop_tolerance_pixels and -self.policy.maximum_out_of_crop_tolerance_pixels <= y < h + self.policy.maximum_out_of_crop_tolerance_pixels
                mask_support = in_bounds and mask[min(max(int(round(y)), 0), h - 1), min(max(int(round(x)), 0), w - 1)] > 0
                conf_ok = confidence[seq_idx, lm_idx] >= self.policy.minimum_landmark_confidence
                frame_point = transform_point(face_to_frame, (x, y))
                round_trip = transform_point(frame_to_face, frame_point)
                round_trip_ok = max(abs(round_trip[0] - x), abs(round_trip[1] - y)) <= self.policy.transform_round_trip_tolerance
                landmarks_video[seq_idx, lm_idx] = frame_point
                visibility[seq_idx, lm_idx] = float(confidence[seq_idx, lm_idx]) if mask_support and round_trip_ok else 0.0
                valid[seq_idx, lm_idx] = bool(conf_ok and mask_support and round_trip_ok)
                code = None
                if not np.isfinite(point).all():
                    code = "MODEL_LANDMARK_OUTPUT_INVALID"
                elif not conf_ok:
                    code = "QUALITY_LANDMARK_CONFIDENCE_LOW"
                elif not in_bounds:
                    code = "QUALITY_LANDMARK_OUTSIDE_CROP"
                elif not mask_support:
                    code = "QUALITY_VISIBILITY_SUPPORT_INSUFFICIENT"
                elif not round_trip_ok:
                    code = "LINEAGE_TRANSFORM_REFERENCE_INVALID"
                failure_codes.append(
                    {
                        "sequence_index": seq_idx,
                        "landmark_index": lm_idx,
                        "valid": bool(valid[seq_idx, lm_idx]),
                        "failure_code": code,
                    }
                )
        displacement, velocity, flow, flow_valid, fb_error, pair_rows = temporal_motion(
            landmarks_face,
            valid,
            tuple(sequence_rows),
            self.policy,
        )
        regional_rows = regional_confidence_rows(confidence, visibility, valid, calibration_ref="original_evidence_calibration_v1")
        paths = _write_evidence_artifacts(
            context=context,
            stage04_ref=stage04,
            stage05_ref=stage05,
            sequence_rows=sequence_rows,
            selection_hash=selection_hash,
            landmarks_face=landmarks_face,
            landmarks_video=landmarks_video,
            confidence=confidence,
            visibility=visibility,
            valid=valid,
            failure_codes=failure_codes,
            displacement=displacement,
            velocity=velocity,
            flow=flow,
            flow_valid=flow_valid,
            fb_error=fb_error,
            pair_rows=pair_rows,
            regional_rows=regional_rows,
            policy=self.policy,
            adapter=self.landmark_adapter,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(_package_lineage(stage04), _package_lineage(stage05)),
            input_identity_hashes=(stage04.content_hash, stage05.content_hash, selection_hash),
        )
        valid_ratio = float(np.mean(valid)) if valid.size else 0.0
        pair_ratio = float(np.mean(flow_valid)) if flow_valid.size else 0.0
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "sequence_length": len(sequence_rows),
                "valid_landmark_ratio": round(valid_ratio, 6),
                "temporal_pair_ratio": round(pair_ratio, 6),
                "evidence_source": "original_stage04_face_crop",
                "enhancement_used": False,
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="original_evidence_package",
        )


def _required_refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"04_context_crops", "05_quality_selection"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["04_context_crops"], refs["05_quality_selection"]


def _sequence_rows(reconstruction_rows, crop_rows, selection_hash: str) -> list[dict[str, object]]:
    rows = []
    for idx, selected in enumerate(sorted(reconstruction_rows, key=lambda row: (int(row["frame_index"]), str(row["crop_id"])))):
        crop = crop_rows.get(selected["crop_id"])
        if crop is None:
            raise ValueError("CONTRACT_UNKNOWN_CROP_REFERENCE")
        rows.append(
            {
                "sequence_index": idx,
                "identity_key": selected["identity_key"],
                "tracklet_id": crop["tracklet_id"],
                "crop_id": selected["crop_id"],
                "detection_id": crop["detection_id"],
                "frame_index": int(selected["frame_index"]),
                "timestamp_seconds": None,
                "frame_checksum": selected["frame_checksum"],
                "face_crop_ref": selected["face_crop_ref"],
                "face_validity_mask_ref": crop["face_mask_ref"],
                "frame_to_face_transform_ref": "transforms/crop_transforms.jsonl#frame_to_face",
                "face_to_frame_transform_ref": "transforms/crop_transforms.jsonl#face_to_frame",
                "reconstruction_rank": int(selected["rank"]),
                "reconstruction_selection_hash": selection_hash,
            }
        )
    return rows


def _write_evidence_artifacts(
    *,
    context: WorkerExecutionContext,
    stage04_ref,
    stage05_ref,
    sequence_rows,
    selection_hash,
    landmarks_face,
    landmarks_video,
    confidence,
    visibility,
    valid,
    failure_codes,
    displacement,
    velocity,
    flow,
    flow_valid,
    fb_error,
    pair_rows,
    regional_rows,
    policy,
    adapter,
) -> tuple[tuple[str, Path], ...]:
    cap = context.workspace_capability
    ordered_path = _write_jsonl(cap, "manifests/ordered_frame_manifest.jsonl", sequence_rows)
    ordered_hash = file_sha256(ordered_path)
    summary_path = cap.write_text(
        "manifests/ordered_frame_manifest_summary.json",
        json.dumps(
            {
                "ordered_frame_manifest_hash": ordered_hash,
                "sequence_length": len(sequence_rows),
                "axis_semantics": ["sequence", "landmark", "xy"],
            },
            sort_keys=True,
        ),
    )
    lineage_path = cap.write_text(
        "manifests/source_lineage.json",
        json.dumps(
            {
                "stage04": _package_lineage(stage04_ref),
                "stage05": _package_lineage(stage05_ref),
                "evidence_source": "original_stage04_face_crop",
                "enhancement_used": False,
                "reconstruction_selection_hash": selection_hash,
                "crop_package_content_hash": stage04_ref.content_hash,
            },
            sort_keys=True,
        ),
    )
    policy_path = cap.write_text("manifests/evidence_policy.json", json.dumps(_plain(policy), sort_keys=True))
    adapter_path = cap.write_text(
        "manifests/adapter_provenance.json",
        json.dumps(
            {
                "adapter_name": adapter.adapter_name,
                "adapter_version": adapter.adapter_version,
                "landmark_schema": adapter.landmark_schema,
                "landmark_count": adapter.landmark_count,
                "model_manifest_hash": adapter.model_manifest_hash,
                "coordinate_system_ref": "face_crop_pixel_v1@1.0.0",
                "confidence_calibration": "deterministic_landmark_confidence_v1",
            },
            sort_keys=True,
        ),
    )
    landmarks_face_path = cap.write_bytes("landmarks/landmarks_face.npy", _npy(landmarks_face))
    landmarks_video_path = cap.write_bytes("landmarks/landmarks_video.npy", _npy(landmarks_video))
    confidence_path = cap.write_bytes("landmarks/landmark_confidence.npy", _npy(confidence))
    visibility_path = cap.write_bytes("landmarks/landmark_visibility.npy", _npy(visibility))
    valid_path = cap.write_bytes("landmarks/landmark_valid.npy", _npy(valid))
    failure_codes_path = _write_jsonl(cap, "landmarks/landmark_failure_codes.jsonl", failure_codes)
    displacement_path = cap.write_bytes("motion/landmark_displacement.npy", _npy(displacement))
    velocity_path = cap.write_bytes("motion/landmark_velocity.npy", _npy(velocity))
    flow_path = cap.write_bytes("motion/optical_flow.npy", _npy(flow))
    flow_valid_path = cap.write_bytes("motion/flow_valid.npy", _npy(flow_valid))
    fb_error_path = cap.write_bytes("motion/forward_backward_error.npy", _npy(fb_error))
    pair_manifest_path = _write_jsonl(cap, "motion/temporal_pair_manifest.jsonl", list(pair_rows))
    regional_path = _write_jsonl(cap, "regions/regional_confidence.jsonl", list(regional_rows))
    regional_support = np.asarray([[row["support_count"], row["total_count"]] for row in regional_rows], dtype=np.float32)
    regional_support_path = cap.write_bytes("regions/regional_support.npy", _npy(regional_support))
    regional_failure = np.asarray([row["status"] != "accepted" for row in regional_rows], dtype=np.bool_)
    regional_failure_path = cap.write_bytes("regions/regional_failure_mask.npy", _npy(regional_failure))
    landmark_failure_mask = ~valid
    visibility_failure_mask = visibility < policy.minimum_landmark_confidence
    temporal_failure_mask = ~flow_valid
    landmark_failure_path = cap.write_bytes("masks/landmark_failure_mask.npy", _npy(landmark_failure_mask))
    visibility_failure_path = cap.write_bytes("masks/visibility_failure_mask.npy", _npy(visibility_failure_mask))
    temporal_failure_path = cap.write_bytes("masks/temporal_motion_failure_mask.npy", _npy(temporal_failure_mask))
    identity_summary = _identity_summary(sequence_rows, valid, flow_valid, policy)
    identity_summary_path = _write_jsonl(cap, "metrics/identity_evidence_summary.jsonl", identity_summary)
    stage_summary_path = cap.write_text(
        "metrics/stage_evidence_summary.json",
        json.dumps(
            {
                "ordered_frame_manifest_hash": ordered_hash,
                "sequence_length": len(sequence_rows),
                "valid_landmark_ratio": round(float(np.mean(valid)) if valid.size else 0.0, 6),
                "temporal_support_ratio": round(float(np.mean(flow_valid)) if flow_valid.size else 0.0, 6),
            },
            sort_keys=True,
        ),
    )
    package_path = cap.write_text(
        "outputs/original_evidence_package.json",
        json.dumps(
            {
                "schema_name": "original_evidence_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "evidence_source": "original_stage04_face_crop",
                "enhancement_used": False,
                "ordered_frame_manifest_hash": ordered_hash,
                "sequence_length": len(sequence_rows),
                "landmark_schema": adapter.landmark_schema,
                "landmark_count": adapter.landmark_count,
                "temporal_support_status": "sufficient" if (flow_valid.size and float(np.mean(flow_valid)) >= policy.minimum_temporal_pair_ratio) else "partial",
            },
            sort_keys=True,
        ),
    )
    return (
        ("ordered_evidence_frame_manifest", ordered_path),
        ("ordered_evidence_frame_manifest", summary_path),
        ("source_lineage", lineage_path),
        ("original_evidence_policy", policy_path),
        ("adapter_provenance", adapter_path),
        ("original_face_landmarks", landmarks_face_path),
        ("original_face_landmarks", landmarks_video_path),
        ("original_landmark_confidence", confidence_path),
        ("original_landmark_visibility", visibility_path),
        ("original_evidence_failure_mask", valid_path),
        ("original_evidence_failure_mask", failure_codes_path),
        ("original_temporal_motion", displacement_path),
        ("original_temporal_motion", velocity_path),
        ("original_optical_flow", flow_path),
        ("original_optical_flow", flow_valid_path),
        ("original_optical_flow", fb_error_path),
        ("original_temporal_motion", pair_manifest_path),
        ("original_regional_confidence", regional_path),
        ("original_regional_confidence", regional_support_path),
        ("original_evidence_failure_mask", regional_failure_path),
        ("original_evidence_failure_mask", landmark_failure_path),
        ("original_evidence_failure_mask", visibility_failure_path),
        ("original_evidence_failure_mask", temporal_failure_path),
        ("original_evidence_metrics", identity_summary_path),
        ("original_evidence_metrics", stage_summary_path),
        ("original_evidence_package", package_path),
    )


def _identity_summary(sequence_rows, valid, flow_valid, policy):
    by_identity: dict[str, list[int]] = {}
    for row in sequence_rows:
        by_identity.setdefault(str(row["identity_key"]), []).append(int(row["sequence_index"]))
    rows = []
    for identity_key in sorted(by_identity):
        indices = by_identity[identity_key]
        valid_ratio = float(np.mean(valid[indices])) if indices else 0.0
        if len(indices) >= policy.minimum_sequence_frames and valid_ratio >= policy.minimum_valid_landmark_ratio:
            gate = "approved" if flow_valid.size == 0 or float(np.mean(flow_valid)) >= policy.minimum_temporal_pair_ratio else "review_required"
        else:
            gate = "rejected"
        rows.append(
            {
                "identity_key": identity_key,
                "sequence_length": len(indices),
                "valid_landmark_ratio": round(valid_ratio, 6),
                "temporal_support_status": "sufficient" if gate == "approved" else "partial",
                "gate_recommendation": gate,
            }
        )
    return rows


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        with path.open("rb") as handle:
            arr = np.load(handle)
            shape = tuple(arr.shape)
            dtype = str(arr.dtype)
    return ArtifactDescriptor(
        relative_path=path.relative_to(root).as_posix(),
        semantic_role=role,
        media_type="application/x-npy" if path.suffix == ".npy" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json"),
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
        shape=shape,
        dtype=dtype,
        coordinate_system_ref="face_crop_pixel_v1@1.0.0" if path.name == "landmarks_face.npy" else ("video_pixel_v1@1.0.0" if path.name == "landmarks_video.npy" else None),
    )


def _npy(array: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(_plain(row), sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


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
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


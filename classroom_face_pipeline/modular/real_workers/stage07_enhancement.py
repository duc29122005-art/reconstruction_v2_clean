from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.enhancement_adapter import (
    DeterministicTemporalEnhancementAdapter,
    TemporalEnhancementAdapter,
    validate_enhancement_batch,
)
from classroom_face_pipeline.modular.adapters.landmark_adapter import (
    DeterministicOriginalLandmarkAdapter,
    OriginalLandmarkAdapter,
    validate_landmark_batch,
)
from classroom_face_pipeline.modular.enhancement import TemporalEnhancementPolicy, assess_regions, landmark_drift, temporal_flicker
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


class RealStage07EnhancementWorker:
    worker_name = "real_stage07_enhancement"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        enhancement_adapter: TemporalEnhancementAdapter | None = None,
        landmark_adapter: OriginalLandmarkAdapter | None = None,
        policy: TemporalEnhancementPolicy | None = None,
    ) -> None:
        self.enhancement_adapter = enhancement_adapter or DeterministicTemporalEnhancementAdapter()
        self.landmark_adapter = landmark_adapter or DeterministicOriginalLandmarkAdapter()
        if self.enhancement_adapter.fixture_only or self.landmark_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or TemporalEnhancementPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage04, stage06 = _required_refs(context)
        roots = {
            package.stage_id: context.package_store.joinpath(*package.package_path.split("/"))
            for package in (stage04, stage06)
        }
        sequence = _read_jsonl(roots["06_original_branch"] / "manifests" / "ordered_frame_manifest.jsonl")
        summary = json.loads((roots["06_original_branch"] / "manifests" / "ordered_frame_manifest_summary.json").read_text())
        sequence_hash = summary["ordered_frame_manifest_hash"]
        if file_sha256(roots["06_original_branch"] / "manifests" / "ordered_frame_manifest.jsonl") != sequence_hash:
            raise ValueError("LINEAGE_ORIGINAL_EVIDENCE_SEQUENCE_MISMATCH")
        frames = []
        for row in sequence:
            frame = cv2.imread(str(roots["04_context_crops"] / str(row["face_crop_ref"])))
            if frame is None:
                raise ValueError("LINEAGE_ORIGINAL_CROP_REFERENCE_INVALID")
            frames.append(frame)
        if not frames:
            frame_shape = (0, 0, 3)
        else:
            frame_shape = frames[0].shape
        enhancement = self.enhancement_adapter.enhance_sequence(
            frames,
            sequence_manifest=sequence,
            device_context=context.device_context,
        )
        validate_enhancement_batch(
            enhancement,
            adapter=self.enhancement_adapter,
            frame_count=len(frames),
            frame_shape=frame_shape,
        )
        enhanced_for_landmarks = [frame if frame is not None else np.zeros(frame_shape, dtype=np.uint8) for frame in enhancement.enhanced_frames]
        landmark_result = self.landmark_adapter.estimate_batch(enhanced_for_landmarks, device_context=context.device_context)
        validate_landmark_batch(landmark_result, adapter=self.landmark_adapter, frame_count=len(frames))
        original_landmarks = np.load(roots["06_original_branch"] / "landmarks" / "landmarks_face.npy")
        drift = landmark_drift(original_landmarks, landmark_result.points.astype(np.float32))
        region_rows, allowed, restricted, rejected = assess_regions(
            drift,
            landmark_result.confidences.astype(np.float32),
            enhancement.frame_available,
            self.policy,
        )
        frame_rows, paths = _write_enhanced_images(context, sequence, enhancement, allowed, restricted, rejected, drift, self.policy)
        flicker = temporal_flicker(np.asarray([frame if frame is not None else np.zeros(frame_shape, dtype=np.uint8) for frame in enhancement.enhanced_frames]))
        output_paths = _write_artifacts(
            context=context,
            stage04_ref=stage04,
            stage06_ref=stage06,
            sequence_hash=sequence_hash,
            frame_rows=frame_rows,
            region_rows=region_rows,
            enhanced_landmarks=landmark_result.points.astype(np.float32),
            enhanced_confidence=landmark_result.confidences.astype(np.float32),
            drift=drift,
            flicker=flicker,
            allowed=allowed,
            restricted=restricted,
            rejected=rejected,
            available=enhancement.frame_available,
            policy=self.policy,
            enhancement=enhancement,
            enhancement_adapter=self.enhancement_adapter,
            landmark_adapter=self.landmark_adapter,
        )
        paths.extend(output_paths)
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(_package_lineage(stage04), _package_lineage(stage06)),
            input_identity_hashes=(stage04.content_hash, stage06.content_hash, sequence_hash),
        )
        accepted_frame_ratio = sum(1 for row in frame_rows if row["frame_status"] == "accepted") / max(1, len(frame_rows))
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "sequence_length": len(sequence),
                "accepted_frame_ratio": round(accepted_frame_ratio, 6),
                "enhancement_replaces_original": False,
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="enhanced_evidence_package",
        )


def _required_refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"04_context_crops", "06_original_branch"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["04_context_crops"], refs["06_original_branch"]


def _write_enhanced_images(context, sequence, enhancement, allowed, restricted, rejected, drift, policy):
    paths: list[tuple[str, Path]] = []
    rows = []
    region_names = ("left_eye", "right_eye", "left_brow", "right_brow", "nose", "mouth", "jaw_contour", "global_face")
    for idx, row in enumerate(sequence):
        accepted = tuple(region_names[i] for i, value in enumerate(allowed[idx]) if value)
        rest = tuple(region_names[i] for i, value in enumerate(restricted[idx]) if value)
        rej = tuple(region_names[i] for i, value in enumerate(rejected[idx]) if value)
        unavailable = tuple(region_names) if not bool(enhancement.frame_available[idx]) else ()
        status = "unavailable" if unavailable else ("accepted" if accepted else "rejected")
        enhanced_ref = None
        if enhancement.enhanced_frames[idx] is not None:
            rel = f"enhanced/{_safe(row['identity_key'])}/{idx:06d}.png"
            enhanced_path = _write_png(context, rel, enhancement.enhanced_frames[idx])
            paths.append(("enhanced_face_crop", enhanced_path))
            enhanced_ref = rel
        rows.append(
            {
                "sequence_index": idx,
                "identity_key": row["identity_key"],
                "crop_id": row["crop_id"],
                "frame_index": row["frame_index"],
                "frame_checksum": row["frame_checksum"],
                "original_crop_ref": row["face_crop_ref"],
                "enhanced_crop_ref": enhanced_ref,
                "frame_status": status,
                "accepted_region_names": accepted,
                "restricted_region_names": rest,
                "rejected_region_names": rej,
                "unavailable_region_names": unavailable,
                "enhancement_confidence": None if unavailable else float(enhancement.confidence[idx]),
                "drift_score": None if unavailable else round(float(np.mean(drift[idx])), 6),
                "failure_reasons": ("MODEL_ENHANCEMENT_OUTPUT_INVALID",) if unavailable else (() if accepted else ("QUALITY_ENHANCEMENT_DRIFT_EXCESSIVE",)),
            }
        )
    return rows, paths


def _write_artifacts(
    *,
    context,
    stage04_ref,
    stage06_ref,
    sequence_hash,
    frame_rows,
    region_rows,
    enhanced_landmarks,
    enhanced_confidence,
    drift,
    flicker,
    allowed,
    restricted,
    rejected,
    available,
    policy,
    enhancement,
    enhancement_adapter,
    landmark_adapter,
):
    cap = context.workspace_capability
    frame_manifest = _write_jsonl(cap, "manifests/enhanced_frame_manifest.jsonl", frame_rows)
    region_manifest = _write_jsonl(cap, "manifests/region_decision_manifest.jsonl", region_rows)
    lineage = cap.write_text(
        "manifests/source_lineage.json",
        json.dumps(
            {
                "stage04": _package_lineage(stage04_ref),
                "stage06": _package_lineage(stage06_ref),
                "ordered_frame_manifest_hash": sequence_hash,
                "enhancement_source": "original_stage04_face_crop",
                "replaces_original_evidence": False,
            },
            sort_keys=True,
        ),
    )
    policy_path = cap.write_text("manifests/enhancement_policy.json", json.dumps(_plain(policy), sort_keys=True))
    adapter_path = cap.write_text(
        "manifests/adapter_provenance.json",
        json.dumps(
            {
                "enhancement_adapter": enhancement.adapter_name,
                "enhancement_adapter_version": enhancement.adapter_version,
                "enhancement_model_manifest_hash": enhancement.model_manifest_hash,
                "landmark_adapter": landmark_adapter.adapter_name,
                "landmark_schema": landmark_adapter.landmark_schema,
                "device": enhancement.device,
                "precision": enhancement.precision,
            },
            sort_keys=True,
        ),
    )
    landmarks = cap.write_bytes("landmarks/enhanced_landmarks_face.npy", _npy(enhanced_landmarks))
    confidence = cap.write_bytes("landmarks/enhanced_landmark_confidence.npy", _npy(enhanced_confidence))
    drift_path = cap.write_bytes("landmarks/landmark_drift.npy", _npy(drift.astype(np.float32)))
    regional_drift = _write_jsonl(cap, "drift/regional_drift.jsonl", region_rows)
    temporal = cap.write_bytes("drift/temporal_drift.npy", _npy(flicker.astype(np.float32)))
    visibility = cap.write_bytes("drift/visibility_consistency.npy", _npy((1.0 - drift).astype(np.float32)))
    frame_summary = _write_jsonl(cap, "drift/frame_drift_summary.jsonl", [
        {"sequence_index": i, "global_landmark_drift": round(float(np.mean(drift[i])), 6)}
        for i in range(drift.shape[0])
    ])
    allowed_path = cap.write_bytes("masks/enhanced_region_allowed.npy", _npy(allowed))
    restricted_path = cap.write_bytes("masks/enhanced_region_restricted.npy", _npy(restricted))
    rejected_path = cap.write_bytes("masks/enhanced_region_rejected.npy", _npy(rejected))
    available_path = cap.write_bytes("masks/enhanced_frame_available.npy", _npy(available))
    identity_summary = _write_jsonl(cap, "metrics/identity_enhancement_summary.jsonl", _identity_summary(frame_rows))
    stage_summary = cap.write_text(
        "metrics/stage_enhancement_summary.json",
        json.dumps(
            {
                "sequence_length": len(frame_rows),
                "accepted_frame_count": sum(1 for row in frame_rows if row["frame_status"] == "accepted"),
                "unavailable_frame_count": sum(1 for row in frame_rows if row["frame_status"] == "unavailable"),
                "ordered_frame_manifest_hash": sequence_hash,
            },
            sort_keys=True,
        ),
    )
    package = cap.write_text(
        "outputs/enhanced_evidence_package.json",
        json.dumps(
            {
                "schema_name": "enhanced_evidence_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "ordered_frame_manifest_hash": sequence_hash,
                "enhanced_replaces_original": False,
            },
            sort_keys=True,
        ),
    )
    return [
        ("enhancement_frame_availability", frame_manifest),
        ("enhancement_region_decision", region_manifest),
        ("source_lineage", lineage),
        ("enhancement_policy", policy_path),
        ("adapter_provenance", adapter_path),
        ("enhanced_landmarks", landmarks),
        ("enhanced_landmarks", confidence),
        ("enhancement_landmark_drift", drift_path),
        ("enhancement_regional_drift", regional_drift),
        ("enhancement_temporal_drift", temporal),
        ("enhancement_regional_drift", visibility),
        ("enhancement_landmark_drift", frame_summary),
        ("enhancement_failure_mask", allowed_path),
        ("enhancement_failure_mask", restricted_path),
        ("enhancement_failure_mask", rejected_path),
        ("enhancement_frame_availability", available_path),
        ("enhancement_metrics", identity_summary),
        ("enhancement_metrics", stage_summary),
        ("enhanced_evidence_package", package),
    ]


def _identity_summary(frame_rows):
    by_identity: dict[str, list[dict[str, object]]] = {}
    for row in frame_rows:
        by_identity.setdefault(str(row["identity_key"]), []).append(row)
    rows = []
    for identity, items in by_identity.items():
        accepted = sum(1 for row in items if row["frame_status"] == "accepted")
        rows.append({"identity_key": identity, "frame_count": len(items), "accepted_frame_count": accepted, "gate_recommendation": "approved" if accepted else "rejected"})
    return rows


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    return ArtifactDescriptor(
        relative_path=path.relative_to(root).as_posix(),
        semantic_role=role,
        media_type="image/png" if path.suffix == ".png" else ("application/x-npy" if path.suffix == ".npy" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json")),
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
        shape=shape,
        dtype=dtype,
    )


def _write_png(context, relative_path: str, image) -> Path:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("SYSTEM_TEMPORAL_ENHANCEMENT_FAILED")
    return context.workspace_capability.write_bytes(relative_path, encoded.tobytes())


def _npy(array) -> bytes:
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
    return {"stage_id": package.stage_id, "version": package.version, "content_hash": package.content_hash, "archive_hash": package.archive_hash, "schema_name": package.schema_name}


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


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in str(value))


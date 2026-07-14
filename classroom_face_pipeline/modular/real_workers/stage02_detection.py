from __future__ import annotations

import json
from pathlib import Path

from classroom_face_pipeline.modular.adapters.insightface_adapter import (
    FaceDetectionAdapter,
    validate_detection_batch,
)
from classroom_face_pipeline.modular.adapters.video_decoder import (
    OpenCvVideoDecoderAdapter,
    VideoDecoderAdapter,
    frame_identity_hash,
)
from classroom_face_pipeline.modular.foundation import canonical_hash, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


class RealStage02DetectionWorker:
    worker_name = "real_stage02_detection"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        detection_adapter: FaceDetectionAdapter,
        decoder: VideoDecoderAdapter | None = None,
        batch_size: int = 8,
    ) -> None:
        if detection_adapter.fixture_only:
            self.fixture_only = True
        self.detection_adapter = detection_adapter
        self.decoder = decoder or OpenCvVideoDecoderAdapter()
        self.batch_size = batch_size

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage01 = _single_stage01_ref(context)
        stage01_root = context.package_store.joinpath(*stage01.package_path.split("/"))
        video_index = json.loads(
            (stage01_root / "outputs" / "video_index_package.json").read_text(encoding="utf-8")
        )
        run = context.resolved_input.run
        source_video = Path(run.primary_video.source_uri)
        source_checksum = file_sha256(source_video)
        if source_checksum != video_index["source_video"]["checksum"]:
            raise ValueError("LINEAGE_SOURCE_VIDEO_CHECKSUM_MISMATCH")

        frame_records = video_index["frames"]
        detections: list[dict[str, object]] = []
        unavailable: list[dict[str, object]] = []
        frame_shapes: list[tuple[int, int]] = []
        decoded_frames: list[object] = []
        decoded_frame_records: list[dict[str, object]] = []
        for frame_record in frame_records:
            frame_index = int(frame_record["frame_index"])
            if frame_record["decode_status"] != "decoded":
                unavailable.append(
                    {
                        "frame_index": frame_index,
                        "reason_code": "SYSTEM_FRAME_DECODE_FAILED",
                    }
                )
                continue
            try:
                frame = self.decoder.decode_frame(source_video, frame_index)
            except Exception:
                unavailable.append(
                    {
                        "frame_index": frame_index,
                        "reason_code": "SYSTEM_FRAME_DECODE_FAILED",
                    }
                )
                continue
            expected_checksum = frame_record.get("frame_checksum")
            if expected_checksum and frame_identity_hash(frame, frame_index) != expected_checksum:
                raise ValueError("LINEAGE_FRAME_CHECKSUM_MISMATCH")
            decoded_frames.append(frame)
            decoded_frame_records.append(frame_record)
            frame_shapes.append((int(frame.shape[0]), int(frame.shape[1])))

        detection_result = self.detection_adapter.detect_batch(
            decoded_frames,
            device_context=context.device_context,
        )
        validate_detection_batch(
            detection_result,
            resource_manifest=self.detection_adapter.resource_manifest,
            frame_shapes=frame_shapes,
        )
        model_config_hash = canonical_hash(
            {
                "adapter_name": self.detection_adapter.adapter_name,
                "adapter_version": self.detection_adapter.adapter_version,
                "resource": self.detection_adapter.resource_manifest.manifest_hash,
            }
        )
        for frame_record, frame_detections in zip(
            decoded_frame_records,
            detection_result.detections_by_frame,
        ):
            for ordinal, detection in enumerate(frame_detections):
                row = _detection_row(
                    frame_record=frame_record,
                    detection=detection,
                    ordinal=ordinal,
                    model_config_hash=model_config_hash,
                )
                detections.append(row)

        paths = _write_detection_artifacts(
            context,
            detections,
            unavailable,
            detection_result,
            adapter=self.detection_adapter,
        )
        descriptors = tuple(
            ArtifactDescriptor(
                relative_path=path.relative_to(context.workspace_capability.root_path).as_posix(),
                semantic_role=role,
                media_type="application/json" if path.suffix != ".jsonl" else "application/x-jsonlines",
                checksum=file_sha256(path),
                size_bytes=path.stat().st_size,
            )
            for role, path in paths
        )
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(
                {
                    "stage_id": stage01.stage_id,
                    "version": stage01.version,
                    "content_hash": stage01.content_hash,
                    "archive_hash": stage01.archive_hash,
                    "schema_name": stage01.schema_name,
                },
            ),
            input_identity_hashes=(stage01.content_hash, source_checksum),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "frames_processed": len(decoded_frame_records),
                "frames_unavailable": len(unavailable),
                "detection_count": len(detections),
                "embedding_invalid_count": sum(1 for row in detections if not row["embedding_valid"]),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="detection_package",
        )


def _single_stage01_ref(context: WorkerExecutionContext):
    refs = [package for package in context.resolved_input.upstream_packages if package.stage_id == "01_video_index"]
    if len(refs) != 1:
        raise ValueError("DEPENDENCY_NOT_AVAILABLE: 01_video_index")
    return refs[0]


def _detection_row(
    *,
    frame_record: dict[str, object],
    detection,
    ordinal: int,
    model_config_hash: str,
) -> dict[str, object]:
    normalized_bbox = tuple(round(float(value), 3) for value in detection.bbox_xyxy)
    detection_id = canonical_hash(
        {
            "frame_checksum": frame_record.get("frame_checksum"),
            "bbox": normalized_bbox,
            "ordinal": ordinal,
            "model_config_hash": model_config_hash,
        }
    )
    return {
        "detection_id": f"det_{detection_id.split(':', 1)[1][:24]}",
        "frame_index": frame_record["frame_index"],
        "frame_checksum": frame_record.get("frame_checksum"),
        "timestamp_seconds": frame_record["timestamp_seconds"],
        "bbox_xyxy": list(detection.bbox_xyxy),
        "landmarks_5_xy": [list(point) for point in detection.landmarks_5_xy],
        "detection_score": detection.detection_score,
        "detection_valid": detection.detection_valid,
        "landmarks_valid": detection.landmarks_valid,
        "face_width_pixels": detection.face_width_pixels,
        "face_height_pixels": detection.face_height_pixels,
        "embedding_valid": detection.embedding_valid,
        "embedding_quality_reason": detection.embedding_quality_reason,
        "embedding": list(detection.embedding) if detection.embedding is not None else None,
    }


def _write_detection_artifacts(
    context: WorkerExecutionContext,
    detections: list[dict[str, object]],
    unavailable: list[dict[str, object]],
    detection_result,
    *,
    adapter: FaceDetectionAdapter,
) -> tuple[tuple[str, Path], ...]:
    cap = context.workspace_capability
    detection_lines = "\n".join(json.dumps(row, sort_keys=True) for row in detections)
    if detection_lines:
        detection_lines += "\n"
    detections_path = cap.write_text("detections/detections.jsonl", detection_lines)
    embedding_lines = "\n".join(
        json.dumps(
            {
                "detection_id": row["detection_id"],
                "embedding_valid": row["embedding_valid"],
                "embedding_quality_reason": row["embedding_quality_reason"],
            },
            sort_keys=True,
        )
        for row in detections
    )
    if embedding_lines:
        embedding_lines += "\n"
    embedding_path = cap.write_text("embeddings/embedding_reasons.jsonl", embedding_lines)
    manifest_path = cap.write_text(
        "manifests/frame_detection_manifest.json",
        json.dumps(
            {
                "schema_name": "detection_package",
                "schema_version": "1.0.0",
                "detections": len(detections),
                "unavailable_frames": unavailable,
            },
            sort_keys=True,
        ),
    )
    provenance_path = cap.write_text(
        "manifests/model_provenance.json",
            json.dumps(
                {
                    "adapter_name": adapter.adapter_name,
                    "adapter_version": adapter.adapter_version,
                    "provider": detection_result.provider,
                "device": detection_result.device,
                "precision": detection_result.precision,
                "model_manifest_hash": detection_result.model_manifest_hash,
            },
            sort_keys=True,
        ),
    )
    summary_path = cap.write_text(
        "outputs/detection_package.json",
        json.dumps(
            {
                "schema_name": "detection_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "detection_count": len(detections),
                "unavailable_frame_count": len(unavailable),
            },
            sort_keys=True,
        ),
    )
    return (
        ("detection_rows", detections_path),
        ("embedding_validity_manifest", embedding_path),
        ("frame_detection_manifest", manifest_path),
        ("model_provenance", provenance_path),
        ("detection_package", summary_path),
    )

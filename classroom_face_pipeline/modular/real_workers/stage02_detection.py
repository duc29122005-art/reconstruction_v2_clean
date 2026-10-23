from __future__ import annotations

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.insightface_adapter import (
    DetectionAdapterOutputError,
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
        sample_one_per_n_frames: int | None = None,
        sampling_seed: int = 1,
        first_minute_limit_seconds: float | None = 60.0,
        sampling_timeline_fps: float = 30.0,
    ) -> None:
        if detection_adapter.fixture_only:
            self.fixture_only = True
        self.detection_adapter = detection_adapter
        self.decoder = decoder or OpenCvVideoDecoderAdapter()
        self.batch_size = batch_size
        self.sample_one_per_n_frames = sample_one_per_n_frames
        self.sampling_seed = sampling_seed
        self.first_minute_limit_seconds = first_minute_limit_seconds
        self.sampling_timeline_fps = sampling_timeline_fps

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

        frame_records_all = video_index["frames"]
        frame_records, sampling_manifest = _sample_frame_records(
            frame_records_all,
            sample_one_per_n_frames=self.sample_one_per_n_frames,
            seed=self.sampling_seed,
            run_id=run.run_id,
            source_checksum=source_checksum,
            first_minute_limit_seconds=self.first_minute_limit_seconds,
            sampling_timeline_fps=self.sampling_timeline_fps,
        )
        detections: list[dict[str, object]] = []
        crop_artifacts: list[tuple[str, Path]] = []
        count_rows: list[dict[str, object]] = []
        unavailable: list[dict[str, object]] = []
        model_config_hash = canonical_hash(
            {
                "adapter_name": self.detection_adapter.adapter_name,
                "adapter_version": self.detection_adapter.adapter_version,
                "resource": self.detection_adapter.resource_manifest.manifest_hash,
            }
        )
        detection_result_metadata = None
        frames_processed = 0
        batch_records: list[dict[str, object]] = []
        batch_frames: list[object] = []
        batch_shapes: list[tuple[int, int]] = []
        for frame_record, frame in _iter_decoded_frame_records(
            source_video,
            frame_records,
            decoder=self.decoder,
            prefer_random_access=bool(self.sample_one_per_n_frames and self.sample_one_per_n_frames > 1),
        ):
            frame_index = int(frame_record["frame_index"])
            if frame is None:
                unavailable.append({"frame_index": frame_index, "reason_code": "SYSTEM_FRAME_DECODE_FAILED"})
                continue
            batch_records.append(frame_record)
            batch_frames.append(frame)
            batch_shapes.append((int(frame.shape[0]), int(frame.shape[1])))
            if len(batch_frames) >= self.batch_size:
                detection_result_metadata = self._process_detection_batch(
                    context=context,
                    records=batch_records,
                    frames=batch_frames,
                    frame_shapes=batch_shapes,
                    detections=detections,
                    crop_artifacts=crop_artifacts,
                    count_rows=count_rows,
                    model_config_hash=model_config_hash,
                )
                frames_processed += len(batch_frames)
                batch_records, batch_frames, batch_shapes = [], [], []
        if batch_frames:
            detection_result_metadata = self._process_detection_batch(
                context=context,
                records=batch_records,
                frames=batch_frames,
                frame_shapes=batch_shapes,
                detections=detections,
                crop_artifacts=crop_artifacts,
                count_rows=count_rows,
                model_config_hash=model_config_hash,
            )
            frames_processed += len(batch_frames)
        if detection_result_metadata is None:
            detection_result_metadata = {
                "provider": "not_evaluated",
                "device": context.device_context.device,
                "precision": context.device_context.precision,
                "model_manifest_hash": self.detection_adapter.resource_manifest.manifest_hash,
            }

        paths = _write_detection_artifacts(
            context,
            detections,
            unavailable,
            count_rows,
            detection_result_metadata,
            adapter=self.detection_adapter,
            extra_artifacts=crop_artifacts,
            sampling_manifest=sampling_manifest,
        )
        descriptors = tuple(
            ArtifactDescriptor(
                relative_path=path.relative_to(context.workspace_capability.root_path).as_posix(),
                semantic_role=role,
                media_type=_media_type(path),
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
                "frames_processed": frames_processed,
                "source_frame_count": len(frame_records_all),
                "eligible_frame_count_after_duration_limit": sampling_manifest[
                    "eligible_frame_count_after_duration_limit"
                ],
                "skipped_by_duration_limit_count": sampling_manifest[
                    "skipped_by_duration_limit_count"
                ],
                "sampling_policy": sampling_manifest["policy_name"],
                "sampling_timeline_fps": sampling_manifest["sampling_timeline_fps"],
                "sampling_interval_frames": sampling_manifest["sample_one_per_n_frames"],
                "sampled_frame_count": len(frame_records),
                "skipped_by_sampling_count": len(frame_records_all) - len(frame_records),
                "frames_unavailable": len(unavailable),
                "detection_count": len(detections),
                "production_eligible_detection_count": len(detections),
                "below_60px_rejected_count": sum(int(row["below_60px_count"]) for row in count_rows),
                "multi_detection_frame_count": sum(
                    1 for row in count_rows if int(row["rows_written"]) > 1
                ),
                "embedding_invalid_count": sum(1 for row in detections if not row["embedding_valid"]),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="detection_package",
        )

    def _process_detection_batch(
        self,
        *,
        context: WorkerExecutionContext,
        records: list[dict[str, object]],
        frames: list[object],
        frame_shapes: list[tuple[int, int]],
        detections: list[dict[str, object]],
        crop_artifacts: list[tuple[str, Path]],
        count_rows: list[dict[str, object]],
        model_config_hash: str,
    ) -> dict[str, object]:
        detection_result = self.detection_adapter.detect_batch(
            frames,
            device_context=context.device_context,
        )
        try:
            validate_detection_batch(
                detection_result,
                resource_manifest=self.detection_adapter.resource_manifest,
                frame_shapes=frame_shapes,
            )
        except DetectionAdapterOutputError as exc:
            if str(exc) not in {"MODEL_OUTPUT_BBOX_OUT_OF_BOUNDS", "MODEL_OUTPUT_LANDMARK_OUT_OF_BOUNDS"}:
                raise
        for frame_record, frame, frame_detections in zip(
            records,
            frames,
            detection_result.detections_by_frame,
        ):
            accepted_rows: list[dict[str, object]] = []
            below_60px_count = 0
            rejected_policy_count = 0
            for ordinal, detection in enumerate(frame_detections):
                row = _detection_row(
                    frame_record=frame_record,
                    detection=detection,
                    ordinal=ordinal,
                    model_config_hash=model_config_hash,
                    frame_width=int(frame.shape[1]),
                    frame_height=int(frame.shape[0]),
                )
                if float(row["face_size"]) < 60.0:
                    below_60px_count += 1
                    continue
                if row["detection_status"] != "accepted":
                    rejected_policy_count += 1
                    continue
                accepted_rows.append(row)
            accepted_rows = sorted(
                accepted_rows,
                key=lambda row: (
                    float(row["bbox_x1"]),
                    float(row["bbox_y1"]),
                    float(row["bbox_x2"]),
                    float(row["bbox_y2"]),
                    -float(row["det_score"]),
                ),
            )
            for detection_index, row in enumerate(accepted_rows):
                detection = row.pop("_detection_object")
                row["detection_index"] = detection_index
                crop_path, overlay_path = _write_detection_pngs(
                    context,
                    frame=frame,
                    frame_record=frame_record,
                    detection=detection,
                    detection_id=str(row["detection_id"]),
                )
                row["crop_path"] = crop_path.relative_to(context.workspace_capability.root_path).as_posix()
                row["aligned_face_crop_ref"] = row["crop_path"]
                row["detection_overlay_ref"] = overlay_path.relative_to(context.workspace_capability.root_path).as_posix()
                crop_artifacts.append(("aligned_face_crop", crop_path))
                crop_artifacts.append(("detection_overlay", overlay_path))
                if row["embedding_valid"] and row["embedding"] is not None:
                    embedding_path = context.workspace_capability.write_bytes(
                        f"embeddings/frame_{int(frame_record['frame_index']):06d}/{row['detection_id']}.npy",
                        _numpy_bytes(np.asarray(row["embedding"], dtype=np.float32)),
                    )
                    row["embedding_path"] = embedding_path.relative_to(
                        context.workspace_capability.root_path
                    ).as_posix()
                    crop_artifacts.append(("face_embedding", embedding_path))
                else:
                    row["embedding_path"] = None
                detections.append(row)
            consistent = len(frame_detections) == below_60px_count + rejected_policy_count + len(accepted_rows)
            count_rows.append(
                {
                    "frame_id": int(frame_record["frame_index"]),
                    "raw_detector_count": len(frame_detections),
                    "post_nms_count": len(frame_detections),
                    "below_60px_count": below_60px_count,
                    "policy_rejected_count": rejected_policy_count,
                    "accepted_60px_plus_count": len(accepted_rows),
                    "rows_written": len(accepted_rows),
                    "crops_written": len(accepted_rows),
                    "embeddings_written": sum(1 for row in accepted_rows if row["embedding_valid"]),
                    "parquet_rows_for_frame": len(accepted_rows),
                    "parquet_rows": len(accepted_rows),
                    "consistent": consistent,
                    "error_reason": None if consistent else "COUNT_MISMATCH",
                }
            )
        return {
            "provider": detection_result.provider,
            "device": detection_result.device,
            "precision": detection_result.precision,
            "model_manifest_hash": detection_result.model_manifest_hash,
        }


def _single_stage01_ref(context: WorkerExecutionContext):
    refs = [package for package in context.resolved_input.upstream_packages if package.stage_id == "01_video_index"]
    if len(refs) != 1:
        raise ValueError("DEPENDENCY_NOT_AVAILABLE: 01_video_index")
    return refs[0]


def _sample_frame_records(
    frame_records: list[dict[str, object]],
    *,
    sample_one_per_n_frames: int | None,
    seed: int,
    run_id: str,
    source_checksum: str,
    first_minute_limit_seconds: float | None,
    sampling_timeline_fps: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    duration_limited_records, duration_manifest = _limit_to_first_minute_if_long(
        frame_records,
        first_minute_limit_seconds=first_minute_limit_seconds,
    )
    interval = int(sample_one_per_n_frames or 1)
    if interval <= 1:
        selected = list(duration_limited_records)
        return selected, {
            "schema_name": "stage02_frame_sampling_manifest",
            "schema_version": "1.0.0",
            "policy_name": "all_frames",
            "sample_one_per_n_frames": 1,
            "sampling_timeline_fps": float(sampling_timeline_fps),
            "sampling_seed": seed,
            "source_frame_count": len(frame_records),
            **duration_manifest,
            "sampled_frame_count": len(selected),
            "selected_frame_indices": [int(row["frame_index"]) for row in selected],
        }

    import hashlib

    blocks: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in duration_limited_records:
        blocks[_sampling_block_index(row, interval=interval, timeline_fps=sampling_timeline_fps)].append(row)
    selected: list[dict[str, object]] = []
    choices: list[dict[str, object]] = []
    for block_index in sorted(blocks):
        block = sorted(blocks[block_index], key=lambda row: int(row["frame_index"]))
        payload = f"{run_id}|{source_checksum}|{seed}|{interval}|{block_index}".encode("utf-8")
        choice_index = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % len(block)
        chosen = block[choice_index]
        selected.append(chosen)
        choices.append(
            {
                "block_index": block_index,
                "timeline_start_frame": block_index * interval,
                "timeline_end_frame": block_index * interval + interval - 1,
                "block_start_frame": int(block[0]["frame_index"]),
                "block_end_frame": int(block[-1]["frame_index"]),
                "chosen_frame_index": int(chosen["frame_index"]),
                "choice_index": choice_index,
            }
        )
    return selected, {
        "schema_name": "stage02_frame_sampling_manifest",
        "schema_version": "1.0.0",
        "policy_name": "deterministic_random_one_per_frame_block",
        "sample_one_per_n_frames": interval,
        "sampling_timeline_fps": float(sampling_timeline_fps),
        "sampling_seed": seed,
        "source_frame_count": len(frame_records),
        **duration_manifest,
        "sampled_frame_count": len(selected),
        "skipped_frame_count": len(duration_limited_records) - len(selected),
        "selected_frame_indices": [int(row["frame_index"]) for row in selected],
        "choices": choices,
    }


def _sampling_block_index(row: dict[str, object], *, interval: int, timeline_fps: float) -> int:
    timestamp_seconds = float(row.get("timestamp_seconds") or 0.0)
    timeline_frame_index = int(np.floor(timestamp_seconds * float(timeline_fps)))
    return timeline_frame_index // interval


def _limit_to_first_minute_if_long(
    frame_records: list[dict[str, object]],
    *,
    first_minute_limit_seconds: float | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if first_minute_limit_seconds is None or first_minute_limit_seconds <= 0 or not frame_records:
        return list(frame_records), {
            "duration_limit_policy": "disabled",
            "duration_limit_seconds": None,
            "video_duration_seconds": None,
            "duration_limit_applied": False,
            "eligible_frame_count_after_duration_limit": len(frame_records),
            "skipped_by_duration_limit_count": 0,
        }

    duration_seconds = max(float(row.get("timestamp_seconds") or 0.0) for row in frame_records)
    should_limit = duration_seconds > float(first_minute_limit_seconds)
    if should_limit:
        eligible = [
            row
            for row in frame_records
            if float(row.get("timestamp_seconds") or 0.0) < float(first_minute_limit_seconds)
        ]
    else:
        eligible = list(frame_records)
    return eligible, {
        "duration_limit_policy": "first_minute_only_when_video_exceeds_limit",
        "duration_limit_seconds": float(first_minute_limit_seconds),
        "video_duration_seconds": duration_seconds,
        "duration_limit_applied": should_limit,
        "eligible_frame_count_after_duration_limit": len(eligible),
        "skipped_by_duration_limit_count": len(frame_records) - len(eligible),
    }


def _iter_decoded_frame_records(
    source_video: Path,
    frame_records: list[dict[str, object]],
    *,
    decoder: VideoDecoderAdapter | None = None,
    prefer_random_access: bool = False,
):
    import cv2

    records_by_index = {int(row["frame_index"]): row for row in frame_records}
    wanted = set(records_by_index)
    if not wanted:
        return
    if prefer_random_access:
        active_decoder = decoder or OpenCvVideoDecoderAdapter()
        for frame_index in sorted(wanted):
            record = records_by_index[frame_index]
            if record.get("decode_status") != "decoded":
                yield record, None
                continue
            try:
                yield record, _decode_frame_with_ffmpeg_pipe(source_video, record)
            except Exception:
                try:
                    yield record, active_decoder.decode_frame(source_video, frame_index)
                except Exception:
                    yield record, None
        return
    max_index = max(wanted)
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {source_video}")
    try:
        index = 0
        while index <= max_index:
            ok, frame = cap.read()
            record = records_by_index.get(index)
            if record is not None and record.get("decode_status") != "decoded":
                yield record, None
            if not ok:
                if record is not None and record.get("decode_status") == "decoded":
                    yield record, None
                break
            if record is not None and record.get("decode_status") == "decoded":
                yield record, frame
            index += 1
        for missing in sorted(wanted - set(range(index))):
            yield records_by_index[missing], None
    finally:
        cap.release()


def _decode_frame_with_ffmpeg_pipe(source_video: Path, frame_record: dict[str, object]):
    timestamp_seconds = float(frame_record.get("timestamp_seconds") or 0.0)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "1",
        "-ss",
        f"{timestamp_seconds:.6f}",
        "-i",
        str(source_video),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        raise RuntimeError(
            f"FFMPEG_FRAME_DECODE_FAILED frame={frame_record.get('frame_index')} "
            f"stderr={completed.stderr.decode('utf-8', errors='replace')[:500]}"
        )
    encoded = np.frombuffer(completed.stdout, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"FFMPEG_FRAME_IMAGE_DECODE_FAILED frame={frame_record.get('frame_index')}")
    return frame


def _detection_row(
    *,
    frame_record: dict[str, object],
    detection,
    ordinal: int,
    model_config_hash: str,
    frame_width: int,
    frame_height: int,
) -> dict[str, object]:
    clipped_bbox = _clamped_bbox(detection.bbox_xyxy, width=frame_width, height=frame_height)
    normalized_bbox = tuple(round(float(value), 3) for value in clipped_bbox)
    face_width = float(clipped_bbox[2] - clipped_bbox[0])
    face_height = float(clipped_bbox[3] - clipped_bbox[1])
    face_size = min(face_width, face_height)
    eligible_60_plus = face_size >= 60.0
    detection_status = "accepted" if detection.detection_valid and eligible_60_plus else "rejected"
    exclusion_reason = None
    if not eligible_60_plus:
        exclusion_reason = "FACE_BELOW_MINIMUM_SIZE_60PX"
    elif not detection.detection_valid:
        exclusion_reason = "DETECTION_POLICY_REJECTED"
    detection_id = canonical_hash(
        {
            "frame_checksum": frame_record.get("frame_checksum"),
            "frame_index": int(frame_record["frame_index"]),
            "timestamp_seconds": round(float(frame_record["timestamp_seconds"]), 6),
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
        "bbox_xyxy": [float(value) for value in clipped_bbox],
        "bbox_x1": float(clipped_bbox[0]),
        "bbox_y1": float(clipped_bbox[1]),
        "bbox_x2": float(clipped_bbox[2]),
        "bbox_y2": float(clipped_bbox[3]),
        "landmarks_5_xy": [list(point) for point in detection.landmarks_5_xy],
        "detection_score": detection.detection_score,
        "det_score": detection.detection_score,
        "detection_valid": detection.detection_valid,
        "landmarks_valid": detection.landmarks_valid,
        "landmark_valid": detection.landmarks_valid,
        "face_width_pixels": detection.face_width_pixels,
        "face_height_pixels": detection.face_height_pixels,
        "face_width": face_width,
        "face_height": face_height,
        "face_size": face_size,
        "embedding_valid": detection.embedding_valid,
        "embedding_quality_reason": detection.embedding_quality_reason,
        "embedding": list(detection.embedding) if detection.embedding is not None else None,
        "eligible_face_size_60_plus": eligible_60_plus,
        "detection_status": detection_status,
        "exclusion_reason": exclusion_reason,
        "detector_config_id": model_config_hash,
        "bbox_truncated": False,
        "production_eligible": detection_status == "accepted",
        "_detection_object": detection,
    }


def _write_detection_artifacts(
    context: WorkerExecutionContext,
    detections: list[dict[str, object]],
    unavailable: list[dict[str, object]],
    count_rows: list[dict[str, object]],
    detection_result: dict[str, object],
    *,
    adapter: FaceDetectionAdapter,
    extra_artifacts: list[tuple[str, Path]] | None = None,
    sampling_manifest: dict[str, object] | None = None,
) -> tuple[tuple[str, Path], ...]:
    cap = context.workspace_capability
    detection_lines = "\n".join(json.dumps(row, sort_keys=True) for row in detections)
    if detection_lines:
        detection_lines += "\n"
    detections_path = cap.write_text("detections/detections.jsonl", detection_lines)
    detections_parquet_path = cap.write_bytes(
        "detections/detections.parquet",
        _parquet_bytes(detections),
    )
    count_consistency_path = cap.write_bytes(
        "metrics/stage02_count_consistency.parquet",
        _parquet_bytes(count_rows),
    )
    sampling_path = cap.write_text(
        "manifests/stage02_frame_sampling_manifest.json",
        json.dumps(sampling_manifest or {}, sort_keys=True),
    )
    embedding_lines = "\n".join(
        json.dumps(
            {
                "detection_id": row["detection_id"],
                "embedding_valid": row["embedding_valid"],
                "embedding_quality_reason": row["embedding_quality_reason"],
                "embedding_path": row.get("embedding_path"),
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
                "production_eligible_detections": sum(
                    1 for row in detections if row["eligible_face_size_60_plus"]
                ),
                "below_60px_rejected_count": sum(int(row.get("below_60px_count", 0)) for row in count_rows),
                "policy_rejected_count": sum(int(row.get("policy_rejected_count", 0)) for row in count_rows),
                "unavailable_frames": unavailable,
                "sampling_policy": sampling_manifest or {},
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
                    "provider": detection_result["provider"],
                    "device": detection_result["device"],
                    "precision": detection_result["precision"],
                    "model_manifest_hash": detection_result["model_manifest_hash"],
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
                "source_frame_count": (sampling_manifest or {}).get("source_frame_count"),
                "duration_limit_policy": (sampling_manifest or {}).get("duration_limit_policy"),
                "duration_limit_seconds": (sampling_manifest or {}).get("duration_limit_seconds"),
                "duration_limit_applied": (sampling_manifest or {}).get("duration_limit_applied"),
                "eligible_frame_count_after_duration_limit": (sampling_manifest or {}).get(
                    "eligible_frame_count_after_duration_limit"
                ),
                "skipped_by_duration_limit_count": (sampling_manifest or {}).get(
                    "skipped_by_duration_limit_count", 0
                ),
                "sampling_policy": (sampling_manifest or {}).get("policy_name"),
                "sampling_timeline_fps": (sampling_manifest or {}).get("sampling_timeline_fps"),
                "sampling_interval_frames": (sampling_manifest or {}).get("sample_one_per_n_frames"),
                "sampled_frame_count": (sampling_manifest or {}).get("sampled_frame_count"),
                "skipped_by_sampling_count": (sampling_manifest or {}).get("skipped_frame_count", 0),
                "detection_count": len(detections),
                "production_eligible_detection_count": len(detections),
                "below_60px_rejected_count": sum(int(row.get("below_60px_count", 0)) for row in count_rows),
                "policy_rejected_count": sum(int(row.get("policy_rejected_count", 0)) for row in count_rows),
                "multi_detection_frame_count": sum(
                    1 for row in count_rows if int(row["rows_written"]) > 1
                ),
                "unavailable_frame_count": len(unavailable),
            },
            sort_keys=True,
        ),
    )
    report_paths = _write_detection_reports(cap, detections, count_rows)
    return (
        ("detection_rows", detections_path),
        ("detection_rows", detections_parquet_path),
        ("embedding_validity_manifest", embedding_path),
        ("frame_detection_manifest", manifest_path),
        ("model_provenance", provenance_path),
        ("detection_metrics", count_consistency_path),
        ("detection_metrics", sampling_path),
        ("detection_package", summary_path),
    ) + tuple(report_paths) + tuple(extra_artifacts or ())


def _numpy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _write_detection_pngs(
    context: WorkerExecutionContext,
    *,
    frame,
    frame_record: dict[str, object],
    detection,
    detection_id: str,
) -> tuple[Path, Path]:
    x1, y1, x2, y2 = _clamped_bbox(detection.bbox_xyxy, width=int(frame.shape[1]), height=int(frame.shape[0]))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("CONTRACT_DETECTION_CROP_EMPTY")
    frame_index = int(frame_record["frame_index"])
    safe_detection = detection_id.replace(":", "_")
    crop_path = context.workspace_capability.write_bytes(
        f"outputs/face_crops_raw/frame_{frame_index:06d}/detection_{safe_detection}.png",
        _png(crop),
    )
    max_overlay_width = 640
    overlay_scale = min(1.0, max_overlay_width / max(int(frame.shape[1]), 1))
    overlay = cv2.resize(
        frame,
        (max(1, int(frame.shape[1] * overlay_scale)), max(1, int(frame.shape[0] * overlay_scale))),
        interpolation=cv2.INTER_AREA,
    )
    ox1, oy1, ox2, oy2 = (int(round(value * overlay_scale)) for value in (x1, y1, x2, y2))
    cv2.rectangle(overlay, (ox1, oy1), (ox2, oy2), (0, 255, 0), 2)
    overlay_path = context.workspace_capability.write_bytes(
        f"overlays/frame_{frame_index:06d}_{safe_detection}.png",
        _png(overlay),
    )
    context.workspace_capability.write_bytes(
        f"aligned_faces/frame_{frame_index:06d}_{safe_detection}.png",
        _png(crop),
    )
    return crop_path, overlay_path


def _clamped_bbox(bbox_xyxy, *, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(float(value))) for value in bbox_xyxy)
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def _png(image) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("SYSTEM_DETECTION_CROP_WRITE_FAILED")
    return encoded.tobytes()


def _parquet_bytes(rows: list[dict[str, object]]) -> bytes:
    from io import BytesIO

    import pandas as pd

    normalized = [{key: _cell(value) for key, value in row.items()} for row in rows]
    buffer = BytesIO()
    pd.DataFrame(normalized).to_parquet(buffer, index=False, engine="fastparquet")
    return buffer.getvalue()


def _cell(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.dumps(value, sort_keys=True)


def _write_detection_reports(cap, detections: list[dict[str, object]], count_rows: list[dict[str, object]]) -> tuple[tuple[str, Path], ...]:
    timeline_path = cap.write_bytes("previews/detection_count_timeline.png", _timeline_png(count_rows))
    contact_path = cap.write_bytes("previews/stage02_detection_contact_sheet.png", _contact_sheet(cap.root_path, detections))
    multi_path = cap.write_bytes("previews/multi_face_frame_examples.png", _multi_face_sheet(cap.root_path, detections, count_rows))
    bucket_path = cap.write_bytes("previews/face_size_bucket_gallery.png", _bucket_sheet(cap.root_path, detections))
    gallery_path = cap.write_text("reports/stage02_all_detections_gallery.html", _gallery_html(detections, "Stage 02 All Detections"))
    multi_html_path = cap.write_text("reports/stage02_multi_face_frames.html", _gallery_html([row for row in detections if _frame_count(row, count_rows) > 1], "Stage 02 Multi-Face Frames"))
    audit_path = cap.write_text(
        "reports/stage02_detection_audit.html",
        _audit_html(detections, count_rows),
    )
    return (
        ("detection_metrics", timeline_path),
        ("detection_metrics", contact_path),
        ("detection_metrics", multi_path),
        ("detection_metrics", bucket_path),
        ("detection_metrics", gallery_path),
        ("detection_metrics", multi_html_path),
        ("detection_metrics", audit_path),
    )


def _frame_count(row: dict[str, object], count_rows: list[dict[str, object]]) -> int:
    frame = int(row["frame_index"])
    for item in count_rows:
        if int(item["frame_id"]) == frame:
            return int(item["rows_written"])
    return 0


def _timeline_png(count_rows: list[dict[str, object]]) -> bytes:
    width = 1200
    height = 360
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    if count_rows:
        max_count = max(max(int(row["rows_written"]), 1) for row in count_rows)
        for idx, row in enumerate(count_rows):
            x = int(60 + (width - 100) * idx / max(len(count_rows) - 1, 1))
            bar = int((height - 90) * int(row["rows_written"]) / max_count)
            cv2.line(canvas, (x, height - 45), (x, height - 45 - bar), (25, 115, 210), 2)
    cv2.putText(canvas, "Stage 02 detection count per frame", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return _png(canvas)


def _contact_sheet(root: Path, detections: list[dict[str, object]], *, limit: int = 48) -> bytes:
    return _sheet(root, detections[:limit], title="Stage 02 detections")


def _multi_face_sheet(root: Path, detections: list[dict[str, object]], count_rows: list[dict[str, object]]) -> bytes:
    multi_frames = {int(row["frame_id"]) for row in count_rows if int(row["rows_written"]) > 1}
    rows = [row for row in detections if int(row["frame_index"]) in multi_frames]
    return _sheet(root, rows[:48], title="Multi-face frame examples")


def _bucket_sheet(root: Path, detections: list[dict[str, object]]) -> bytes:
    rows = sorted(detections, key=lambda row: float(row["face_width"]), reverse=True)
    return _sheet(root, rows[:48], title="Face size buckets")


def _sheet(root: Path, detections: list[dict[str, object]], *, title: str) -> bytes:
    cell_w, cell_h = 160, 190
    cols = 6
    rows = max(1, int(np.ceil(max(len(detections), 1) / cols)))
    canvas = np.full((rows * cell_h + 48, cols * cell_w, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
    for idx, row in enumerate(detections):
        crop_ref = row.get("aligned_face_crop_ref") or row.get("crop_path")
        if not crop_ref:
            continue
        image = cv2.imread(str(root / str(crop_ref)), cv2.IMREAD_COLOR)
        if image is None:
            continue
        y0 = 48 + (idx // cols) * cell_h
        x0 = (idx % cols) * cell_w
        h, w = image.shape[:2]
        scale = min((cell_w - 18) / max(w, 1), 128 / max(h, 1))
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        cv2.putText(canvas, f"f{row['frame_index']} {row['detection_id'][-5:]}", (x0 + 4, y0 + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1)
        cv2.putText(canvas, f"{float(row['face_width']):.0f}px {row['detection_status']}", (x0 + 4, y0 + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
    return _png(canvas)


def _gallery_html(detections: list[dict[str, object]], title: str) -> str:
    cards = []
    for row in detections:
        crop = row.get("aligned_face_crop_ref", "")
        overlay = row.get("detection_overlay_ref", "")
        cards.append(
            f"<article><img src='../{crop}'><img src='../{overlay}'><p>{row['frame_index']} / {row['detection_id']}<br>"
            f"score={float(row['detection_score']):.3f}, size={float(row['face_width']):.1f}x{float(row['face_height']):.1f}<br>"
            f"{row['detection_status']} {row.get('exclusion_reason') or ''}</p></article>"
        )
    return (
        "<!doctype html><meta charset='utf-8'><style>"
        "body{font-family:Arial,sans-serif;background:#111;color:#eee} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}"
        "article{background:#1b1b1b;padding:8px;border:1px solid #333} img{max-width:120px;max-height:120px;margin:3px}"
        "</style>"
        f"<h1>{title}</h1><p>detection_count={len(detections)}</p><div class='grid'>{''.join(cards)}</div>"
    )


def _audit_html(detections: list[dict[str, object]], count_rows: list[dict[str, object]]) -> str:
    buckets = Counter(
        "60_plus" if float(row["face_width"]) >= 60 else "32_59" if float(row["face_width"]) >= 32 else "lt32"
        for row in detections
    )
    inconsistent = [row for row in count_rows if not row["consistent"]]
    return (
        "<!doctype html><meta charset='utf-8'><style>body{font-family:Arial,sans-serif}</style>"
        "<h1>Stage 02 Detection Audit</h1>"
        f"<p>detections={len(detections)}</p>"
        f"<p>face_size_buckets={dict(buckets)}</p>"
        f"<p>multi_detection_frames={sum(1 for row in count_rows if int(row['rows_written']) > 1)}</p>"
        f"<p>inconsistent_frames={len(inconsistent)}</p>"
    )


def _media_type(path: Path) -> str:
    if path.suffix == ".jsonl":
        return "application/x-jsonlines"
    if path.suffix == ".png":
        return "image/png"
    return "application/json"

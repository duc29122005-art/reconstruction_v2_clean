from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from classroom_face_pipeline.modular.adapters.model_resources import InsightFaceResourceManifest
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class FaceDetection:
    bbox_xyxy: tuple[float, float, float, float]
    landmarks_5_xy: tuple[tuple[float, float], ...]
    detection_score: float
    embedding: tuple[float, ...] | None
    embedding_valid: bool
    embedding_quality_reason: str | None
    face_width_pixels: float
    face_height_pixels: float
    detection_valid: bool = True
    landmarks_valid: bool = True


@dataclass(frozen=True)
class DetectionBatchResult:
    detections_by_frame: tuple[tuple[FaceDetection, ...], ...]
    provider: str
    device: str
    precision: str
    model_manifest_hash: str


class FaceDetectionAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    resource_manifest: InsightFaceResourceManifest

    def detect_batch(
        self,
        frames: Sequence[object],
        *,
        device_context: DeviceContext,
    ) -> DetectionBatchResult: ...


class DetectionAdapterOutputError(ValueError):
    pass


def validate_detection_batch(
    result: DetectionBatchResult,
    *,
    resource_manifest: InsightFaceResourceManifest,
    frame_shapes: Sequence[tuple[int, int]],
) -> None:
    if result.model_manifest_hash != resource_manifest.manifest_hash:
        raise DetectionAdapterOutputError("MODEL_RESOURCE_MANIFEST_HASH_MISMATCH")
    if len(result.detections_by_frame) != len(frame_shapes):
        raise DetectionAdapterOutputError("MODEL_OUTPUT_SEQUENCE_LENGTH_MISMATCH")
    for frame_detections, (height, width) in zip(result.detections_by_frame, frame_shapes):
        for detection in frame_detections:
            _validate_detection(
                detection,
                width=width,
                height=height,
                embedding_dimension=resource_manifest.embedding_dimension,
            )


def _validate_detection(
    detection: FaceDetection,
    *,
    width: int,
    height: int,
    embedding_dimension: int,
) -> None:
    values = (*detection.bbox_xyxy, detection.detection_score)
    if any(not math.isfinite(value) for value in values):
        raise DetectionAdapterOutputError("MODEL_OUTPUT_NON_FINITE")
    x1, y1, x2, y2 = detection.bbox_xyxy
    if x2 <= x1 or y2 <= y1:
        raise DetectionAdapterOutputError("MODEL_OUTPUT_INVALID_BBOX")
    tolerance = 2.0
    if x1 < -tolerance or y1 < -tolerance or x2 > width + tolerance or y2 > height + tolerance:
        raise DetectionAdapterOutputError("MODEL_OUTPUT_BBOX_OUT_OF_BOUNDS")
    if not 0.0 <= detection.detection_score <= 1.0:
        raise DetectionAdapterOutputError("MODEL_OUTPUT_SCORE_OUT_OF_RANGE")
    if len(detection.landmarks_5_xy) != 5:
        raise DetectionAdapterOutputError("MODEL_OUTPUT_LANDMARK_SHAPE_INVALID")
    for x, y in detection.landmarks_5_xy:
        if not math.isfinite(x) or not math.isfinite(y):
            raise DetectionAdapterOutputError("MODEL_OUTPUT_NON_FINITE")
        if x < -tolerance or y < -tolerance or x > width + tolerance or y > height + tolerance:
            raise DetectionAdapterOutputError("MODEL_OUTPUT_LANDMARK_OUT_OF_BOUNDS")
    if detection.embedding_valid and detection.embedding is None:
        raise DetectionAdapterOutputError("MODEL_OUTPUT_EMBEDDING_MISSING")
    if detection.embedding is not None:
        if len(detection.embedding) != embedding_dimension:
            raise DetectionAdapterOutputError("MODEL_OUTPUT_EMBEDDING_DIMENSION_MISMATCH")
        if any(not math.isfinite(value) for value in detection.embedding):
            raise DetectionAdapterOutputError("MODEL_OUTPUT_NON_FINITE")


class InsightFaceAdapter:
    adapter_name = "insightface_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, resource_manifest: InsightFaceResourceManifest) -> None:
        self.resource_manifest = resource_manifest
        try:
            import insightface  # noqa: F401
        except Exception as exc:
            raise RuntimeError("MODEL_ADAPTER_NOT_INSTALLED") from exc

    def detect_batch(
        self,
        frames: Sequence[object],
        *,
        device_context: DeviceContext,
    ) -> DetectionBatchResult:
        raise NotImplementedError("GPU acceptance implementation is configured outside default tests")


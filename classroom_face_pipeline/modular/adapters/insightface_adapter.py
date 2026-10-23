from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, Sequence

from classroom_face_pipeline.modular.adapters.model_resources import InsightFaceResourceManifest
from classroom_face_pipeline.modular.policies import DetectionQualityPolicy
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

    def __init__(
        self,
        resource_manifest: InsightFaceResourceManifest,
        *,
        app: object | None = None,
        providers: Sequence[str] | None = None,
        det_size: tuple[int, int] | None = None,
        policy: DetectionQualityPolicy | None = None,
        allowed_modules: Sequence[str] | None = None,
    ) -> None:
        self.resource_manifest = resource_manifest
        self._app = app
        self._providers = tuple(providers) if providers is not None else None
        self._det_size = det_size or resource_manifest.detector_input_size
        self._policy = policy or DetectionQualityPolicy()
        self._allowed_modules = (
            tuple(allowed_modules)
            if allowed_modules is not None
            else ("detection", "recognition")
        )

    def detect_batch(
        self,
        frames: Sequence[object],
        *,
        device_context: DeviceContext,
    ) -> DetectionBatchResult:
        app = self._ensure_app(device_context)
        detections_by_frame: list[tuple[FaceDetection, ...]] = []
        for frame in frames:
            raw_faces = app.get(frame)
            detections_by_frame.append(tuple(self._convert_face(face) for face in raw_faces))
        return DetectionBatchResult(
            detections_by_frame=tuple(detections_by_frame),
            provider=",".join(self._providers_for(device_context)),
            device=device_context.device,
            precision=device_context.precision,
            model_manifest_hash=self.resource_manifest.manifest_hash,
        )

    def _ensure_app(self, device_context: DeviceContext):
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:
            raise RuntimeError("MODEL_ADAPTER_NOT_INSTALLED: insightface") from exc
        try:
            if self._allowed_modules == ("detection",):
                app = _ScrfdOnlyApp(
                    model_pack=self.resource_manifest.model_pack,
                    providers=list(self._providers_for(device_context)),
                    det_size=self._det_size,
                    ctx_id=self._ctx_id(device_context),
                )
            else:
                app = FaceAnalysis(
                    name=self.resource_manifest.model_pack,
                    providers=list(self._providers_for(device_context)),
                    allowed_modules=list(self._allowed_modules),
                )
            app.prepare(ctx_id=self._ctx_id(device_context), det_size=self._det_size)
        except Exception as exc:
            raise RuntimeError("MODEL_CHECKPOINT_LOAD_FAILED: insightface") from exc
        self._app = app
        return app

    def _providers_for(self, device_context: DeviceContext) -> tuple[str, ...]:
        if self._providers is not None:
            return self._providers
        if device_context.device.lower().startswith("cuda"):
            return ("CUDAExecutionProvider", "CPUExecutionProvider")
        return ("CPUExecutionProvider",)

    def _ctx_id(self, device_context: DeviceContext) -> int:
        return 0 if device_context.device.lower().startswith("cuda") else -1

    def _convert_face(self, face: object) -> FaceDetection:
        bbox = tuple(float(value) for value in getattr(face, "bbox"))
        x1, y1, x2, y2 = bbox
        width = float(x2 - x1)
        height = float(y2 - y1)
        score = float(getattr(face, "det_score", getattr(face, "detection_score", 0.0)))
        landmarks = _landmarks_5(face, bbox)
        embedding_values = getattr(face, "normed_embedding", None)
        if embedding_values is None:
            embedding_values = getattr(face, "embedding", None)
        embedding = _normalized_embedding(embedding_values)
        embedding_valid = self._policy.embedding_valid(width=width, height=height, score=score) and embedding is not None
        embedding_reason = self._policy.embedding_reason(width=width, height=height, score=score)
        if embedding_reason is None and embedding is None:
            embedding_reason = "MODEL_EMBEDDING_UNAVAILABLE"
        return FaceDetection(
            bbox_xyxy=bbox,
            landmarks_5_xy=landmarks,
            detection_score=score,
            embedding=embedding,
            embedding_valid=embedding_valid,
            embedding_quality_reason=embedding_reason,
            face_width_pixels=width,
            face_height_pixels=height,
            detection_valid=self._policy.detection_valid(width=width, height=height, score=score),
            landmarks_valid=True,
        )


def _normalized_embedding(values: object | None) -> tuple[float, ...] | None:
    if values is None:
        return None
    embedding = tuple(float(value) for value in values)
    if not embedding or any(not math.isfinite(value) for value in embedding):
        return None
    norm = math.sqrt(sum(value * value for value in embedding))
    if norm <= 1e-12:
        return None
    return tuple(value / norm for value in embedding)


def _landmarks_5(face: object, bbox: tuple[float, float, float, float]) -> tuple[tuple[float, float], ...]:
    values = getattr(face, "kps", None)
    if values is not None and len(values) == 5:
        return tuple((float(point[0]), float(point[1])) for point in values)
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    return (
        (x1 + 0.32 * width, y1 + 0.38 * height),
        (x1 + 0.68 * width, y1 + 0.38 * height),
        (x1 + 0.50 * width, y1 + 0.55 * height),
        (x1 + 0.38 * width, y1 + 0.75 * height),
        (x1 + 0.62 * width, y1 + 0.75 * height),
    )


class _ScrfdOnlyApp:
    def __init__(self, *, model_pack: str, providers: list[str], det_size: tuple[int, int], ctx_id: int) -> None:
        self.model_pack = model_pack
        self.providers = providers
        self.det_size = det_size
        self.ctx_id = ctx_id
        self.model = None

    def prepare(self, *, ctx_id: int, det_size: tuple[int, int]) -> None:
        from insightface.model_zoo import model_zoo

        model_path = Path.home() / ".insightface" / "models" / self.model_pack / "det_10g.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model = model_zoo.get_model(str(model_path), providers=self.providers)
        model.prepare(ctx_id=ctx_id, input_size=det_size)
        self.model = model

    def get(self, image):
        if self.model is None:
            raise RuntimeError("SCRFD detector not prepared")
        bboxes, kpss = self.model.detect(image, max_num=0, metric="default")
        faces = []
        for index, bbox in enumerate(bboxes):
            kps = None if kpss is None else kpss[index]
            faces.append(
                SimpleNamespace(
                    bbox=bbox[:4],
                    det_score=float(bbox[4]) if len(bbox) > 4 else 0.0,
                    kps=kps,
                    normed_embedding=None,
                    embedding=None,
                )
            )
        return faces


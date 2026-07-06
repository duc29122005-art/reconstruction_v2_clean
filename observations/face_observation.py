"""
Face observation records for eKYC-style multi-observation reconstruction.

A reconstruction unit should be an identity with many observations, not an
individual frame. This module stores the per-frame evidence needed by tracking,
coverage-aware selection, texture fusion, and future geometry fusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class FaceObservation:
    """
    One detected face observation in one video frame.

    Attributes:
        observation_id: Stable local identifier for this observation.
        frame_idx: Source frame index.
        timestamp_ms: Frame timestamp in milliseconds.
        source: Source video/camera identifier.
        bbox: Face bbox in source-frame coordinates, ``[x1, y1, x2, y2]``.
        det_score: Detector confidence score.
        crop_bgr: Optional projective face crop, useful for geometry.
        aligned_bgr: Optional aligned face crop, useful for texture/landmarks.
        transform: Optional affine transform from source frame to aligned crop.
        landmarks_2d: Optional dense landmarks in aligned or source coordinates.
        keypoints_5: Optional five-point keypoints.
        embedding: Optional face-recognition embedding.
        yaw, pitch, roll: Head pose in degrees.
        sharpness: Blur/sharpness proxy, higher is better.
        quality_score: Combined quality score, higher is better.
        passed_quality: Whether this observation passed current quality gates.
        reject_reason: Reason for rejection when ``passed_quality`` is false.
        region_id: Optional fixed-camera region identifier.
        identity_id: Assigned identity, if known.
        occlusion_score: Approximate occlusion in ``[0, 1]``; lower is better.
        landmark_stability: Landmark confidence/stability in ``[0, 1]``.
        illumination_score: Illumination quality in ``[0, 1]``.
        provenance: Additional audit metadata.
    """

    observation_id: str
    frame_idx: int
    timestamp_ms: float
    source: str
    bbox: np.ndarray
    det_score: float
    crop_bgr: Optional[np.ndarray] = field(default=None, repr=False)
    aligned_bgr: Optional[np.ndarray] = field(default=None, repr=False)
    transform: Optional[np.ndarray] = field(default=None, repr=False)
    landmarks_2d: Optional[np.ndarray] = field(default=None, repr=False)
    keypoints_5: Optional[np.ndarray] = field(default=None, repr=False)
    embedding: Optional[np.ndarray] = field(default=None, repr=False)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    sharpness: float = 0.0
    quality_score: float = 0.0
    passed_quality: bool = True
    reject_reason: str = ""
    region_id: str = ""
    identity_id: Optional[str] = None
    occlusion_score: float = 0.0
    landmark_stability: float = 1.0
    illumination_score: float = 1.0
    provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize scalar and array fields into predictable forms."""
        if not self.observation_id:
            self.observation_id = f"{self.source}:{int(self.frame_idx)}"
        self.bbox = self._as_vector(self.bbox, 4, "bbox")
        self.det_score = float(np.clip(self.det_score, 0.0, 1.0))
        self.timestamp_ms = float(self.timestamp_ms)
        self.yaw = float(self.yaw)
        self.pitch = float(self.pitch)
        self.roll = float(self.roll)
        self.sharpness = max(0.0, float(self.sharpness))
        if self.quality_score <= 0.0:
            self.quality_score = self.default_quality_score()
        else:
            self.quality_score = float(self.quality_score)
        self.occlusion_score = float(np.clip(self.occlusion_score, 0.0, 1.0))
        self.landmark_stability = float(np.clip(self.landmark_stability, 0.0, 1.0))
        self.illumination_score = float(np.clip(self.illumination_score, 0.0, 1.0))
        if self.embedding is not None:
            self.embedding = self._normalize_embedding(self.embedding)

    @property
    def width(self) -> float:
        """Face bbox width in pixels."""
        return float(max(0.0, self.bbox[2] - self.bbox[0]))

    @property
    def height(self) -> float:
        """Face bbox height in pixels."""
        return float(max(0.0, self.bbox[3] - self.bbox[1]))

    @property
    def face_size(self) -> float:
        """Minimum face side length in pixels."""
        return float(min(self.width, self.height))

    @property
    def area(self) -> float:
        """Face bbox area in pixels."""
        return float(self.width * self.height)

    @property
    def center(self) -> Tuple[float, float]:
        """Face bbox center in source-frame coordinates."""
        return (
            float((self.bbox[0] + self.bbox[2]) * 0.5),
            float((self.bbox[1] + self.bbox[3]) * 0.5),
        )

    @property
    def pose(self) -> Tuple[float, float, float]:
        """Return ``(pitch, yaw, roll)`` in degrees."""
        return self.pitch, self.yaw, self.roll

    @property
    def has_embedding(self) -> bool:
        """Whether this observation has a usable embedding."""
        return self.embedding is not None and self.embedding.size > 0

    def default_quality_score(self) -> float:
        """
        Compute a conservative quality score for tiny-face observations.

        The score intentionally does not require a large face. A 60 px face can
        still contribute if it is sharp, visible, and stable.
        """
        size_score = float(np.clip(self.face_size / 120.0, 0.0, 1.0))
        sharpness_score = float(np.clip(np.log1p(self.sharpness) / np.log1p(120.0), 0.0, 1.0))
        visibility_score = 1.0 - float(np.clip(self.occlusion_score, 0.0, 1.0))
        return float(
            0.30 * self.det_score
            + 0.25 * sharpness_score
            + 0.20 * size_score
            + 0.15 * self.landmark_stability
            + 0.10 * visibility_score
        )

    def to_metadata(self) -> Dict[str, Any]:
        """Return a JSON-friendly metadata summary without image arrays."""
        return {
            "observation_id": self.observation_id,
            "identity_id": self.identity_id,
            "frame_idx": self.frame_idx,
            "timestamp_ms": self.timestamp_ms,
            "source": self.source,
            "bbox": self.bbox.tolist(),
            "det_score": self.det_score,
            "face_size": self.face_size,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "sharpness": self.sharpness,
            "quality_score": self.quality_score,
            "passed_quality": self.passed_quality,
            "reject_reason": self.reject_reason,
            "region_id": self.region_id,
            "occlusion_score": self.occlusion_score,
            "landmark_stability": self.landmark_stability,
            "illumination_score": self.illumination_score,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_detection(
        cls,
        observation_id: str,
        frame_idx: int,
        timestamp_ms: float,
        source: str,
        detection: Any,
        aligned_bgr: Optional[np.ndarray] = None,
        crop_bgr: Optional[np.ndarray] = None,
        transform: Optional[np.ndarray] = None,
        sharpness: float = 0.0,
        quality_score: float = 0.0,
        passed_quality: bool = True,
        reject_reason: str = "",
        region_id: str = "",
    ) -> "FaceObservation":
        """Build an observation from a ``face_analysis.detector.FaceDetection``."""
        return cls(
            observation_id=observation_id,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            source=source,
            bbox=np.asarray(detection.bbox, dtype=np.float32),
            det_score=float(detection.det_score),
            crop_bgr=crop_bgr,
            aligned_bgr=aligned_bgr,
            transform=transform,
            landmarks_2d=getattr(detection, "landmarks", None),
            keypoints_5=getattr(detection, "kps", None),
            embedding=getattr(detection, "embedding", None),
            yaw=float(getattr(detection, "yaw", 0.0)),
            pitch=float(getattr(detection, "pitch", 0.0)),
            roll=float(getattr(detection, "roll", 0.0)),
            sharpness=sharpness,
            quality_score=quality_score,
            passed_quality=passed_quality,
            reject_reason=reject_reason,
            region_id=region_id,
        )

    @staticmethod
    def _as_vector(value: np.ndarray, length: int, name: str) -> np.ndarray:
        """Convert a value into a finite float32 vector of fixed length."""
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.size != length:
            raise ValueError(f"{name} must have {length} values, got shape {arr.shape}.")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values.")
        return arr

    @staticmethod
    def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        """Return an L2-normalized float32 embedding."""
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8:
            return emb
        return emb / norm


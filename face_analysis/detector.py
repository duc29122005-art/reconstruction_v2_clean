"""
FaceDetector — detect faces in images using InsightFace.

Wraps insightface.app.FaceAnalysis to provide:
- Face detection (bounding boxes + detection score)
- 5-point keypoints
- 106-point 2D landmarks
- Head-pose estimation (pitch, yaw, roll)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger
from utils.geometry import compute_head_pose_from_landmarks

log = get_logger(__name__)


@dataclass
class FaceDetection:
    """
    Result of detecting one face in an image.

    Attributes:
        bbox:        Bounding box [x1, y1, x2, y2] in pixel coordinates.
        det_score:   Detection confidence score in [0, 1].
        kps:         5-point keypoints (N, 2) — InsightFace standard order:
                     left_eye, right_eye, nose, left_mouth, right_mouth.
        landmarks:   Optional 106-point landmark array (106, 2).
        embedding:   Optional 512-d face recognition embedding.
        pitch:       Head pitch in degrees.
        yaw:         Head yaw in degrees.
        roll:        Head roll in degrees.
        age:         Estimated age (if available, else -1).
        gender:      Estimated gender (if available, else "").
    """

    bbox: np.ndarray                   # (4,) float32
    det_score: float
    kps: Optional[np.ndarray] = None   # (5, 2)
    landmarks: Optional[np.ndarray] = None  # (106, 2)
    embedding: Optional[np.ndarray] = None  # (512,)
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    age: int = -1
    gender: str = ""

    @property
    def bbox_int(self) -> Tuple[int, int, int, int]:
        """Return bounding box as integer (x1, y1, x2, y2)."""
        x1, y1, x2, y2 = self.bbox[:4]
        return int(x1), int(y1), int(x2), int(y2)

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return (
            float((self.bbox[0] + self.bbox[2]) / 2),
            float((self.bbox[1] + self.bbox[3]) / 2),
        )


class FaceDetector:
    """
    Detect faces in images using InsightFace FaceAnalysis.

    Provides detection, 5-point / 106-point landmarks, and optionally
    face recognition embeddings.  The underlying InsightFace model pack
    is loaded lazily on the first call to :meth:`detect`.

    Args:
        model_name:          InsightFace model pack name (e.g. "buffalo_l").
        det_size:            Detector input resolution (width, height).
        min_det_score:       Minimum detection confidence.
        min_face_size:       Minimum face bounding-box side length in pixels.
        use_gpu:             Whether to use GPU (ctx_id=0) or CPU (ctx_id=-1).
        compute_embeddings:  Whether to compute recognition embeddings.

    Example::

        detector = FaceDetector(model_name="buffalo_l", use_gpu=True)
        faces = detector.detect(frame)
        for face in faces:
            print(face.yaw, face.det_score)
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        det_size: Tuple[int, int] = (640, 640),
        min_det_score: float = 0.5,
        min_face_size: int = 60,
        use_gpu: bool = True,
        compute_embeddings: bool = True,
    ) -> None:
        self._model_name = model_name
        self._det_size = det_size
        self._min_det_score = min_det_score
        self._min_face_size = min_face_size
        self._use_gpu = use_gpu
        self._compute_embeddings = compute_embeddings
        self._app = None  # Lazy initialization

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        image: np.ndarray,
        max_faces: int = 10,
    ) -> List[FaceDetection]:
        """
        Detect all faces in *image*.

        Args:
            image:      BGR image (H, W, 3) uint8.
            max_faces:  Maximum number of faces to return.

        Returns:
            List of :class:`FaceDetection` objects sorted by detection score
            (highest first).
        """
        self._ensure_loaded()

        raw_faces = self._app.get(image)
        if not raw_faces:
            return []

        results: List[FaceDetection] = []
        for face in raw_faces:
            det_score = float(face.det_score)
            if det_score < self._min_det_score:
                continue

            bbox = face.bbox.astype(np.float32)
            w = float(bbox[2] - bbox[0])
            h = float(bbox[3] - bbox[1])
            if min(w, h) < self._min_face_size:
                continue

            kps = face.kps.astype(np.float32) if hasattr(face, "kps") and face.kps is not None else None

            # 106 landmarks
            landmarks = None
            if hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
                landmarks = face.landmark_2d_106.astype(np.float32)

            # Embedding
            embedding = None
            if self._compute_embeddings and hasattr(face, "embedding") and face.embedding is not None:
                embedding = face.normed_embedding.astype(np.float32)

            # Head pose
            pitch, yaw, roll = 0.0, 0.0, 0.0
            if kps is not None:
                h_img, w_img = image.shape[:2]
                pitch, yaw, roll = compute_head_pose_from_landmarks(kps, w_img, h_img)

            # Age / gender (may not be present in all model packs)
            age = int(face.age) if hasattr(face, "age") and face.age is not None else -1
            gender = str(face.sex) if hasattr(face, "sex") and face.sex is not None else ""

            results.append(
                FaceDetection(
                    bbox=bbox,
                    det_score=det_score,
                    kps=kps,
                    landmarks=landmarks,
                    embedding=embedding,
                    pitch=pitch,
                    yaw=yaw,
                    roll=roll,
                    age=age,
                    gender=gender,
                )
            )

        results.sort(key=lambda f: f.det_score, reverse=True)
        return results[:max_faces]

    def detect_largest(self, image: np.ndarray) -> Optional[FaceDetection]:
        """
        Detect the largest face in *image* by bounding-box area.

        Args:
            image: BGR image.

        Returns:
            :class:`FaceDetection` for the largest face, or None if none found.
        """
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda f: f.area)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def warmup(self) -> None:
        """Force model loading.  Call once at startup to avoid first-call latency."""
        self._ensure_loaded()
        log.info("FaceDetector warmup complete (model: %s).", self._model_name)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Lazy-load the InsightFace model on first use."""
        if self._app is not None:
            return

        log.info(
            "Running InsightFace: model=%s, det_size=%s, gpu=%s.",
            self._model_name,
            self._det_size,
            self._use_gpu,
        )

        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise ImportError(
                "InsightFace is not installed. "
                "Run: pip install insightface onnxruntime-gpu"
            ) from exc

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._use_gpu
            else ["CPUExecutionProvider"]
        )

        self._app = FaceAnalysis(name=self._model_name, providers=providers)
        ctx_id = 0 if self._use_gpu else -1
        self._app.prepare(ctx_id=ctx_id, det_size=self._det_size)

        log.info("InsightFace model loaded successfully.")

"""
FaceQualityFilter — reject low-quality face frames before 3D reconstruction.

Filters applied (in order):
1. Blur detection via Laplacian variance.
2. Eye-closed detection via Eye Aspect Ratio (EAR).
3. Head-pose sanity check (pitch / roll limits).
4. Motion-blur check via inter-frame difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from utils.image import (
    compute_laplacian_variance,
    compute_eye_aspect_ratio,
    estimate_motion_blur_between_frames,
)
from face_analysis.detector import FaceDetection
from face_analysis.align import FaceAligner

log = get_logger(__name__)


@dataclass
class QualityResult:
    """
    Quality assessment result for a single face crop.

    Attributes:
        passed:           True if the frame passed all quality checks.
        sharpness:        Laplacian variance of the face crop (higher = sharper).
        left_ear:         Left eye aspect ratio.
        right_ear:        Right eye aspect ratio.
        pitch:            Head pitch in degrees.
        roll:             Head roll in degrees.
        motion_score:     Inter-frame motion score (0 if no previous frame).
        reject_reason:    Human-readable rejection reason (empty string if passed).
    """

    passed: bool
    sharpness: float = 0.0
    left_ear: float = 1.0
    right_ear: float = 1.0
    pitch: float = 0.0
    roll: float = 0.0
    motion_score: float = 0.0
    reject_reason: str = ""

    def __str__(self) -> str:
        status = "PASS" if self.passed else f"FAIL ({self.reject_reason})"
        return (
            f"QualityResult({status}, sharp={self.sharpness:.1f}, "
            f"EAR={self.left_ear:.2f}/{self.right_ear:.2f}, "
            f"pitch={self.pitch:.1f}°, roll={self.roll:.1f}°)"
        )


class FaceQualityFilter:
    """
    Filter face detections based on image and pose quality.

    Args:
        blur_threshold:      Minimum Laplacian variance (below = blurry).
        min_ear:             Minimum eye aspect ratio (below = closed eye).
        max_pitch_deg:       Maximum absolute pitch in degrees.
        max_roll_deg:        Maximum absolute roll in degrees.
        max_motion_score:    Maximum inter-frame motion score (0 = disable).
        check_motion:        Whether to run inter-frame motion check.
    """

    def __init__(
        self,
        blur_threshold: float = 80.0,
        min_ear: float = 0.18,
        max_pitch_deg: float = 35.0,
        max_roll_deg: float = 25.0,
        max_motion_score: float = 30.0,
        check_motion: bool = True,
    ) -> None:
        self._blur_thresh = float(blur_threshold)
        self._min_ear = float(min_ear)
        self._max_pitch = float(max_pitch_deg)
        self._max_roll = float(max_roll_deg)
        self._max_motion = float(max_motion_score)
        self._check_motion = check_motion
        self._prev_face_image: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assess(
        self,
        face_image: np.ndarray,
        detection: FaceDetection,
    ) -> QualityResult:
        """
        Assess the quality of a face crop image.

        Args:
            face_image: Cropped face image (H, W, 3) uint8 BGR.
            detection:  Corresponding :class:`FaceDetection`.

        Returns:
            :class:`QualityResult` with quality metrics and pass/fail status.
        """
        # 1 — Blur check
        sharpness = compute_laplacian_variance(face_image)
        if sharpness < self._blur_thresh:
            return QualityResult(
                passed=False,
                sharpness=sharpness,
                reject_reason=f"blurry (sharpness={sharpness:.1f} < {self._blur_thresh:.1f})",
            )

        # 2 — Eye closure check
        left_ear, right_ear = self._compute_ear(face_image, detection)
        if left_ear < self._min_ear or right_ear < self._min_ear:
            return QualityResult(
                passed=False,
                sharpness=sharpness,
                left_ear=left_ear,
                right_ear=right_ear,
                reject_reason=(
                    f"closed eye (L-EAR={left_ear:.2f}, R-EAR={right_ear:.2f}, "
                    f"min={self._min_ear:.2f})"
                ),
            )

        # 3 — Head pose check
        pitch = abs(detection.pitch)
        roll = abs(detection.roll)
        if pitch > self._max_pitch:
            return QualityResult(
                passed=False,
                sharpness=sharpness,
                left_ear=left_ear,
                right_ear=right_ear,
                pitch=detection.pitch,
                roll=detection.roll,
                reject_reason=f"pitch too large ({detection.pitch:.1f}° > {self._max_pitch:.1f}°)",
            )
        if roll > self._max_roll:
            return QualityResult(
                passed=False,
                sharpness=sharpness,
                left_ear=left_ear,
                right_ear=right_ear,
                pitch=detection.pitch,
                roll=detection.roll,
                reject_reason=f"roll too large ({detection.roll:.1f}° > {self._max_roll:.1f}°)",
            )

        # 4 — Motion blur check
        motion_score = 0.0
        if self._check_motion and self._prev_face_image is not None:
            motion_score = estimate_motion_blur_between_frames(
                self._prev_face_image, face_image
            )
            if motion_score > self._max_motion:
                self._prev_face_image = face_image
                return QualityResult(
                    passed=False,
                    sharpness=sharpness,
                    left_ear=left_ear,
                    right_ear=right_ear,
                    pitch=detection.pitch,
                    roll=detection.roll,
                    motion_score=motion_score,
                    reject_reason=(
                        f"motion too fast (score={motion_score:.1f} > {self._max_motion:.1f})"
                    ),
                )

        self._prev_face_image = face_image

        return QualityResult(
            passed=True,
            sharpness=sharpness,
            left_ear=left_ear,
            right_ear=right_ear,
            pitch=detection.pitch,
            roll=detection.roll,
            motion_score=motion_score,
        )

    def filter_batch(
        self,
        face_images: List[np.ndarray],
        detections: List[FaceDetection],
    ) -> List[Tuple[int, np.ndarray, FaceDetection, QualityResult]]:
        """
        Filter a batch of face crops.

        Args:
            face_images: List of cropped face images.
            detections:  Corresponding detections (same length as face_images).

        Returns:
            List of (original_index, face_image, detection, quality_result)
            for all frames that passed quality checks.
        """
        if len(face_images) != len(detections):
            raise ValueError(
                f"face_images ({len(face_images)}) and detections ({len(detections)}) "
                f"must have the same length."
            )

        passed: List[Tuple[int, np.ndarray, FaceDetection, QualityResult]] = []
        n_rejected = 0

        for i, (img, det) in enumerate(zip(face_images, detections)):
            result = self.assess(img, det)
            if result.passed:
                passed.append((i, img, det, result))
            else:
                n_rejected += 1
                log.debug("Frame %d rejected: %s", i, result.reject_reason)

        log.info(
            "Quality filter: %d / %d passed (%d rejected).",
            len(passed),
            len(face_images),
            n_rejected,
        )
        return passed

    def reset_motion_state(self) -> None:
        """Reset the previous-frame cache (call at the start of a new video)."""
        self._prev_face_image = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ear(
        face_image: np.ndarray,
        detection: FaceDetection,
    ) -> Tuple[float, float]:
        """
        Compute eye aspect ratios from 106-point landmarks if available.

        Falls back to an approximate measure from 5-point keypoints.
        """
        if detection.landmarks is not None and detection.landmarks.shape[0] >= 96:
            # Extract 6-point subsets from 106-point landmarks.
            lmks = detection.landmarks
            left_eye, right_eye = FaceAligner.get_eye_landmarks_106(lmks)
            try:
                left_ear = compute_eye_aspect_ratio(left_eye)
                right_ear = compute_eye_aspect_ratio(right_eye)
                return left_ear, right_ear
            except (ValueError, IndexError):
                pass

        if detection.kps is not None and len(detection.kps) >= 2:
            # Use keypoint distance as a proxy for eye openness.
            eye_dist = float(np.linalg.norm(detection.kps[0] - detection.kps[1]))
            face_height = detection.height
            if face_height > 1e-3:
                # Normalized: open eyes have larger inter-eye / face ratio.
                proxy = eye_dist / face_height * 0.3
                return proxy, proxy

        # No landmarks available — assume eyes are open (don't reject).
        return 1.0, 1.0

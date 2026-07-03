"""
FaceAligner — align and crop face images using InsightFace landmarks.

Uses the 106-point landmarks (if available) or falls back to the 5-point
keypoints for affine alignment before cropping to a square patch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger
from utils.image import crop_with_margin
from face_analysis.detector import FaceDetection

log = get_logger(__name__)


# Standard reference template for 5-point alignment (InsightFace convention).
# Coordinates are for a 112×112 output image.
_REFERENCE_KPS_112 = np.array(
    [
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye
        [56.0252, 71.7366],   # nose tip
        [41.5493, 92.3655],   # left mouth corner
        [70.7299, 92.2041],   # right mouth corner
    ],
    dtype=np.float32,
)


@dataclass
class AlignedFace:
    """
    Result of aligning and cropping a detected face.

    Attributes:
        image:        Cropped and aligned face (H, W, 3) uint8 BGR.
        transform:    (2, 3) affine transform matrix applied to the original image.
        bbox_expanded: Expanded bounding box [x1, y1, x2, y2] in original image coords.
        landmarks_2d:  106-point landmarks in aligned-image coordinates (if available).
        detection:    Original :class:`FaceDetection` that produced this crop.
    """

    image: np.ndarray
    transform: Optional[np.ndarray]
    bbox_expanded: np.ndarray
    landmarks_2d: Optional[np.ndarray]
    detection: FaceDetection


class FaceAligner:
    """
    Align and crop face images for 3D reconstruction input.

    Two crop strategies are supported:

    - **affine** (default): Compute an affine transform from 5-point keypoints that
      maps them to a canonical template, then warp the whole image and crop.
      Produces geometrically consistent crops across frames.

    - **bbox**: Expand the bounding box by *margin* and crop directly.
      Faster but may include rotation artifacts.

    Args:
        output_size:  Side length of the square output crop in pixels.
        margin:       Fractional bounding-box expansion for bbox mode (0.20 = 20 %).
        mode:         Crop mode: "affine" or "bbox".
    """

    def __init__(
        self,
        output_size: int = 512,
        margin: float = 0.20,
        mode: str = "affine",
    ) -> None:
        if mode not in ("affine", "bbox"):
            raise ValueError(f"mode must be 'affine' or 'bbox', got {mode!r}.")

        self._output_size = output_size
        self._margin = margin
        self._mode = mode

        # Scale reference keypoints from 112 to output_size.
        scale = output_size / 112.0
        self._reference_kps = _REFERENCE_KPS_112 * scale

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def align(
        self,
        image: np.ndarray,
        detection: FaceDetection,
    ) -> Optional[AlignedFace]:
        """
        Align and crop the face described by *detection* from *image*.

        Args:
            image:     Source BGR image (H, W, 3).
            detection: :class:`FaceDetection` from :class:`~face_analysis.detector.FaceDetector`.

        Returns:
            :class:`AlignedFace` or None if the crop is invalid (e.g. empty area).
        """
        if self._mode == "affine" and detection.kps is not None:
            return self._align_affine(image, detection)
        return self._align_bbox(image, detection)

    # ------------------------------------------------------------------
    # Affine alignment
    # ------------------------------------------------------------------

    def _align_affine(
        self,
        image: np.ndarray,
        detection: FaceDetection,
    ) -> Optional[AlignedFace]:
        """Affine-warp the image so that keypoints map to the reference template."""
        kps_src = detection.kps[:5].astype(np.float32)
        kps_dst = self._reference_kps[:5].astype(np.float32)

        transform, _ = cv2.estimateAffinePartial2D(
            kps_src,
            kps_dst,
            method=cv2.LMEDS,
        )

        if transform is None:
            log.debug("estimateAffinePartial2D failed; falling back to bbox crop.")
            return self._align_bbox(image, detection)

        warped = cv2.warpAffine(
            image,
            transform,
            (self._output_size, self._output_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        if warped is None or warped.size == 0:
            return None

        # Transform landmarks into aligned-image space.
        lmks_aligned: Optional[np.ndarray] = None
        if detection.landmarks is not None:
            lmks = detection.landmarks.astype(np.float32)  # (106, 2)
            ones = np.ones((len(lmks), 1), dtype=np.float32)
            lmks_hom = np.hstack([lmks, ones])            # (106, 3)
            lmks_aligned = (transform @ lmks_hom.T).T      # (106, 2)

        bbox_exp = detection.bbox.copy()

        return AlignedFace(
            image=warped,
            transform=transform,
            bbox_expanded=bbox_exp,
            landmarks_2d=lmks_aligned,
            detection=detection,
        )

    # ------------------------------------------------------------------
    # Bbox crop
    # ------------------------------------------------------------------

    def _align_bbox(
        self,
        image: np.ndarray,
        detection: FaceDetection,
    ) -> Optional[AlignedFace]:
        """Crop the face using the expanded bounding box."""
        crop, expanded_bbox = crop_with_margin(
            image,
            detection.bbox,
            margin=self._margin,
            target_size=self._output_size,
        )

        if crop is None or crop.size == 0:
            return None

        return AlignedFace(
            image=crop,
            transform=None,
            bbox_expanded=expanded_bbox,
            landmarks_2d=None,
            detection=detection,
        )

    # ------------------------------------------------------------------
    # Landmark helpers
    # ------------------------------------------------------------------

    @staticmethod
    def get_eye_landmarks_106(landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract left and right eye contour points from 106-point landmarks.

        InsightFace 106-point layout (0-indexed):
        - Left eye:  indices 33–42 (outer) and 87–92 (inner)
        - Right eye: indices 43–52 (outer) and 93–98 (inner)

        Returns 6 representative points per eye for EAR calculation.

        Args:
            landmarks: (106, 2) array of landmark coordinates.

        Returns:
            Tuple (left_eye_6pt, right_eye_6pt), each (6, 2).
        """
        # Use a simplified 6-point subset from the full 106 landmarks.
        left_eye_indices = [33, 35, 37, 39, 41, 36]   # approximate contour
        right_eye_indices = [43, 45, 47, 49, 51, 46]

        left_eye = landmarks[left_eye_indices]
        right_eye = landmarks[right_eye_indices]
        return left_eye.astype(np.float32), right_eye.astype(np.float32)

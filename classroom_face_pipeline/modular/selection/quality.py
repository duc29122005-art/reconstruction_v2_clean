from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityMetricSet:
    face_sharpness: float
    context_sharpness: float
    exposure_score: float
    contrast_score: float
    landmark_stability: float
    occlusion_score: float
    valid_pixel_ratio: float
    face_source_size_score: float
    face_padding_ratio: float
    context_padding_ratio: float
    hair_support_score: float | None
    ear_support_score: float | None
    neck_support_score: float | None
    shoulder_support_score: float | None


def measure_quality(
    *,
    face_image,
    context_image,
    face_mask,
    context_mask,
    source_face_width: float,
    source_face_height: float,
    crop_valid: bool,
) -> QualityMetricSet:
    face_valid = float(np.mean(face_mask > 0)) if face_mask.size else 0.0
    context_valid = float(np.mean(context_mask > 0)) if context_mask.size else 0.0
    exposure, contrast = _exposure_contrast(face_image)
    upper, lateral, lower = _context_support(context_mask)
    return QualityMetricSet(
        face_sharpness=_sharpness(face_image),
        context_sharpness=_sharpness(context_image),
        exposure_score=exposure,
        contrast_score=contrast,
        landmark_stability=1.0 if face_valid >= 0.25 else 0.2,
        occlusion_score=face_valid,
        valid_pixel_ratio=face_valid,
        face_source_size_score=min(1.0, min(source_face_width, source_face_height) / 80.0),
        face_padding_ratio=1.0 - face_valid,
        context_padding_ratio=1.0 - context_valid,
        hair_support_score=upper,
        ear_support_score=lateral,
        neck_support_score=lower,
        shoulder_support_score=lower,
    )


def _sharpness(image) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return max(0.0, min(1.0, raw / 1000.0))


def _exposure_contrast(image) -> tuple[float, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mean = float(np.mean(gray)) / 255.0
    under = float(np.mean(gray < 15))
    over = float(np.mean(gray > 240))
    exposure = max(0.0, 1.0 - abs(mean - 0.5) * 2.0 - under - over)
    contrast = max(0.0, min(1.0, float(np.std(gray)) / 64.0))
    return exposure, contrast


def _context_support(mask) -> tuple[float, float, float]:
    if mask.size == 0:
        return 0.0, 0.0, 0.0
    h, w = mask.shape[:2]
    upper = float(np.mean(mask[: max(1, h // 3), :] > 0))
    lateral = float(np.mean(np.concatenate([mask[:, : max(1, w // 5)], mask[:, -max(1, w // 5) :]], axis=1) > 0))
    lower = float(np.mean(mask[(2 * h) // 3 :, :] > 0))
    return upper, lateral, lower

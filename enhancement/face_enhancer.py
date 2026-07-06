"""
Face crop enhancement for very small detections.

The default implementation is deterministic and local:

1. Upscale with Lanczos interpolation.
2. Improve local contrast on the luminance channel using CLAHE.
3. Apply a conservative unsharp mask.

This is intentionally not a face hallucination model.  It improves the signal
for DUSt3R/texture extraction while keeping the source image traceable.  A
future GFPGAN/CodeFormer/RestoreFormer adapter can implement the same public
API without changing the reconstruction pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np

from utils.logger import get_logger
from utils.image import compute_laplacian_variance

log = get_logger(__name__)


@dataclass(frozen=True)
class EnhancementResult:
    """
    Result returned by :class:`FaceEnhancer`.

    Attributes:
        image: Enhanced BGR uint8 image.
        method: Enhancement method that was applied.
        original_shape: Original image shape as ``(height, width, channels)``.
        enhanced_shape: Enhanced image shape as ``(height, width, channels)``.
        sharpness_before: Laplacian sharpness before enhancement.
        sharpness_after: Laplacian sharpness after enhancement.
        metadata: Additional scalar details useful for audit/logging.
    """

    image: np.ndarray
    method: str
    original_shape: tuple[int, ...]
    enhanced_shape: tuple[int, ...]
    sharpness_before: float
    sharpness_after: float
    metadata: Dict[str, float]


class FaceEnhancer:
    """
    Enhance small face crops before reconstruction.

    Args:
        enabled: Whether enhancement is active.
        target_size: Final square output size.  If the input already has this
            size, only contrast/sharpening is applied.
        method: ``"opencv_detail"`` or ``"none"``.
        clahe_clip_limit: CLAHE clip limit for luminance contrast.
        clahe_grid_size: CLAHE tile grid size.
        unsharp_amount: Blend amount for unsharp masking.
        unsharp_sigma: Gaussian sigma used by unsharp masking.
        denoise: Apply a mild bilateral filter before sharpening.
    """

    def __init__(
        self,
        enabled: bool = True,
        target_size: int = 512,
        method: str = "opencv_detail",
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: int = 8,
        unsharp_amount: float = 0.45,
        unsharp_sigma: float = 1.0,
        denoise: bool = True,
    ) -> None:
        if target_size <= 0:
            raise ValueError(f"target_size must be positive, got {target_size}.")
        if method not in {"opencv_detail", "none"}:
            raise ValueError(f"Unsupported face enhancement method: {method!r}.")

        self._enabled = bool(enabled)
        self._target_size = int(target_size)
        self._method = method
        self._clahe_clip_limit = float(clahe_clip_limit)
        self._clahe_grid_size = max(2, int(clahe_grid_size))
        self._unsharp_amount = max(0.0, float(unsharp_amount))
        self._unsharp_sigma = max(0.1, float(unsharp_sigma))
        self._denoise = bool(denoise)

    def enhance(self, image: np.ndarray) -> EnhancementResult:
        """
        Enhance a BGR face crop.

        Args:
            image: BGR uint8 image of shape ``(H, W, 3)``.

        Returns:
            :class:`EnhancementResult`.
        """
        self._validate_image(image)
        sharp_before = compute_laplacian_variance(image)

        if not self._enabled or self._method == "none":
            enhanced = self._ensure_size(image)
            method = "none"
        else:
            enhanced = self._opencv_detail(image)
            method = self._method

        sharp_after = compute_laplacian_variance(enhanced)
        if sharp_after < sharp_before * 0.5:
            log.debug(
                "Enhancement lowered sharpness unexpectedly: %.2f -> %.2f.",
                sharp_before,
                sharp_after,
            )

        return EnhancementResult(
            image=enhanced,
            method=method,
            original_shape=tuple(image.shape),
            enhanced_shape=tuple(enhanced.shape),
            sharpness_before=sharp_before,
            sharpness_after=sharp_after,
            metadata={
                "target_size": float(self._target_size),
                "unsharp_amount": self._unsharp_amount,
                "clahe_clip_limit": self._clahe_clip_limit,
            },
        )

    def _opencv_detail(self, image: np.ndarray) -> np.ndarray:
        """Apply deterministic detail enhancement with OpenCV primitives."""
        enhanced = self._ensure_size(image)

        if self._denoise:
            enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=35, sigmaSpace=35)

        ycrcb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe = cv2.createCLAHE(
            clipLimit=self._clahe_clip_limit,
            tileGridSize=(self._clahe_grid_size, self._clahe_grid_size),
        )
        y_eq = clahe.apply(y)
        enhanced = cv2.cvtColor(cv2.merge((y_eq, cr, cb)), cv2.COLOR_YCrCb2BGR)

        blurred = cv2.GaussianBlur(enhanced, (0, 0), self._unsharp_sigma)
        sharpened = cv2.addWeighted(
            enhanced,
            1.0 + self._unsharp_amount,
            blurred,
            -self._unsharp_amount,
            0,
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _ensure_size(self, image: np.ndarray) -> np.ndarray:
        """Resize image to the configured square size when needed."""
        h, w = image.shape[:2]
        if h == self._target_size and w == self._target_size:
            return image.copy()
        return cv2.resize(
            image,
            (self._target_size, self._target_size),
            interpolation=cv2.INTER_LANCZOS4,
        )

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        """Validate the input image shape and dtype."""
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a numpy array.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected BGR image with shape (H, W, 3), got {image.shape}.")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got {image.dtype}.")
        if image.size == 0:
            raise ValueError("image must not be empty.")

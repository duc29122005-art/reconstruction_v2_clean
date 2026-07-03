"""
Image utility functions for Face3D pipeline.

Covers:
- Resizing / padding for model input
- Face crop with margin expansion
- Blur detection (Laplacian variance)
- Eye-openness detection (Eye Aspect Ratio)
- Tensor ↔ numpy conversions
"""

from __future__ import annotations

from typing import Tuple, Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Resize / pad
# ---------------------------------------------------------------------------

def resize_and_pad(
    image: np.ndarray,
    target_size: int,
    pad_value: int = 0,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize an image to a square target size while maintaining aspect ratio.

    Shorter side is padded with *pad_value* (letterboxing).

    Args:
        image:       Input BGR/RGB image of shape (H, W, C) or (H, W).
        target_size: Target square size in pixels.
        pad_value:   Pixel value used for padding.

    Returns:
        Tuple of:
        - Resized/padded image of shape (target_size, target_size, C).
        - Scale factor applied to the original image.
        - (pad_top, pad_left) padding offsets.
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left

    if image.ndim == 3:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT,
            value=(pad_value, pad_value, pad_value),
        )
    else:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT,
            value=pad_value,
        )

    return padded, scale, (pad_top, pad_left)


def crop_with_margin(
    image: np.ndarray,
    bbox: np.ndarray,
    margin: float = 0.20,
    target_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop a region from an image with an expanded bounding box.

    Args:
        image:       Source BGR/RGB image (H, W, C).
        bbox:        Bounding box [x1, y1, x2, y2] in pixel coordinates.
        margin:      Fractional margin to add around the box on each side.
                     0.20 = expand by 20 % of the box's width/height.
        target_size: If given, resize the crop to this square size.

    Returns:
        Tuple of:
        - Cropped (and optionally resized) image patch.
        - Expanded bounding box [x1, y1, x2, y2] clipped to image bounds.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox[:4].astype(float)

    bw = x2 - x1
    bh = y2 - y1
    dx = bw * margin
    dy = bh * margin

    x1e = max(0, int(x1 - dx))
    y1e = max(0, int(y1 - dy))
    x2e = min(w, int(x2 + dx))
    y2e = min(h, int(y2 + dy))

    crop = image[y1e:y2e, x1e:x2e].copy()
    expanded_bbox = np.array([x1e, y1e, x2e, y2e], dtype=np.float32)

    if target_size is not None and crop.size > 0:
        crop = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    return crop, expanded_bbox


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------

def compute_laplacian_variance(image: np.ndarray) -> float:
    """
    Compute the variance of the Laplacian of an image as a blur metric.

    Higher values indicate a sharper image.

    Args:
        image: BGR or grayscale image (H, W, C) or (H, W).

    Returns:
        Laplacian variance (float).  Typical range: 0 (very blurry) to 1000+
        (very sharp).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def compute_eye_aspect_ratio(
    eye_landmarks: np.ndarray,
) -> float:
    """
    Compute the Eye Aspect Ratio (EAR) from 6 eye landmarks.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    where p1..p6 are the eye contour points in order.

    Values close to 0.0 indicate a closed eye; values > 0.2 are typically open.

    Args:
        eye_landmarks: (6, 2) array of eye landmark coordinates.

    Returns:
        Eye Aspect Ratio (float in [0, ~0.4]).
    """
    if eye_landmarks.shape != (6, 2):
        raise ValueError(
            f"Expected (6, 2) eye landmarks, got {eye_landmarks.shape}."
        )
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    if C < 1e-6:
        return 0.0
    return float((A + B) / (2.0 * C))


def estimate_motion_blur_between_frames(
    frame1: np.ndarray,
    frame2: np.ndarray,
) -> float:
    """
    Estimate inter-frame motion as the mean absolute difference of Laplacians.

    A high value indicates rapid head movement between frames.

    Args:
        frame1: First grayscale or BGR frame.
        frame2: Second grayscale or BGR frame (same size as frame1).

    Returns:
        Motion score (float ≥ 0).  Higher = more motion between frames.
    """
    def _to_gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    g1 = _to_gray(frame1).astype(np.float32)
    g2 = _to_gray(frame2).astype(np.float32)

    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]))

    diff = np.abs(g1 - g2)
    return float(diff.mean())


# ---------------------------------------------------------------------------
# Normalization / tensor helpers
# ---------------------------------------------------------------------------

def normalize_image(
    image: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Normalize a float32 image with ImageNet-style mean/std.

    Args:
        image: (H, W, 3) float32 array with values in [0, 1].
        mean:  Per-channel mean.
        std:   Per-channel standard deviation.

    Returns:
        Normalized image of the same shape.
    """
    img = image.astype(np.float32)
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)
    return (img - mean_arr) / (std_arr + 1e-7)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image (OpenCV convention) to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to BGR (OpenCV convention)."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def image_to_float(image: np.ndarray) -> np.ndarray:
    """
    Convert a uint8 image [0, 255] to float32 [0.0, 1.0].

    Args:
        image: uint8 numpy array.

    Returns:
        float32 numpy array in [0.0, 1.0].
    """
    return image.astype(np.float32) / 255.0


def float_to_image(array: np.ndarray) -> np.ndarray:
    """
    Convert a float32 array [0.0, 1.0] to uint8 [0, 255].

    Args:
        array: float32 numpy array.

    Returns:
        uint8 numpy array clipped to [0, 255].
    """
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def stack_images_grid(
    images: list[np.ndarray],
    cols: int = 4,
    pad: int = 4,
    pad_value: int = 128,
) -> np.ndarray:
    """
    Stack a list of same-size images into a grid for visualization.

    Args:
        images:    List of (H, W, C) uint8 images.
        cols:      Number of columns in the grid.
        pad:       Padding between images in pixels.
        pad_value: Fill value for padding.

    Returns:
        (H_total, W_total, C) uint8 grid image.
    """
    if not images:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    h, w = images[0].shape[:2]
    c = images[0].shape[2] if images[0].ndim == 3 else 1
    rows = math.ceil(len(images) / cols)

    grid_h = rows * h + (rows + 1) * pad
    grid_w = cols * w + (cols + 1) * pad
    grid = np.full((grid_h, grid_w, c), pad_value, dtype=np.uint8)

    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        y_start = pad + row * (h + pad)
        x_start = pad + col * (w + pad)
        grid[y_start:y_start + h, x_start:x_start + w] = (
            img[..., np.newaxis] if img.ndim == 2 else img
        )

    return grid


import math  # noqa: E402  (needed by stack_images_grid above)

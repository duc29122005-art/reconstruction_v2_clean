"""
CameraParameters — extract and store camera intrinsics and poses from DUSt3R output.

DUSt3R's global aligner infers:
- Camera poses (world-to-camera 4×4 matrices)
- Focal lengths (per image, in pixels for the 512-px input)
- Optionally principal point (default: image center)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from utils.geometry import build_intrinsic_matrix
from dust3r_module.global_alignment import GlobalAlignmentResult

log = get_logger(__name__)


@dataclass
class CameraParameters:
    """
    Intrinsic and extrinsic parameters for a single camera view.

    Attributes:
        image_index:    Index of the corresponding image in the scene.
        pose_w2c:       (4, 4) world-to-camera transformation matrix.
        pose_c2w:       (4, 4) camera-to-world transformation matrix (inverse of pose_w2c).
        K:              (3, 3) intrinsic matrix.
        focal_x:        Focal length along X in pixels.
        focal_y:        Focal length along Y in pixels.
        cx:             Principal point X in pixels.
        cy:             Principal point Y in pixels.
        image_width:    Image width in pixels.
        image_height:   Image height in pixels.
    """

    image_index: int
    pose_w2c: np.ndarray   # (4, 4)
    pose_c2w: np.ndarray   # (4, 4)
    K: np.ndarray          # (3, 3)
    focal_x: float
    focal_y: float
    cx: float
    cy: float
    image_width: int
    image_height: int

    @property
    def rotation(self) -> np.ndarray:
        """Return the (3, 3) rotation matrix from pose_w2c."""
        return self.pose_w2c[:3, :3]

    @property
    def translation(self) -> np.ndarray:
        """Return the (3,) translation vector from pose_w2c."""
        return self.pose_w2c[:3, 3]

    @property
    def camera_center(self) -> np.ndarray:
        """Return the (3,) camera center in world space."""
        return self.pose_c2w[:3, 3]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "image_index": self.image_index,
            "pose_w2c": self.pose_w2c.tolist(),
            "pose_c2w": self.pose_c2w.tolist(),
            "K": self.K.tolist(),
            "focal_x": self.focal_x,
            "focal_y": self.focal_y,
            "cx": self.cx,
            "cy": self.cy,
            "image_width": self.image_width,
            "image_height": self.image_height,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CameraParameters":
        """Deserialize from a dict (inverse of :meth:`to_dict`)."""
        return cls(
            image_index=int(d["image_index"]),
            pose_w2c=np.array(d["pose_w2c"], dtype=np.float32),
            pose_c2w=np.array(d["pose_c2w"], dtype=np.float32),
            K=np.array(d["K"], dtype=np.float32),
            focal_x=float(d["focal_x"]),
            focal_y=float(d["focal_y"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            image_width=int(d["image_width"]),
            image_height=int(d["image_height"]),
        )


def extract_camera_parameters(
    alignment_result: GlobalAlignmentResult,
    image_size: int = 512,
    original_image_sizes: Optional[List[Tuple[int, int]]] = None,
) -> List[CameraParameters]:
    """
    Extract per-image camera parameters from a global alignment result.

    Args:
        alignment_result:      Output of :class:`~dust3r_module.global_alignment.GlobalAligner`.
        image_size:            DUSt3R input image size (default 512).
                               Used as fallback when original sizes are unavailable.
        original_image_sizes:  Optional list of (height, width) tuples for the original
                               (un-resized) images.  When provided, the intrinsics are
                               rescaled from DUSt3R's *image_size* to the original resolution.

    Returns:
        List of :class:`CameraParameters`, one per image.
    """
    poses = alignment_result.camera_poses
    focals = alignment_result.focals
    n = alignment_result.n_images

    if poses is None or focals is None or n == 0:
        log.warning("No camera parameters available in alignment result.")
        return []

    cameras: List[CameraParameters] = []

    for i in range(n):
        pose_w2c = poses[i].astype(np.float32)       # (4, 4)

        # Invert to get camera-to-world
        try:
            pose_c2w = np.linalg.inv(pose_w2c).astype(np.float32)
        except np.linalg.LinAlgError:
            pose_c2w = pose_w2c.T.astype(np.float32)  # fallback

        focal = float(focals[i]) if i < len(focals) else float(image_size)

        # Determine image dimensions.
        if original_image_sizes and i < len(original_image_sizes):
            h_orig, w_orig = original_image_sizes[i]
            # Scale focal length from DUSt3R's normalized image size.
            scale_x = w_orig / image_size
            scale_y = h_orig / image_size
            focal_x = focal * scale_x
            focal_y = focal * scale_y
            cx = w_orig / 2.0
            cy = h_orig / 2.0
            img_w, img_h = w_orig, h_orig
        else:
            focal_x = focal
            focal_y = focal
            cx = image_size / 2.0
            cy = image_size / 2.0
            img_w, img_h = image_size, image_size

        K = build_intrinsic_matrix(focal_x, focal_y, cx, cy)

        cameras.append(
            CameraParameters(
                image_index=i,
                pose_w2c=pose_w2c,
                pose_c2w=pose_c2w,
                K=K.astype(np.float32),
                focal_x=focal_x,
                focal_y=focal_y,
                cx=cx,
                cy=cy,
                image_width=img_w,
                image_height=img_h,
            )
        )

    log.info(
        "Extracted %d camera parameters. "
        "Focal range: [%.1f, %.1f] px.",
        len(cameras),
        min(c.focal_x for c in cameras),
        max(c.focal_x for c in cameras),
    )
    return cameras


def save_camera_parameters(
    cameras: List[CameraParameters],
    output_path: str,
) -> None:
    """
    Save camera parameters to a JSON file.

    Args:
        cameras:     List of :class:`CameraParameters`.
        output_path: Destination file path (e.g. "output/cameras.json").
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = [cam.to_dict() for cam in cameras]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    log.info("Camera parameters saved to %s (%d cameras).", output_path, len(cameras))


def load_camera_parameters(input_path: str) -> List[CameraParameters]:
    """
    Load camera parameters from a JSON file.

    Args:
        input_path: Path to the JSON file written by :func:`save_camera_parameters`.

    Returns:
        List of :class:`CameraParameters`.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cameras = [CameraParameters.from_dict(d) for d in data]
    log.info("Loaded %d camera parameters from %s.", len(cameras), input_path)
    return cameras

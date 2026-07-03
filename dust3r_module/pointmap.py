"""
PointMapProcessor — extract and filter 3D point maps from DUSt3R output.

DUSt3R produces per-pixel 3D point maps (X, Y, Z per pixel) along with
confidence maps.  This module extracts valid points, applies confidence
filtering, and converts them to Open3D point clouds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from dust3r_module.infer_pair import PairResult

log = get_logger(__name__)


@dataclass
class ProcessedPointMap:
    """
    Filtered 3D points extracted from a single DUSt3R pair output.

    Attributes:
        points:     (N, 3) float32 array of 3D world-space points.
        colors:     (N, 3) uint8 RGB colors corresponding to each point.
        confidence: (N,) float32 confidence values for each point.
        pair_index: Index of the source :class:`~dust3r_module.pair_generator.FramePair`.
    """

    points: np.ndarray        # (N, 3) float32
    colors: np.ndarray        # (N, 3) uint8
    confidence: np.ndarray    # (N,) float32
    pair_index: int = 0

    @property
    def n_points(self) -> int:
        return len(self.points)


class PointMapProcessor:
    """
    Extract filtered 3D point clouds from DUSt3R pairwise outputs.

    Args:
        min_confidence: Minimum confidence threshold.  DUSt3R confidence maps
                        range from 1 to ~10; values below this are discarded.
        max_depth:      Maximum depth (Z value) to accept.  Filters background.
    """

    def __init__(
        self,
        min_confidence: float = 3.0,
        max_depth: float = 10.0,
    ) -> None:
        self._min_conf = float(min_confidence)
        self._max_depth = float(max_depth)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_pair_result(
        self,
        result: PairResult,
    ) -> Optional[ProcessedPointMap]:
        """
        Extract a filtered point cloud from a single pair result.

        Uses DUSt3R's pred1/pred2 structure to extract points and colors
        from both images in the pair and concatenates them.

        Args:
            result: :class:`PairResult` from :class:`~dust3r_module.infer_pair.DUSt3RInference`.

        Returns:
            :class:`ProcessedPointMap` or None if no valid points remain.
        """
        try:
            return self._extract_from_raw_output(result)
        except Exception as exc:
            log.warning("Failed to process pair %d: %s", result.pair_index, exc)
            return None

    def process_global_output(
        self,
        scene: Any,
        min_conf: Optional[float] = None,
    ) -> ProcessedPointMap:
        """
        Extract points from a DUSt3R GlobalAlignerScene object.

        This is the primary path: after ``global_aligner`` optimizes the
        scene, call this to get the final merged point cloud.

        Args:
            scene:    DUSt3R ``PointCloudOptimizer`` scene after alignment.
            min_conf: Override minimum confidence.  None = use instance default.

        Returns:
            :class:`ProcessedPointMap` with all scene points merged.
        """
        threshold = min_conf if min_conf is not None else self._min_conf

        log.info("Extracting point cloud from global scene...")

        # Official DUSt3R scene API
        pts3d_list = scene.get_pts3d()           # list of (H, W, 3) tensors
        masks_list = scene.get_masks()            # list of (H, W) bool tensors
        imgs = scene.imgs                         # list of (H, W, 3) float images [0,1]
        confs_list = scene.get_conf()             # list of (H, W) confidence tensors

        all_points: List[np.ndarray] = []
        all_colors: List[np.ndarray] = []
        all_confs: List[np.ndarray] = []

        for pts3d, mask, img, conf in zip(pts3d_list, masks_list, imgs, confs_list):
            # Convert tensors to numpy
            pts = self._to_numpy(pts3d)   # (H, W, 3)
            msk = self._to_numpy(mask).astype(bool)   # (H, W)
            rgb = self._to_numpy(img)     # (H, W, 3) [0,1]
            cnf = self._to_numpy(conf)    # (H, W)

            # Confidence filter
            valid = msk & (cnf >= threshold)

            # Depth filter (Z axis)
            if pts.shape[2] >= 3:
                valid = valid & (pts[..., 2] < self._max_depth)
                valid = valid & (pts[..., 2] > 0.0)

            if not valid.any():
                continue

            points_i = pts[valid]          # (N, 3)
            colors_i = (rgb[valid] * 255).clip(0, 255).astype(np.uint8)  # (N, 3)
            confs_i = cnf[valid]           # (N,)

            all_points.append(points_i)
            all_colors.append(colors_i)
            all_confs.append(confs_i)

        if not all_points:
            log.warning("No valid points extracted from global scene.")
            return ProcessedPointMap(
                points=np.zeros((0, 3), dtype=np.float32),
                colors=np.zeros((0, 3), dtype=np.uint8),
                confidence=np.zeros((0,), dtype=np.float32),
            )

        merged_points = np.concatenate(all_points, axis=0).astype(np.float32)
        merged_colors = np.concatenate(all_colors, axis=0)
        merged_confs = np.concatenate(all_confs, axis=0).astype(np.float32)

        log.info(
            "Extracted %d points from global scene (min_conf=%.1f).",
            len(merged_points),
            threshold,
        )

        return ProcessedPointMap(
            points=merged_points,
            colors=merged_colors,
            confidence=merged_confs,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_from_raw_output(self, result: PairResult) -> Optional[ProcessedPointMap]:
        """Extract points from a raw pairwise DUSt3R output dict."""
        output = result.raw_output

        all_points: List[np.ndarray] = []
        all_colors: List[np.ndarray] = []
        all_confs: List[np.ndarray] = []

        for key in ("pred1", "pred2"):
            if key not in output:
                continue
            pred = output[key]

            pts3d = self._to_numpy(pred.get("pts3d") or pred.get("pts3d_in_other_view"))
            conf = self._to_numpy(pred.get("conf"))

            if pts3d is None or conf is None:
                continue

            # pts3d: (B, H, W, 3) → take first batch item
            if pts3d.ndim == 4:
                pts3d = pts3d[0]
            if conf.ndim == 3:
                conf = conf[0]

            valid = conf >= self._min_conf
            valid = valid & (pts3d[..., 2] > 0.0)
            valid = valid & (pts3d[..., 2] < self._max_depth)

            if not valid.any():
                continue

            # Get colors from the original pair image if available.
            img_key = "img" if key == "pred1" else "img2"
            if result.pair is not None:
                rgb = result.pair.image_a if key == "pred1" else result.pair.image_b
                # Resize rgb to match pts3d spatial dims
                import cv2
                h, w = pts3d.shape[:2]
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
                colors = rgb[valid].astype(np.uint8)
            else:
                colors = np.full((valid.sum(), 3), 128, dtype=np.uint8)

            all_points.append(pts3d[valid].astype(np.float32))
            all_colors.append(colors)
            all_confs.append(conf[valid].astype(np.float32))

        if not all_points:
            return None

        return ProcessedPointMap(
            points=np.concatenate(all_points, axis=0),
            colors=np.concatenate(all_colors, axis=0),
            confidence=np.concatenate(all_confs, axis=0),
            pair_index=result.pair_index,
        )

    @staticmethod
    def _to_numpy(x: Any) -> Optional[np.ndarray]:
        """Convert a tensor or array to numpy, or return None."""
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            return x
        try:
            return x.detach().cpu().numpy()
        except AttributeError:
            return np.array(x)


# Type alias so the module can reference 'Any' without a global import
from typing import Any  # noqa: E402

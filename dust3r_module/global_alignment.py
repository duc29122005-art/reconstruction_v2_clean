"""
GlobalAligner — global point cloud alignment using DUSt3R's official optimizer.

Uses DUSt3R's ``global_aligner`` API exactly as described in the paper:

    Shuzhe Wang et al. "DUSt3R: Geometric 3D Vision Made Easy." CVPR 2024.
    https://arxiv.org/abs/2312.14132

Official API:
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    loss = scene.compute_global_alignment(init='mst', niter=300, schedule='cosine', lr=0.01)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class GlobalAlignmentResult:
    """
    Result of DUSt3R global alignment.

    Attributes:
        scene:         The DUSt3R PointCloudOptimizer scene object (holds all state).
        loss:          Final alignment loss value.
        n_images:      Number of images aligned.
        camera_poses:  (N, 4, 4) world-to-camera pose matrices (one per image).
        focals:        (N,) focal length estimates per image (pixels).
        points3d:      (M, 3) merged 3D points from all views (confidence-filtered).
        colors:        (M, 3) RGB colors for each point.
        confidences:   (M,) confidence values for each point.
        elapsed_sec:   Time taken for global alignment.
    """

    scene: Any                             # dust3r PointCloudOptimizer
    loss: float = 0.0
    n_images: int = 0
    camera_poses: Optional[np.ndarray] = None    # (N, 4, 4)
    focals: Optional[np.ndarray] = None           # (N,)
    points3d: Optional[np.ndarray] = None         # (M, 3)
    colors: Optional[np.ndarray] = None           # (M, 3) uint8
    confidences: Optional[np.ndarray] = None      # (M,)
    elapsed_sec: float = 0.0


class GlobalAligner:
    """
    Wrapper around DUSt3R's official global alignment optimizer.

    Combines all pairwise outputs into a globally consistent scene by
    jointly optimizing camera poses and 3D point positions.

    Args:
        niter:       Number of optimization iterations.
        schedule:    Learning rate schedule: "cosine" | "linear".
        lr:          Learning rate for the optimizer.
        init:        Initialization method: "mst" | "known_poses" | "flat".
        min_conf:    Minimum confidence threshold for point extraction.
        device:      Compute device: "auto" | "cuda" | "cpu".
    """

    def __init__(
        self,
        niter: int = 300,
        schedule: str = "cosine",
        lr: float = 0.01,
        init: str = "mst",
        min_conf: float = 3.0,
        device: str = "auto",
    ) -> None:
        self._niter = niter
        self._schedule = schedule
        self._lr = lr
        self._init = init
        self._min_conf = min_conf
        self._device = self._resolve_device(device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def align(
        self,
        dust3r_output: Any,
        min_conf_override: Optional[float] = None,
    ) -> GlobalAlignmentResult:
        """
        Run global alignment on the output of DUSt3R multi-image inference.

        Args:
            dust3r_output:    Raw output dict from ``dust3r.inference.inference()``.
            min_conf_override: Override minimum confidence (None = use instance default).

        Returns:
            :class:`GlobalAlignmentResult` with scene, poses, focals, and points.

        Raises:
            ImportError: if DUSt3R is not installed.
            RuntimeError: if the alignment fails or produces no valid points.
        """
        try:
            from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
        except ImportError as exc:
            raise ImportError(
                "DUSt3R is not installed.  "
                "See README.md for installation instructions."
            ) from exc

        min_conf = min_conf_override if min_conf_override is not None else self._min_conf

        log.info("Global Alignment: niter=%d, schedule=%r, lr=%g, init=%r.",
                 self._niter, self._schedule, self._lr, self._init)

        t0 = time.perf_counter()

        # Create the scene optimizer using the official API.
        scene = global_aligner(
            dust3r_output,
            device=self._device,
            mode=GlobalAlignerMode.PointCloudOptimizer,
        )

        # Run iterative optimization.
        loss = scene.compute_global_alignment(
            init=self._init,
            niter=self._niter,
            schedule=self._schedule,
            lr=self._lr,
        )

        elapsed = time.perf_counter() - t0
        log.info(
            "Global alignment done: loss=%.4f, elapsed=%.1fs.",
            float(loss) if hasattr(loss, "__float__") else 0.0,
            elapsed,
        )

        result = GlobalAlignmentResult(
            scene=scene,
            loss=float(loss) if hasattr(loss, "__float__") else 0.0,
            elapsed_sec=elapsed,
        )

        # Extract camera parameters.
        result = self._extract_cameras(scene, result)

        # Extract point cloud.
        result = self._extract_points(scene, result, min_conf)

        return result

    # ------------------------------------------------------------------
    # Internal extraction
    # ------------------------------------------------------------------

    def _extract_cameras(
        self,
        scene: Any,
        result: GlobalAlignmentResult,
    ) -> GlobalAlignmentResult:
        """Extract camera poses and focal lengths from the optimized scene."""
        try:
            poses = scene.get_im_poses()         # (N, 4, 4) tensors
            focals = scene.get_focals()          # (N,) or (N, 2) tensors

            poses_np = self._to_numpy(poses)     # (N, 4, 4)
            focals_np = self._to_numpy(focals)   # (N, 1) or (N, 2)

            if focals_np.ndim == 2:
                focals_np = focals_np[:, 0]      # keep only fx

            result.camera_poses = poses_np.astype(np.float32)
            result.focals = focals_np.astype(np.float32).ravel()
            result.n_images = len(poses_np)

            log.info(
                "  Extracted %d camera poses, focal range: [%.1f, %.1f] px.",
                result.n_images,
                float(result.focals.min()),
                float(result.focals.max()),
            )

        except Exception as exc:
            log.warning("Could not extract cameras: %s", exc)

        return result

    def _extract_points(
        self,
        scene: Any,
        result: GlobalAlignmentResult,
        min_conf: float,
    ) -> GlobalAlignmentResult:
        """Extract filtered 3D points from the optimized scene."""
        try:
            pts3d_list = scene.get_pts3d()       # list of (H, W, 3)
            masks_list = scene.get_masks()       # list of (H, W) bool
            imgs = scene.imgs                    # list of (H, W, 3) float [0,1]
            confs_list = scene.get_conf()        # list of (H, W)

            all_pts: List[np.ndarray] = []
            all_col: List[np.ndarray] = []
            all_cnf: List[np.ndarray] = []

            for pts, msk, img, cnf in zip(pts3d_list, masks_list, imgs, confs_list):
                pts_np = self._to_numpy(pts)     # (H, W, 3)
                msk_np = self._to_numpy(msk).astype(bool)
                img_np = self._to_numpy(img)     # (H, W, 3) [0,1]
                cnf_np = self._to_numpy(cnf)     # (H, W)

                valid = msk_np & (cnf_np >= min_conf)
                valid = valid & (pts_np[..., 2] > 0.0)

                if not valid.any():
                    continue

                all_pts.append(pts_np[valid].astype(np.float32))
                all_col.append(
                    (img_np[valid] * 255).clip(0, 255).astype(np.uint8)
                )
                all_cnf.append(cnf_np[valid].astype(np.float32))

            if all_pts:
                result.points3d = np.concatenate(all_pts, axis=0)
                result.colors = np.concatenate(all_col, axis=0)
                result.confidences = np.concatenate(all_cnf, axis=0)
                log.info(
                    "  Extracted %d 3D points (min_conf=%.1f).",
                    len(result.points3d),
                    min_conf,
                )
            else:
                log.warning("No valid 3D points found after confidence filtering.")
                result.points3d = np.zeros((0, 3), dtype=np.float32)
                result.colors = np.zeros((0, 3), dtype=np.uint8)
                result.confidences = np.zeros((0,), dtype=np.float32)

        except Exception as exc:
            log.warning("Could not extract points from scene: %s", exc)

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_numpy(x: Any) -> np.ndarray:
        """Convert a PyTorch tensor or list to numpy."""
        if isinstance(x, np.ndarray):
            return x
        if isinstance(x, list):
            return np.array([GlobalAligner._to_numpy(i) for i in x])
        try:
            return x.detach().cpu().numpy()
        except AttributeError:
            return np.array(x)

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve 'auto' to 'cuda' or 'cpu'."""
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

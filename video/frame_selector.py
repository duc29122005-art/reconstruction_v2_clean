"""
FrameSelector — select a diverse subset of frames based on head-pose angle.

The selector bins frames by yaw angle and picks the highest-quality
frame(s) per bin, ensuring the selected set covers a wide angular range
for better 3D reconstruction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class SelectedFrame:
    """
    A frame that has passed quality filtering and been selected for 3D reconstruction.

    Attributes:
        frame_idx:    Index in the source video.
        timestamp_ms: Frame timestamp in milliseconds.
        image:        Cropped/aligned face image (H, W, 3) uint8.
        yaw:          Head yaw angle in degrees.
        pitch:        Head pitch angle in degrees.
        roll:         Head roll angle in degrees.
        quality:      Quality score (higher = better, used for bin selection).
        source:       Source video file path.
        bbox:         Expanded bounding box [x1, y1, x2, y2] in original image coords.
    """

    frame_idx: int
    timestamp_ms: float
    image: np.ndarray
    yaw: float
    pitch: float
    roll: float
    quality: float
    source: str = ""
    bbox: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def pose(self) -> Tuple[float, float, float]:
        """Return (pitch, yaw, roll) tuple."""
        return self.pitch, self.yaw, self.roll


class FrameSelector:
    """
    Select a diverse set of frames for 3D reconstruction based on head-pose diversity.

    Frames are bucketed into yaw-angle bins.  Within each bin, frames are ranked
    by quality score and the top-N are kept.  The final selection is deduplicated
    by minimum angular distance.

    Args:
        target_yaws_deg:    Target yaw angles that define the bin centers.
        min_yaw_diff_deg:   Minimum yaw difference between adjacent selected frames.
        max_frames_per_bin: Maximum frames to keep per yaw bin.
        max_total_frames:   Hard cap on total selected frames.
    """

    def __init__(
        self,
        target_yaws_deg: Optional[List[float]] = None,
        min_yaw_diff_deg: float = 10.0,
        max_frames_per_bin: int = 3,
        max_total_frames: int = 40,
    ) -> None:
        if target_yaws_deg is None:
            target_yaws_deg = [-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90]

        self._target_yaws = sorted(float(y) for y in target_yaws_deg)
        self._min_yaw_diff = float(min_yaw_diff_deg)
        self._max_per_bin = max(1, max_frames_per_bin)
        self._max_total = max(1, max_total_frames)

        # Compute bin boundaries as midpoints between adjacent target yaws.
        self._bin_bounds = self._compute_bin_bounds(self._target_yaws)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(
        self,
        candidates: List[SelectedFrame],
    ) -> List[SelectedFrame]:
        """
        Select the most diverse and highest-quality frames from *candidates*.

        Args:
            candidates: List of candidate :class:`SelectedFrame` objects that have
                        already passed quality filtering.

        Returns:
            Sorted (by yaw) list of selected :class:`SelectedFrame` objects.
        """
        if not candidates:
            log.warning("FrameSelector received empty candidate list.")
            return []

        log.info("Selecting frames from %d candidates.", len(candidates))

        # Step 1: assign each candidate to its nearest yaw bin.
        bins: Dict[int, List[SelectedFrame]] = {
            i: [] for i in range(len(self._target_yaws))
        }
        for frame in candidates:
            bin_idx = self._find_bin(frame.yaw)
            bins[bin_idx].append(frame)

        # Step 2: within each bin, keep top-N by quality.
        selected: List[SelectedFrame] = []
        for bin_idx, bin_frames in bins.items():
            if not bin_frames:
                continue
            bin_frames_sorted = sorted(bin_frames, key=lambda f: f.quality, reverse=True)
            taken = bin_frames_sorted[: self._max_per_bin]
            selected.extend(taken)
            log.debug(
                "  Bin yaw=%.0f deg: %d candidates -> kept %d.",
                self._target_yaws[bin_idx],
                len(bin_frames),
                len(taken),
            )

        # Step 3: deduplicate by minimum yaw distance.
        selected = self._deduplicate_by_angle(selected)

        # Step 4: cap total count, keeping best quality.
        if len(selected) > self._max_total:
            selected = sorted(selected, key=lambda f: f.quality, reverse=True)
            selected = selected[: self._max_total]

        # Sort by yaw for intuitive ordering.
        selected = sorted(selected, key=lambda f: f.yaw)

        log.info(
            "Selected %d frames | yaw range: [%.0f°, %.0f°].",
            len(selected),
            selected[0].yaw if selected else 0,
            selected[-1].yaw if selected else 0,
        )
        return selected

    def get_yaw_coverage(self, selected: List[SelectedFrame]) -> Dict[str, float]:
        """
        Compute yaw coverage statistics for the selected frames.

        Returns:
            Dict with keys: min_yaw, max_yaw, n_frames, coverage_deg.
        """
        if not selected:
            return {"min_yaw": 0.0, "max_yaw": 0.0, "n_frames": 0, "coverage_deg": 0.0}
        yaws = [f.yaw for f in selected]
        return {
            "min_yaw": float(min(yaws)),
            "max_yaw": float(max(yaws)),
            "n_frames": len(selected),
            "coverage_deg": float(max(yaws) - min(yaws)),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_bin_bounds(target_yaws: List[float]) -> List[Tuple[float, float]]:
        """Compute (lower, upper) boundaries for each yaw bin."""
        bounds: List[Tuple[float, float]] = []
        for i, yaw in enumerate(target_yaws):
            lo = (target_yaws[i - 1] + yaw) / 2.0 if i > 0 else -math.inf
            hi = (yaw + target_yaws[i + 1]) / 2.0 if i < len(target_yaws) - 1 else math.inf
            bounds.append((lo, hi))
        return bounds

    def _find_bin(self, yaw: float) -> int:
        """Return the index of the target-yaw bin closest to *yaw*."""
        best_idx = 0
        best_dist = math.inf
        for i, target_yaw in enumerate(self._target_yaws):
            dist = abs(yaw - target_yaw)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    def _deduplicate_by_angle(
        self,
        frames: List[SelectedFrame],
    ) -> List[SelectedFrame]:
        """
        Remove frames that are too close in yaw angle to an already-selected frame.

        Keeps the highest-quality frame when two are within *min_yaw_diff*.
        """
        if not frames:
            return []

        # Sort by quality descending so we greedily keep best frames.
        sorted_frames = sorted(frames, key=lambda f: f.quality, reverse=True)

        kept: List[SelectedFrame] = []
        for candidate in sorted_frames:
            too_close = any(
                abs(candidate.yaw - kept_frame.yaw) < self._min_yaw_diff
                for kept_frame in kept
            )
            if not too_close:
                kept.append(candidate)

        return kept

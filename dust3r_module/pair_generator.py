"""
PairGenerator — generate image pairs for DUSt3R pairwise reconstruction.

DUSt3R processes pairs of images at a time.  The quality of the final 3D
reconstruction depends on selecting pairs with sufficient baseline (different
viewpoints) but not too much appearance change.

Strategy:
- Only pair frames that differ by at least *min_angle_diff* degrees in yaw.
- Optionally apply a complete or windowed scene graph.
- Respect a maximum pair count to keep inference tractable.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from video.frame_selector import SelectedFrame

log = get_logger(__name__)


@dataclass
class FramePair:
    """
    A pair of selected frames to be processed by DUSt3R.

    Attributes:
        frame_a:    First selected frame.
        frame_b:    Second selected frame.
        yaw_diff:   Absolute yaw angle difference between the two frames (degrees).
        pair_index: Sequential index of this pair.
    """

    frame_a: SelectedFrame
    frame_b: SelectedFrame
    yaw_diff: float
    pair_index: int = 0

    @property
    def image_a(self) -> np.ndarray:
        """RGB image of frame A (converted from BGR)."""
        import cv2
        return cv2.cvtColor(self.frame_a.image, cv2.COLOR_BGR2RGB)

    @property
    def image_b(self) -> np.ndarray:
        """RGB image of frame B (converted from BGR)."""
        import cv2
        return cv2.cvtColor(self.frame_b.image, cv2.COLOR_BGR2RGB)


class PairGenerator:
    """
    Generate frame pairs for DUSt3R multi-view reconstruction.

    Supports three scene-graph modes (matching DUSt3R's own terminology):

    - **complete**: all N*(N-1)/2 unique pairs.  Best coverage, most expensive.
    - **swin**: sliding window — each frame is paired with its K nearest neighbors.
    - **oneref**: all frames paired against the first (reference) frame.

    Args:
        min_angle_diff:  Minimum yaw difference between frames in a pair (degrees).
                         Prevents pairing nearly-identical views.
        max_pairs:       Maximum number of pairs to emit.  Excess pairs are sampled
                         to preserve angular diversity.
        scene_graph:     Pairing strategy: "complete" | "swin" | "oneref".
        window_size:     Window size for "swin" mode (default 5).
    """

    def __init__(
        self,
        min_angle_diff: float = 10.0,
        max_pairs: int = 60,
        scene_graph: str = "complete",
        window_size: int = 5,
    ) -> None:
        if scene_graph not in ("complete", "swin", "oneref"):
            raise ValueError(
                f"scene_graph must be 'complete', 'swin', or 'oneref', "
                f"got {scene_graph!r}."
            )
        self._min_angle_diff = float(min_angle_diff)
        self._max_pairs = max(1, max_pairs)
        self._scene_graph = scene_graph
        self._window_size = max(2, window_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        frames: List[SelectedFrame],
    ) -> List[FramePair]:
        """
        Generate pairs from *frames* according to the configured scene graph.

        Args:
            frames: Selected frames (output of :class:`~video.frame_selector.FrameSelector`).

        Returns:
            List of :class:`FramePair` objects, length ≤ *max_pairs*.

        Raises:
            ValueError: if fewer than 2 frames are provided.
        """
        if len(frames) < 2:
            raise ValueError(
                f"Need at least 2 frames to generate pairs, got {len(frames)}."
            )

        log.info(
            "Generating pairs: n_frames=%d, scene_graph=%r, min_angle_diff=%.1f°, "
            "max_pairs=%d.",
            len(frames),
            self._scene_graph,
            self._min_angle_diff,
            self._max_pairs,
        )

        # Generate candidate index pairs.
        if self._scene_graph == "complete":
            candidate_indices = list(itertools.combinations(range(len(frames)), 2))
        elif self._scene_graph == "swin":
            candidate_indices = self._sliding_window_pairs(len(frames))
        else:  # oneref
            candidate_indices = [(0, i) for i in range(1, len(frames))]

        # Filter by angle difference.
        valid_pairs: List[FramePair] = []
        for i, j in candidate_indices:
            fa, fb = frames[i], frames[j]
            angle_diff = abs(fa.yaw - fb.yaw)
            if angle_diff < self._min_angle_diff:
                continue
            valid_pairs.append(
                FramePair(frame_a=fa, frame_b=fb, yaw_diff=angle_diff)
            )

        log.info(
            "  %d valid pairs before capping (from %d candidates).",
            len(valid_pairs),
            len(candidate_indices),
        )

        # Cap and assign indices.
        final_pairs = self._sample_pairs(valid_pairs, self._max_pairs)
        for idx, pair in enumerate(final_pairs):
            pair.pair_index = idx

        log.info("Generated %d pairs.", len(final_pairs))
        return final_pairs

    def generate_from_dual(
        self,
        frames_a: List[SelectedFrame],
        frames_b: List[SelectedFrame],
    ) -> List[FramePair]:
        """
        Generate pairs from dual-camera selected frames.

        Creates cross-camera pairs (frame from camera A × frame from camera B)
        in addition to within-camera pairs.

        Args:
            frames_a: Selected frames from camera A.
            frames_b: Selected frames from camera B.

        Returns:
            Combined list of :class:`FramePair` objects.
        """
        all_frames = frames_a + frames_b
        within_pairs = self.generate(all_frames)

        # Cross-camera pairs: each frame from A is paired with each from B.
        cross_pairs: List[FramePair] = []
        for fa in frames_a:
            for fb in frames_b:
                angle_diff = abs(fa.yaw - fb.yaw)
                if angle_diff >= self._min_angle_diff:
                    cross_pairs.append(
                        FramePair(frame_a=fa, frame_b=fb, yaw_diff=angle_diff)
                    )

        # Merge and cap.
        combined = within_pairs + cross_pairs
        combined = self._sample_pairs(combined, self._max_pairs)
        for idx, pair in enumerate(combined):
            pair.pair_index = idx

        log.info(
            "Dual-camera pairs: %d within + %d cross = %d total.",
            len(within_pairs),
            len(cross_pairs),
            len(combined),
        )
        return combined

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sliding_window_pairs(self, n: int) -> List[Tuple[int, int]]:
        """Generate sliding-window pairs for *n* frames."""
        pairs = []
        for i in range(n):
            for j in range(i + 1, min(i + self._window_size + 1, n)):
                pairs.append((i, j))
        return pairs

    @staticmethod
    def _sample_pairs(
        pairs: List[FramePair],
        max_pairs: int,
    ) -> List[FramePair]:
        """
        Sample at most *max_pairs* from *pairs*, prioritizing angular diversity.

        Sorts by yaw_diff descending (widest baselines first) so that large-angle
        pairs are prioritized when truncating.
        """
        if len(pairs) <= max_pairs:
            return pairs

        # Keep the pairs with the largest yaw differences first.
        sorted_pairs = sorted(pairs, key=lambda p: p.yaw_diff, reverse=True)
        return sorted_pairs[:max_pairs]

"""
VideoSynchronizer — align two videos from separate cameras by timestamp.

The synchronizer finds pairs of frames whose timestamps differ by at most
*max_offset_ms* milliseconds, suitable for stereo-like reconstruction where
both cameras captured the subject at nearly the same moment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from video.video_loader import VideoLoader, VideoInfo
from video.extract_frames import FrameExtractor, FrameData

log = get_logger(__name__)


@dataclass
class SyncedFramePair:
    """
    A pair of temporally synchronized frames from two cameras.

    Attributes:
        frame_a:          Frame from camera A.
        frame_b:          Frame from camera B.
        timestamp_ms_a:   Timestamp of frame A in milliseconds.
        timestamp_ms_b:   Timestamp of frame B in milliseconds.
        offset_ms:        Actual timestamp difference |A - B| in milliseconds.
    """

    frame_a: FrameData
    frame_b: FrameData

    @property
    def timestamp_ms_a(self) -> float:
        return self.frame_a.timestamp_ms

    @property
    def timestamp_ms_b(self) -> float:
        return self.frame_b.timestamp_ms

    @property
    def offset_ms(self) -> float:
        return abs(self.timestamp_ms_a - self.timestamp_ms_b)


class VideoSynchronizer:
    """
    Synchronize two video streams from fixed dual cameras.

    The synchronizer assumes:
    - Both cameras recorded the scene simultaneously (or nearly so).
    - A small timestamp offset (≤30 ms by default) exists between them.
    - The subject is roughly stationary during the recording.

    The algorithm:
    1. Extract frames from both videos at the same target FPS.
    2. For each frame in video A, find the closest-timestamp frame in video B.
    3. Accept the pair if the offset is ≤ *max_offset_ms*.

    Args:
        target_fps:    Frame-extraction rate for both videos.
        max_offset_ms: Maximum allowed timestamp difference between paired frames.
        max_frames:    Maximum frames to extract from each video.
    """

    def __init__(
        self,
        target_fps: int = 10,
        max_offset_ms: float = 30.0,
        max_frames: int = 200,
    ) -> None:
        self._fps = target_fps
        self._max_offset = float(max_offset_ms)
        self._max_frames = max_frames
        self._extractor = FrameExtractor(target_fps=target_fps, max_frames=max_frames)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def synchronize(
        self,
        loader_a: VideoLoader,
        loader_b: VideoLoader,
        time_offset_ms: float = 0.0,
    ) -> List[SyncedFramePair]:
        """
        Synchronize two video streams and return matched frame pairs.

        Args:
            loader_a:       :class:`VideoLoader` for camera A.
            loader_b:       :class:`VideoLoader` for camera B.
            time_offset_ms: Known clock offset (camera B timestamp − camera A timestamp).
                            Pass 0 to let the method estimate it automatically.

        Returns:
            List of :class:`SyncedFramePair` objects ordered by camera-A timestamp.

        Raises:
            RuntimeError: if fewer than 2 synchronized pairs are found.
        """
        log.info("Synchronizing dual-camera videos.")
        log.info("  Camera A: %s", loader_a.path.name)
        log.info("  Camera B: %s", loader_b.path.name)

        frames_a = self._extractor.extract(loader_a)
        frames_b = self._extractor.extract(loader_b)

        if not frames_a:
            raise RuntimeError("Camera A produced no frames after extraction.")
        if not frames_b:
            raise RuntimeError("Camera B produced no frames after extraction.")

        log.info(
            "  Extracted %d frames from A, %d from B.",
            len(frames_a),
            len(frames_b),
        )

        # Estimate time offset if not provided.
        if time_offset_ms == 0.0:
            time_offset_ms = self._estimate_offset(frames_a, frames_b)
            log.info(
                "  Estimated time offset (B - A): %.1f ms.", time_offset_ms
            )
        else:
            log.info("  Using provided time offset: %.1f ms.", time_offset_ms)

        # Apply offset correction to camera-B timestamps.
        corrected_b_ts = [
            f.timestamp_ms - time_offset_ms for f in frames_b
        ]

        pairs = self._match_frames(frames_a, frames_b, corrected_b_ts)

        if len(pairs) < 2:
            raise RuntimeError(
                f"Synchronization produced only {len(pairs)} pair(s). "
                f"Check that both videos cover the same time window and "
                f"max_offset_ms={self._max_offset} is appropriate."
            )

        log.info(
            "Synchronized %d pairs | mean offset: %.1f ms.",
            len(pairs),
            np.mean([p.offset_ms for p in pairs]),
        )
        return pairs

    def synchronize_by_content(
        self,
        loader_a: VideoLoader,
        loader_b: VideoLoader,
    ) -> Tuple[List[SyncedFramePair], float]:
        """
        Synchronize by maximizing cross-correlation between mean frame brightness.

        More robust than pure timestamp sync when the cameras have different
        internal clocks.  Falls back to pure timestamp sync if correlation fails.

        Args:
            loader_a: :class:`VideoLoader` for camera A.
            loader_b: :class:`VideoLoader` for camera B.

        Returns:
            Tuple of (pairs list, estimated_offset_ms).
        """
        log.info("Synchronizing by content correlation.")
        frames_a = self._extractor.extract(loader_a)
        frames_b = self._extractor.extract(loader_b)

        estimated_offset = self._estimate_offset_by_correlation(frames_a, frames_b)
        log.info("  Content-based estimated offset: %.1f ms.", estimated_offset)

        pairs = self._match_frames(
            frames_a,
            frames_b,
            [f.timestamp_ms - estimated_offset for f in frames_b],
        )
        return pairs, estimated_offset

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _estimate_offset(
        self,
        frames_a: List[FrameData],
        frames_b: List[FrameData],
    ) -> float:
        """
        Naively estimate the clock offset by aligning the midpoints of both streams.

        Good enough when both recordings started at approximately the same time.
        """
        mid_a = frames_a[len(frames_a) // 2].timestamp_ms
        mid_b = frames_b[len(frames_b) // 2].timestamp_ms
        return float(mid_b - mid_a)

    def _estimate_offset_by_correlation(
        self,
        frames_a: List[FrameData],
        frames_b: List[FrameData],
    ) -> float:
        """
        Estimate offset via normalized cross-correlation of mean luminance signals.

        The offset in frames is converted to milliseconds using the target FPS.
        """
        import cv2 as _cv2

        def _brightness_signal(frames: List[FrameData]) -> np.ndarray:
            values = []
            for fd in frames:
                gray = _cv2.cvtColor(fd.image, _cv2.COLOR_BGR2GRAY)
                values.append(float(gray.mean()))
            return np.array(values, dtype=np.float64)

        sig_a = _brightness_signal(frames_a)
        sig_b = _brightness_signal(frames_b)

        # Zero-mean normalize.
        sig_a -= sig_a.mean()
        sig_b -= sig_b.mean()
        norm_a = np.linalg.norm(sig_a)
        norm_b = np.linalg.norm(sig_b)
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        sig_a /= norm_a
        sig_b /= norm_b

        correlation = np.correlate(sig_a, sig_b, mode="full")
        lag = int(np.argmax(correlation)) - (len(sig_b) - 1)

        frame_duration_ms = 1000.0 / self._fps
        return float(lag * frame_duration_ms)

    def _match_frames(
        self,
        frames_a: List[FrameData],
        frames_b: List[FrameData],
        corrected_b_timestamps: List[float],
    ) -> List[SyncedFramePair]:
        """
        Greedy nearest-neighbor matching: for each A frame, find closest B frame.

        Each B frame is used at most once.
        """
        used_b: set[int] = set()
        pairs: List[SyncedFramePair] = []

        for fd_a in frames_a:
            best_idx = -1
            best_diff = self._max_offset + 1.0

            for j, (fd_b, ts_b_corr) in enumerate(
                zip(frames_b, corrected_b_timestamps)
            ):
                if j in used_b:
                    continue
                diff = abs(fd_a.timestamp_ms - ts_b_corr)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = j

            if best_idx >= 0 and best_diff <= self._max_offset:
                used_b.add(best_idx)
                # Preserve original timestamp in frame_b for downstream use.
                pairs.append(SyncedFramePair(frame_a=fd_a, frame_b=frames_b[best_idx]))

        return pairs

"""
FrameExtractor — extract frames from a video at a specified rate.

Frames are returned as FrameData objects that carry the image, its
frame index in the source video, and its wall-clock timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path

import cv2
import numpy as np

from utils.logger import get_logger
from video.video_loader import VideoLoader

log = get_logger(__name__)

VALID_FPS: frozenset[int] = frozenset({1, 2, 5, 10, 15, 20, 25, 30})


@dataclass
class FrameData:
    """
    Container for a single extracted frame.

    Attributes:
        frame_idx:    Original frame index in the source video (0-based).
        timestamp_ms: Timestamp of the frame in milliseconds.
        image:        BGR image as a (H, W, 3) uint8 numpy array.
        source:       Source video file path (for dual-camera identification).
    """

    frame_idx: int
    timestamp_ms: float
    image: np.ndarray
    source: str = ""

    @property
    def timestamp_sec(self) -> float:
        """Timestamp in seconds."""
        return self.timestamp_ms / 1000.0


class FrameExtractor:
    """
    Extract frames from a :class:`~video.video_loader.VideoLoader` at a target FPS.

    The extractor calculates the frame step needed to achieve approximately
    the requested output frame rate without re-encoding.

    Example::

        loader = VideoLoader("video.mp4")
        extractor = FrameExtractor(target_fps=10, max_frames=150)
        frames = extractor.extract(loader)
        print(f"Extracted {len(frames)} frames")

    Args:
        target_fps:  Desired output frame rate.  Must be ≤ source video FPS.
                     Supported values: 1, 2, 5, 10, 15, 20, 25, 30.
        max_frames:  Maximum number of frames to extract (0 = no limit).
    """

    def __init__(
        self,
        target_fps: int = 10,
        max_frames: int = 200,
    ) -> None:
        if target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {target_fps}.")
        self._target_fps = target_fps
        self._max_frames = max_frames

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        loader: VideoLoader,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
    ) -> List[FrameData]:
        """
        Extract frames from *loader*.

        Args:
            loader:    Opened :class:`VideoLoader` instance.
            start_sec: Start time in seconds (default 0).
            end_sec:   End time in seconds (None = until end of video).

        Returns:
            List of :class:`FrameData` objects in temporal order.
        """
        info = loader.info
        src_fps = info.fps
        if src_fps <= 0:
            src_fps = 25.0

        # Compute frame step to approximate the target FPS.
        step = max(1, int(round(src_fps / self._target_fps)))

        start_frame = max(0, int(start_sec * src_fps))
        end_frame: Optional[int] = (
            int(end_sec * src_fps) if end_sec is not None else None
        )

        log.info(
            "Extracting frames: target_fps=%d, src_fps=%.1f, step=%d, "
            "start=%d, end=%s, max=%d",
            self._target_fps,
            src_fps,
            step,
            start_frame,
            end_frame,
            self._max_frames,
        )

        frames: List[FrameData] = []

        for frame_idx, image in loader.iter_frames(
            start_frame=start_frame,
            end_frame=end_frame,
            step=step,
        ):
            # Save extracted frame to disk for debugging / audit.
            try:
                frames_dir = Path("data/frames")
                frames_dir.mkdir(parents=True, exist_ok=True)
                src_stem = Path(loader.path).stem
                frame_fname = f"{src_stem}_frame{frame_idx:06d}.png"
                _ = cv2.imwrite(str(frames_dir / frame_fname), image)
            except Exception:
                log.debug("Failed to write extracted frame %d to disk.", frame_idx)
            timestamp_ms = loader.get_frame_timestamp_ms(frame_idx)
            frames.append(
                FrameData(
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    image=image,
                    source=str(loader.path),
                )
            )

            if self._max_frames > 0 and len(frames) >= self._max_frames:
                log.info("  Reached max_frames=%d, stopping extraction.", self._max_frames)
                break

        log.info(
            "Extracted %d frames from %s.",
            len(frames),
            loader.path.name,
        )
        return frames

    def extract_at_timestamps(
        self,
        loader: VideoLoader,
        timestamps_ms: List[float],
    ) -> List[FrameData]:
        """
        Extract specific frames by their timestamps.

        Useful for dual-camera synchronized extraction where exact timestamps
        are precomputed by :class:`~video.sync_video.VideoSynchronizer`.

        Args:
            loader:          Opened :class:`VideoLoader` instance.
            timestamps_ms:   List of desired timestamps in milliseconds.

        Returns:
            List of :class:`FrameData` objects (one per timestamp, in order).
            Frames that cannot be read are skipped with a warning.
        """
        src_fps = loader.info.fps or 25.0
        frames: List[FrameData] = []

        log.info(
            "Extracting %d specific frames from %s.",
            len(timestamps_ms),
            loader.path.name,
        )

        for ts_ms in timestamps_ms:
            frame_idx = int(round(ts_ms / 1000.0 * src_fps))
            frame_idx = max(0, min(frame_idx, loader.info.total_frames - 1))
            image = loader.read_frame(frame_idx)

            if image is None:
                log.warning(
                    "Could not read frame %d (ts=%.1f ms) from %s.",
                    frame_idx,
                    ts_ms,
                    loader.path.name,
                )
                continue

            frames.append(
                FrameData(
                    frame_idx=frame_idx,
                    timestamp_ms=ts_ms,
                    image=image,
                    source=str(loader.path),
                )
            )

        log.info("  Got %d / %d frames.", len(frames), len(timestamps_ms))
        return frames

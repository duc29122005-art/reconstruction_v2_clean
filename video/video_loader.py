"""
VideoLoader — open and inspect video files.

Supports: mp4, avi, mov, mkv (any container that OpenCV/FFmpeg can decode).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

import cv2

from utils.logger import get_logger

log = get_logger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}
)


@dataclass(frozen=True)
class VideoInfo:
    """Metadata for a video file."""

    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    codec: str

    def __str__(self) -> str:
        return (
            f"VideoInfo(path={os.path.basename(self.path)!r}, "
            f"{self.width}×{self.height} @ {self.fps:.2f} fps, "
            f"{self.total_frames} frames, {self.duration_sec:.1f}s, "
            f"codec={self.codec!r})"
        )


class VideoLoader:
    """
    Open a video file and expose its metadata and frame iterator.

    Example::

        loader = VideoLoader("face.mp4")
        info = loader.info
        for frame_idx, frame in loader.iter_frames():
            process(frame)
        loader.close()

    The class also implements the context-manager protocol::

        with VideoLoader("face.mp4") as loader:
            for idx, frame in loader.iter_frames():
                ...
    """

    def __init__(self, path: str) -> None:
        """
        Open *path* for reading.

        Args:
            path: Absolute or relative path to the video file.

        Raises:
            FileNotFoundError: if the file does not exist.
            ValueError: if the file extension is not supported.
            RuntimeError: if OpenCV cannot open the file.
        """
        self._path = Path(path).resolve()

        if not self._path.exists():
            raise FileNotFoundError(f"Video file not found: {self._path}")

        if self._path.suffix.lower() not in {e.lower() for e in SUPPORTED_EXTENSIONS}:
            raise ValueError(
                f"Unsupported video format: {self._path.suffix!r}. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        log.info("Loading video: %s", self._path)
        self._cap = cv2.VideoCapture(str(self._path))

        if not self._cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {self._path}")

        self._info = self._read_info()
        log.info("  %s", self._info)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def info(self) -> VideoInfo:
        """Return :class:`VideoInfo` metadata for this video."""
        return self._info

    @property
    def path(self) -> Path:
        """Return the resolved path to the video file."""
        return self._path

    # ------------------------------------------------------------------
    # Frame iteration
    # ------------------------------------------------------------------

    def iter_frames(
        self,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
    ) -> Iterator[tuple[int, cv2.Mat]]:
        """
        Iterate over frames in the video.

        Args:
            start_frame: First frame index to yield (0-based, inclusive).
            end_frame:   Last frame index to yield (exclusive).  None = end of video.
            step:        Frame step (1 = every frame, 2 = every other frame, etc.).

        Yields:
            Tuple of (frame_index, BGR image as numpy array).

        Raises:
            RuntimeError: if the video capture was already closed.
        """
        if not self._cap.isOpened():
            raise RuntimeError("VideoLoader has been closed.")

        total = self._info.total_frames
        end = total if end_frame is None else min(end_frame, total)

        if start_frame > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

        frame_idx = start_frame
        while frame_idx < end:
            ret, frame = self._cap.read()
            if not ret:
                log.debug("End of video stream at frame %d.", frame_idx)
                break

            if (frame_idx - start_frame) % step == 0:
                yield frame_idx, frame

            frame_idx += 1

        # Reset position
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)

    def read_frame(self, frame_index: int) -> Optional[cv2.Mat]:
        """
        Read a single frame by index.

        Args:
            frame_index: 0-based frame index.

        Returns:
            BGR image array, or None if the frame cannot be read.
        """
        if not self._cap.isOpened():
            return None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
        ret, frame = self._cap.read()
        return frame if ret else None

    def get_frame_timestamp_ms(self, frame_index: int) -> float:
        """
        Return the timestamp of a frame in milliseconds.

        Args:
            frame_index: 0-based frame index.

        Returns:
            Timestamp in milliseconds.
        """
        return frame_index / self._info.fps * 1000.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release the underlying video capture resource."""
        if self._cap.isOpened():
            self._cap.release()
            log.debug("Released video capture: %s", self._path.name)

    def __enter__(self) -> "VideoLoader":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"VideoLoader({str(self._path)!r})"

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _read_info(self) -> VideoInfo:
        """Extract metadata from the opened capture object."""
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0.0
        fourcc_int = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(
            chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)
        ).strip()

        return VideoInfo(
            path=str(self._path),
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
            codec=codec,
        )

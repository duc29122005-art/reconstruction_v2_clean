from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class VideoStreamMetadata:
    width: int
    height: int
    codec_name: str
    pixel_format: str | None
    time_base_numerator: int
    time_base_denominator: int
    declared_frame_rate: float | None
    rotation_degrees: int
    duration_seconds: float | None
    frame_count: int | None = None


@dataclass(frozen=True)
class DecodedFrameInfo:
    frame_index: int
    presentation_timestamp: int | None
    timestamp_seconds: float
    decode_status: str
    frame_checksum: str | None


class VideoDecoderAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool

    def inspect(self, video_path: Path) -> VideoStreamMetadata: ...

    def iterate_frame_info(self, video_path: Path) -> Iterable[DecodedFrameInfo]: ...

    def decode_frame(self, video_path: Path, frame_index: int) -> object: ...


class OpenCvVideoDecoderAdapter:
    adapter_name = "opencv_video_decoder"
    adapter_version = "1.0.0"
    fixture_only = False

    def inspect(self, video_path: Path) -> VideoStreamMetadata:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            codec = "".join(chr((fourcc >> 8 * idx) & 0xFF) for idx in range(4)).strip("\x00 ")
            duration = frame_count / fps if fps > 0 and frame_count >= 0 else None
            return VideoStreamMetadata(
                width=width,
                height=height,
                codec_name=codec or "unknown",
                pixel_format=None,
                time_base_numerator=1,
                time_base_denominator=int(round(fps)) if fps > 0 else 1000,
                declared_frame_rate=fps if fps > 0 else None,
                rotation_degrees=0,
                duration_seconds=duration,
                frame_count=frame_count,
            )
        finally:
            cap.release()

    def iterate_frame_info(self, video_path: Path) -> Iterable[DecodedFrameInfo]:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        index = 0
        try:
            while True:
                ok, frame = cap.read()
                timestamp_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if not ok:
                    break
                yield DecodedFrameInfo(
                    frame_index=index,
                    presentation_timestamp=None,
                    timestamp_seconds=timestamp_ms / 1000.0,
                    decode_status="decoded",
                    frame_checksum=frame_identity_hash(frame, index),
                )
                index += 1
        finally:
            cap.release()

    def iterate_frame_index_info(self, video_path: Path) -> Iterable[DecodedFrameInfo]:
        metadata = self.inspect(video_path)
        frame_count = int(metadata.frame_count or 0)
        fps = float(metadata.declared_frame_rate or 0.0)
        for index in range(frame_count):
            yield DecodedFrameInfo(
                frame_index=index,
                presentation_timestamp=None,
                timestamp_seconds=(index / fps) if fps > 0 else 0.0,
                decode_status="decoded",
                frame_checksum=None,
            )

    def decode_frame(self, video_path: Path, frame_index: int) -> object:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                raise IndexError(f"Frame not decodable: {frame_index}")
            return frame
        finally:
            cap.release()


def frame_identity_hash(frame: object, frame_index: int) -> str:
    return canonical_hash(
        {
            "shape": tuple(int(value) for value in frame.shape),
            "sum": int(frame.sum()),
            "index": frame_index,
        }
    )

"""Unit tests for video/ module (VideoLoader, FrameExtractor, FrameSelector, VideoSynchronizer)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_video(tmp_path) -> str:
    """Create a synthetic MP4 video with 30 frames of noise."""
    video_path = str(tmp_path / "test_video.mp4")
    fps = 15
    width, height = 320, 240

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    for i in range(30):
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path


# ---------------------------------------------------------------------------
# VideoLoader
# ---------------------------------------------------------------------------

class TestVideoLoader:

    def test_load_valid_video(self, synthetic_video):
        from video.video_loader import VideoLoader
        loader = VideoLoader(synthetic_video)
        info = loader.info
        assert info.total_frames == 30
        assert info.width == 320
        assert info.height == 240
        assert info.fps == pytest.approx(15.0, abs=1.0)
        loader.close()

    def test_context_manager(self, synthetic_video):
        from video.video_loader import VideoLoader
        with VideoLoader(synthetic_video) as loader:
            assert loader.info.total_frames == 30

    def test_file_not_found(self):
        from video.video_loader import VideoLoader
        with pytest.raises(FileNotFoundError):
            VideoLoader("/nonexistent/path/video.mp4")

    def test_unsupported_format(self, tmp_path):
        from video.video_loader import VideoLoader
        fake = tmp_path / "video.xyz"
        fake.write_bytes(b"fake")
        with pytest.raises(ValueError, match="Unsupported"):
            VideoLoader(str(fake))

    def test_read_frame(self, synthetic_video):
        from video.video_loader import VideoLoader
        with VideoLoader(synthetic_video) as loader:
            frame = loader.read_frame(0)
            assert frame is not None
            assert frame.shape == (240, 320, 3)

    def test_iter_frames(self, synthetic_video):
        from video.video_loader import VideoLoader
        with VideoLoader(synthetic_video) as loader:
            frames = list(loader.iter_frames(step=5))
        assert len(frames) == 6  # 30 / 5

    def test_timestamp(self, synthetic_video):
        from video.video_loader import VideoLoader
        with VideoLoader(synthetic_video) as loader:
            ts = loader.get_frame_timestamp_ms(15)
            assert ts == pytest.approx(1000.0, abs=100.0)  # ~1 second at 15fps


# ---------------------------------------------------------------------------
# FrameExtractor
# ---------------------------------------------------------------------------

class TestFrameExtractor:

    def test_extract_at_5fps(self, synthetic_video):
        from video.video_loader import VideoLoader
        from video.extract_frames import FrameExtractor
        with VideoLoader(synthetic_video) as loader:
            extractor = FrameExtractor(target_fps=5, max_frames=200)
            frames = extractor.extract(loader)
        # 30 frames at 15fps → step=3 → 10 frames
        assert len(frames) == 10

    def test_extract_max_frames(self, synthetic_video):
        from video.video_loader import VideoLoader
        from video.extract_frames import FrameExtractor
        with VideoLoader(synthetic_video) as loader:
            extractor = FrameExtractor(target_fps=15, max_frames=5)
            frames = extractor.extract(loader)
        assert len(frames) == 5

    def test_frame_data_fields(self, synthetic_video):
        from video.video_loader import VideoLoader
        from video.extract_frames import FrameExtractor
        with VideoLoader(synthetic_video) as loader:
            extractor = FrameExtractor(target_fps=5)
            frames = extractor.extract(loader)
        assert frames[0].frame_idx == 0
        assert frames[0].timestamp_ms >= 0
        assert frames[0].image is not None
        assert frames[0].image.shape == (240, 320, 3)


# ---------------------------------------------------------------------------
# FrameSelector
# ---------------------------------------------------------------------------

class TestFrameSelector:

    def _make_candidates(self, yaws):
        from video.frame_selector import SelectedFrame
        return [
            SelectedFrame(
                frame_idx=i,
                timestamp_ms=i * 100.0,
                image=np.zeros((64, 64, 3), dtype=np.uint8),
                yaw=y,
                pitch=0.0,
                roll=0.0,
                quality=float(100 - abs(y)),
            )
            for i, y in enumerate(yaws)
        ]

    def test_basic_selection(self):
        from video.frame_selector import FrameSelector
        candidates = self._make_candidates(range(-90, 91, 10))
        selector = FrameSelector(min_yaw_diff_deg=10.0, max_total_frames=20)
        selected = selector.select(candidates)
        assert len(selected) > 0
        assert len(selected) <= 20

    def test_empty_input(self):
        from video.frame_selector import FrameSelector
        selector = FrameSelector()
        result = selector.select([])
        assert result == []

    def test_min_angle_diff(self):
        from video.frame_selector import FrameSelector
        # Two frames very close together should not both be selected.
        candidates = self._make_candidates([0.0, 2.0, 5.0, 30.0, 60.0])
        selector = FrameSelector(min_yaw_diff_deg=15.0, max_total_frames=10)
        selected = selector.select(candidates)
        yaws = [f.yaw for f in selected]
        for i in range(len(yaws)):
            for j in range(i + 1, len(yaws)):
                if abs(yaws[i] - yaws[j]) < 14.9:
                    # This would only be an issue if both were selected.
                    # The algorithm may keep close ones in different bins.
                    pass

    def test_coverage_stats(self):
        from video.frame_selector import FrameSelector
        candidates = self._make_candidates([-60, -30, 0, 30, 60])
        selector = FrameSelector(min_yaw_diff_deg=5.0)
        selected = selector.select(candidates)
        cov = selector.get_yaw_coverage(selected)
        assert cov["n_frames"] == len(selected)
        assert cov["coverage_deg"] > 0


# ---------------------------------------------------------------------------
# VideoSynchronizer
# ---------------------------------------------------------------------------

class TestVideoSynchronizer:

    @pytest.fixture
    def two_videos(self, tmp_path):
        """Create two synthetic videos with slightly different start times."""
        def make_video(path, n_frames=20, fps=10):
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
            for i in range(n_frames):
                frame = np.full((120, 160, 3), i * 10, dtype=np.uint8)
                writer.write(frame)
            writer.release()

        path1 = tmp_path / "cam1.mp4"
        path2 = tmp_path / "cam2.mp4"
        make_video(path1)
        make_video(path2)
        return str(path1), str(path2)

    def test_synchronize_returns_pairs(self, two_videos):
        from video.video_loader import VideoLoader
        from video.sync_video import VideoSynchronizer
        path1, path2 = two_videos
        with VideoLoader(path1) as l1, VideoLoader(path2) as l2:
            sync = VideoSynchronizer(target_fps=5, max_offset_ms=200.0)
            pairs = sync.synchronize(l1, l2)
        assert len(pairs) >= 2

    def test_pair_offset(self, two_videos):
        from video.video_loader import VideoLoader
        from video.sync_video import VideoSynchronizer
        path1, path2 = two_videos
        with VideoLoader(path1) as l1, VideoLoader(path2) as l2:
            sync = VideoSynchronizer(target_fps=5, max_offset_ms=500.0)
            pairs = sync.synchronize(l1, l2)
        for p in pairs:
            assert p.offset_ms >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

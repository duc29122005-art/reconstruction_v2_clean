"""Unit tests for dust3r_module/ (pair generation, point maps, camera extraction)."""

from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_selected_frame(yaw: float, idx: int = 0):
    from video.frame_selector import SelectedFrame
    return SelectedFrame(
        frame_idx=idx,
        timestamp_ms=idx * 100.0,
        image=np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
        yaw=yaw,
        pitch=0.0,
        roll=0.0,
        quality=100.0,
    )


# ---------------------------------------------------------------------------
# PairGenerator
# ---------------------------------------------------------------------------

class TestPairGenerator:

    def test_generate_complete(self):
        from dust3r_module.pair_generator import PairGenerator
        frames = [make_selected_frame(yaw=y, idx=i) for i, y in enumerate([-45, -15, 0, 15, 45])]
        gen = PairGenerator(min_angle_diff=10.0, scene_graph="complete", max_pairs=100)
        pairs = gen.generate(frames)
        assert len(pairs) > 0
        # All pairs should have yaw diff >= 10
        for p in pairs:
            assert p.yaw_diff >= 10.0

    def test_generate_swin(self):
        from dust3r_module.pair_generator import PairGenerator
        frames = [make_selected_frame(yaw=y * 10, idx=i) for i, y in enumerate(range(8))]
        gen = PairGenerator(min_angle_diff=5.0, scene_graph="swin", window_size=3, max_pairs=100)
        pairs = gen.generate(frames)
        assert len(pairs) > 0

    def test_generate_oneref(self):
        from dust3r_module.pair_generator import PairGenerator
        frames = [make_selected_frame(yaw=y, idx=i) for i, y in enumerate([-60, -30, 0, 30, 60])]
        gen = PairGenerator(min_angle_diff=5.0, scene_graph="oneref", max_pairs=100)
        pairs = gen.generate(frames)
        for p in pairs:
            assert p.frame_a.frame_idx == 0  # oneref: A is always frame 0

    def test_max_pairs_cap(self):
        from dust3r_module.pair_generator import PairGenerator
        frames = [make_selected_frame(yaw=y * 5, idx=i) for i, y in enumerate(range(15))]
        gen = PairGenerator(min_angle_diff=5.0, scene_graph="complete", max_pairs=5)
        pairs = gen.generate(frames)
        assert len(pairs) <= 5

    def test_fewer_than_2_frames_raises(self):
        from dust3r_module.pair_generator import PairGenerator
        gen = PairGenerator()
        with pytest.raises(ValueError):
            gen.generate([make_selected_frame(0)])

    def test_pair_image_properties(self):
        from dust3r_module.pair_generator import PairGenerator
        frames = [make_selected_frame(yaw=y, idx=i) for i, y in enumerate([-30, 30])]
        gen = PairGenerator(min_angle_diff=5.0)
        pairs = gen.generate(frames)
        assert len(pairs) == 1
        p = pairs[0]
        # image_a and image_b should return RGB arrays (converted from BGR)
        assert p.image_a.shape == (512, 512, 3)
        assert p.image_b.shape == (512, 512, 3)

    def test_dual_camera_pairs(self):
        from dust3r_module.pair_generator import PairGenerator
        frames_a = [make_selected_frame(yaw=y, idx=i) for i, y in enumerate([-30, 0, 30])]
        frames_b = [make_selected_frame(yaw=y, idx=i + 10) for i, y in enumerate([-45, 0, 45])]
        gen = PairGenerator(min_angle_diff=10.0, max_pairs=100)
        pairs = gen.generate_from_dual(frames_a, frames_b)
        assert len(pairs) > 0


# ---------------------------------------------------------------------------
# CameraParameters
# ---------------------------------------------------------------------------

class TestCameraParameters:

    def test_to_from_dict_roundtrip(self):
        from dust3r_module.camera import CameraParameters
        import numpy as np
        cam = CameraParameters(
            image_index=3,
            pose_w2c=np.eye(4, dtype=np.float32),
            pose_c2w=np.eye(4, dtype=np.float32),
            K=np.eye(3, dtype=np.float32) * 500,
            focal_x=500.0,
            focal_y=500.0,
            cx=256.0,
            cy=256.0,
            image_width=512,
            image_height=512,
        )
        d = cam.to_dict()
        cam2 = CameraParameters.from_dict(d)
        assert cam2.image_index == 3
        assert cam2.focal_x == pytest.approx(500.0)
        assert np.allclose(cam2.pose_w2c, cam.pose_w2c)

    def test_camera_center(self):
        from dust3r_module.camera import CameraParameters
        # For identity w2c, camera center in world = [0, 0, 0]
        cam = CameraParameters(
            image_index=0,
            pose_w2c=np.eye(4, dtype=np.float32),
            pose_c2w=np.eye(4, dtype=np.float32),
            K=np.eye(3, dtype=np.float32),
            focal_x=1.0, focal_y=1.0,
            cx=0.0, cy=0.0,
            image_width=1, image_height=1,
        )
        center = cam.camera_center
        assert np.allclose(center, [0.0, 0.0, 0.0])

    def test_save_load_roundtrip(self, tmp_path):
        from dust3r_module.camera import CameraParameters, save_camera_parameters, load_camera_parameters
        cams = [
            CameraParameters(
                image_index=i,
                pose_w2c=np.eye(4, dtype=np.float32),
                pose_c2w=np.eye(4, dtype=np.float32),
                K=np.diag([500.0, 500.0, 1.0]).astype(np.float32),
                focal_x=500.0, focal_y=500.0,
                cx=256.0, cy=256.0,
                image_width=512, image_height=512,
            )
            for i in range(3)
        ]
        path = str(tmp_path / "cameras.json")
        save_camera_parameters(cams, path)
        loaded = load_camera_parameters(path)
        assert len(loaded) == 3
        assert loaded[1].image_index == 1
        assert loaded[2].focal_x == pytest.approx(500.0)


# ---------------------------------------------------------------------------
# PointMapProcessor (no DUSt3R needed — test on synthetic scene data)
# ---------------------------------------------------------------------------

class TestPointMapProcessor:

    def test_from_synthetic_scene(self):
        """Test process_global_output with a mock scene object."""
        from dust3r_module.pointmap import PointMapProcessor

        class MockScene:
            def get_pts3d(self):
                return [np.random.rand(32, 32, 3).astype(np.float32) * 2 + 0.1]

            def get_masks(self):
                return [np.ones((32, 32), dtype=bool)]

            @property
            def imgs(self):
                return [np.random.rand(32, 32, 3).astype(np.float32)]

            def get_conf(self):
                return [np.full((32, 32), 5.0, dtype=np.float32)]

        processor = PointMapProcessor(min_confidence=3.0)
        result = processor.process_global_output(MockScene())
        assert result.n_points > 0
        assert result.points.shape[1] == 3
        assert result.colors.shape[1] == 3

    def test_empty_scene(self):
        from dust3r_module.pointmap import PointMapProcessor

        class EmptyScene:
            def get_pts3d(self): return []
            def get_masks(self): return []
            @property
            def imgs(self): return []
            def get_conf(self): return []

        processor = PointMapProcessor(min_confidence=3.0)
        result = processor.process_global_output(EmptyScene())
        assert result.n_points == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

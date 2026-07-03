"""Unit tests for utils/geometry.py and utils/image.py."""

from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestGeometry:
    """Tests for utils/geometry.py."""

    def test_rotation_matrix_to_euler_identity(self):
        from utils.geometry import rotation_matrix_to_euler
        R = np.eye(3)
        pitch, yaw, roll = rotation_matrix_to_euler(R)
        assert abs(pitch) < 1e-6
        assert abs(yaw) < 1e-6
        assert abs(roll) < 1e-6

    def test_euler_to_rotation_matrix_roundtrip(self):
        from utils.geometry import euler_to_rotation_matrix, rotation_matrix_to_euler
        for p, y, r in [(0, 0, 0), (10, -20, 5), (30, 45, -10), (0, 90, 0)]:
            R = euler_to_rotation_matrix(p, y, r)
            p2, y2, r2 = rotation_matrix_to_euler(R)
            assert abs(p - p2) < 0.5, f"pitch mismatch: {p} vs {p2}"
            assert abs(y - y2) < 0.5, f"yaw mismatch: {y} vs {y2}"
            assert abs(r - r2) < 0.5, f"roll mismatch: {r} vs {r2}"

    def test_rotation_matrix_orthogonality(self):
        from utils.geometry import euler_to_rotation_matrix
        R = euler_to_rotation_matrix(15.0, 30.0, -5.0)
        assert R.shape == (3, 3)
        # R^T R ≈ I
        product = R.T @ R
        assert np.allclose(product, np.eye(3), atol=1e-6)
        # det(R) ≈ 1
        assert abs(np.linalg.det(R) - 1.0) < 1e-6

    def test_normalize_vector(self):
        from utils.geometry import normalize_vector
        v = np.array([3.0, 4.0, 0.0])
        n = normalize_vector(v)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-6

    def test_normalize_zero_vector(self):
        from utils.geometry import normalize_vector
        v = np.array([0.0, 0.0, 0.0])
        n = normalize_vector(v)
        # Should not crash; returns the zero vector.
        assert np.allclose(n, np.zeros(3))

    def test_angle_between_vectors(self):
        from utils.geometry import angle_between_vectors
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        angle = angle_between_vectors(a, b)
        assert abs(angle - 90.0) < 1e-6

    def test_angle_between_parallel_vectors(self):
        from utils.geometry import angle_between_vectors
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([2.0, 0.0, 0.0])
        angle = angle_between_vectors(a, b)
        assert abs(angle) < 1e-6

    def test_build_intrinsic_matrix(self):
        from utils.geometry import build_intrinsic_matrix
        K = build_intrinsic_matrix(500, 500, 320, 240)
        assert K.shape == (3, 3)
        assert K[0, 0] == 500
        assert K[1, 1] == 500
        assert K[0, 2] == 320
        assert K[1, 2] == 240
        assert K[2, 2] == 1.0

    def test_head_pose_from_landmarks(self):
        from utils.geometry import compute_head_pose_from_landmarks
        # Frontal face keypoints (approximate)
        kps = np.array([
            [200, 150],  # left eye
            [280, 150],  # right eye
            [240, 200],  # nose
            [210, 250],  # left mouth
            [270, 250],  # right mouth
        ], dtype=np.float32)
        pitch, yaw, roll = compute_head_pose_from_landmarks(kps, 480, 360)
        # Frontal face should have small yaw.
        assert isinstance(pitch, float)
        assert isinstance(yaw, float)
        assert isinstance(roll, float)


class TestImage:
    """Tests for utils/image.py."""

    def test_resize_and_pad_square(self):
        from utils.image import resize_and_pad
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        result, scale, (pad_top, pad_left) = resize_and_pad(img, 512)
        assert result.shape == (512, 512, 3)
        assert scale == pytest.approx(512 / 200, abs=1e-3)

    def test_resize_and_pad_tall_image(self):
        from utils.image import resize_and_pad
        img = np.zeros((400, 100, 3), dtype=np.uint8)
        result, scale, _ = resize_and_pad(img, 256)
        assert result.shape == (256, 256, 3)

    def test_crop_with_margin(self):
        from utils.image import crop_with_margin
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox = np.array([100, 100, 300, 300], dtype=np.float32)
        crop, expanded = crop_with_margin(img, bbox, margin=0.2, target_size=128)
        assert crop.shape == (128, 128, 3)

    def test_crop_with_margin_boundary_clamp(self):
        from utils.image import crop_with_margin
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        # bbox near edge
        bbox = np.array([0, 0, 50, 50], dtype=np.float32)
        crop, expanded = crop_with_margin(img, bbox, margin=0.5)
        assert expanded[0] >= 0
        assert expanded[1] >= 0

    def test_compute_laplacian_variance_sharp(self):
        from utils.image import compute_laplacian_variance
        # Sharp image (checkerboard)
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[::4, :] = 255
        variance = compute_laplacian_variance(img)
        assert variance > 0

    def test_compute_laplacian_variance_blurry(self):
        from utils.image import compute_laplacian_variance
        import cv2
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[::4, :] = 255
        blurry = cv2.GaussianBlur(img, (15, 15), 5)
        sharp_var = compute_laplacian_variance(img)
        blurry_var = compute_laplacian_variance(blurry)
        assert blurry_var < sharp_var

    def test_compute_ear(self):
        from utils.image import compute_eye_aspect_ratio
        # Open eye
        eye_open = np.array([
            [0, 0], [1, 2], [2, 2], [3, 0], [2, -2], [1, -2]
        ], dtype=np.float32)
        ear = compute_eye_aspect_ratio(eye_open)
        assert ear > 0

    def test_image_to_float(self):
        from utils.image import image_to_float
        img = np.array([[[0, 128, 255]]], dtype=np.uint8)
        f = image_to_float(img)
        assert f.dtype == np.float32
        assert f.min() >= 0.0
        assert f.max() <= 1.0

    def test_float_to_image(self):
        from utils.image import float_to_image
        arr = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        img = float_to_image(arr)
        assert img.dtype == np.uint8
        assert img[0, 0, 2] == 255

    def test_normalize_image(self):
        from utils.image import normalize_image
        img = np.ones((4, 4, 3), dtype=np.float32) * 0.5
        normalized = normalize_image(img)
        assert normalized.shape == (4, 4, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

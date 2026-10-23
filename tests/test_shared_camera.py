from __future__ import annotations

import numpy as np

from classroom_face_pipeline.modular.shared_camera import fit_shared_weak_perspective_camera
from classroom_face_pipeline.modular.adapters.temporal_fitting_adapter import TemporalFittingResult
from classroom_face_pipeline.modular.real_workers.stage09_temporal_fitting import (
    TemporalFittingPolicy,
    _enforce_shared_camera,
    _gate,
)


def test_shared_camera_rejects_outlier_and_is_used_for_projection() -> None:
    cameras = np.asarray([[10.0, 0.1, -0.1], [10.1, 0.1, -0.1], [9.9, 0.1, -0.1], [90.0, 5.0, 5.0]], dtype=np.float32)
    shared = fit_shared_weak_perspective_camera(cameras)
    assert shared.inlier_mask.tolist() == [True, True, True, False]
    projected = shared.project(np.asarray([[0.2, 0.3, 1.0]], dtype=np.float32))
    np.testing.assert_allclose(projected, [[2.1, 2.9]], atol=1e-5)
    assert shared.scale_cv < 0.02


def test_stage09_replaces_valid_per_frame_camera_with_shared_camera() -> None:
    original = np.asarray([[10.0, 0.1, -0.1], [10.2, 0.2, -0.2], [9.8, 0.0, 0.0]], dtype=np.float32)
    result = TemporalFittingResult(
        expression_coefficients=np.zeros((3, 50), np.float32),
        jaw_pose=np.zeros((3, 3), np.float32),
        head_pose=np.zeros((3, 3), np.float32),
        camera_parameters=original,
        frame_confidence=np.ones(3, np.float32),
        regional_confidence=np.ones((3, 7), np.float32),
        frame_valid=np.ones(3, np.bool_),
        failure_masks=np.zeros(3, np.bool_),
        reprojection_error=np.zeros(3, np.float32),
        temporal_metrics={},
        model_manifest_hash="sha256:model",
        ordered_frame_manifest_hash="sha256:sequence",
    )
    enforced = _enforce_shared_camera(result, TemporalFittingPolicy())
    camera = np.asarray(enforced.camera_parameters)
    np.testing.assert_allclose(camera, np.repeat(camera[:1], 3, axis=0))
    assert enforced.temporal_metrics["shared_camera_policy"].endswith("enforced")
    assert enforced.temporal_metrics["original_camera_parameters"] == original.tolist()


def test_unavailable_reprojection_cannot_be_approved() -> None:
    original = np.repeat(np.asarray([[10.0, 0.0, 0.0]], np.float32), 3, axis=0)
    result = TemporalFittingResult(
        expression_coefficients=np.zeros((3, 50), np.float32),
        jaw_pose=np.zeros((3, 3), np.float32),
        head_pose=np.zeros((3, 3), np.float32),
        camera_parameters=original,
        frame_confidence=np.ones(3, np.float32),
        regional_confidence=np.ones((3, 7), np.float32),
        frame_valid=np.ones(3, np.bool_),
        failure_masks=np.zeros(3, np.bool_),
        reprojection_error=np.full(3, np.nan, np.float32),
        temporal_metrics={"landmark_reprojection_available": False},
        model_manifest_hash="sha256:model",
        ordered_frame_manifest_hash="sha256:sequence",
    )
    result = _enforce_shared_camera(result, TemporalFittingPolicy())
    assert _gate(result, TemporalFittingPolicy()) == (
        "review_required",
        "GEOMETRY_REPROJECTION_REQUIRES_MANUAL_REVIEW",
    )

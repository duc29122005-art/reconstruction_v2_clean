from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SharedWeakPerspectiveCamera:
    scale: float
    tx: float
    ty: float
    scale_cv: float
    residual_rms: float
    inlier_mask: np.ndarray

    def project(self, points: np.ndarray) -> np.ndarray:
        xyz = np.asarray(points, dtype=np.float32)
        if xyz.shape[-1] < 2:
            raise ValueError("Points must have at least x/y coordinates")
        return self.scale * xyz[..., :2] + np.asarray([self.tx, self.ty], dtype=np.float32)


def fit_shared_weak_perspective_camera(
    cameras: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    outlier_mad_scale: float = 3.5,
) -> SharedWeakPerspectiveCamera:
    values = np.asarray(cameras, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError("Expected camera array shaped (N, >=3)")
    valid = np.isfinite(values[:, :3]).all(axis=1)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool).reshape(-1)
    if not np.any(valid):
        raise ValueError("No valid camera observations")
    observations = values[valid, :3]
    initial = np.median(observations, axis=0)
    residual = np.linalg.norm(observations - initial, axis=1)
    median_residual = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median_residual)))
    threshold = median_residual + outlier_mad_scale * max(1.4826 * mad, 1e-8)
    local_inliers = residual <= threshold
    robust = np.median(observations[local_inliers], axis=0)
    final_residual = np.linalg.norm(observations - robust, axis=1)
    inlier_mask = np.zeros(values.shape[0], dtype=bool)
    valid_indices = np.flatnonzero(valid)
    inlier_mask[valid_indices[local_inliers]] = True
    scale_values = observations[local_inliers, 0]
    scale_cv = float(np.std(scale_values) / max(abs(float(np.median(scale_values))), 1e-8))
    return SharedWeakPerspectiveCamera(
        scale=float(robust[0]),
        tx=float(robust[1]),
        ty=float(robust[2]),
        scale_cv=scale_cv,
        residual_rms=float(np.sqrt(np.mean(final_residual[local_inliers] ** 2))),
        inlier_mask=inlier_mask,
    )


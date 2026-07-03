"""
PointCloudProcessor — filter, downsample, and estimate normals for point clouds.

Operates on Open3D PointCloud objects.  Pipeline:
1. Statistical Outlier Removal
2. Radius Outlier Removal
3. Voxel Downsampling
4. Normal Estimation
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


class PointCloudProcessor:
    """
    Filter and prepare a raw 3D point cloud for mesh reconstruction.

    Args:
        voxel_size:             Voxel grid size for downsampling (meters).
                                0 = skip downsampling.
        stat_nb_neighbors:      Neighbors for statistical outlier removal.
        stat_std_ratio:         Standard deviation ratio threshold for stat outlier.
        enable_radius_outlier:  Whether to run the radius outlier removal pass.
                                Disable for sparse face clouds where it over-prunes.
        radius_nb_points:       Minimum points within radius for radius outlier removal.
        radius_outlier_radius:  Search radius (meters) for radius outlier removal.
        normal_radius:          Search radius for normal estimation.
        normal_max_nn:          Maximum nearest neighbors for normal estimation.
    """

    def __init__(
        self,
        voxel_size: float = 0.002,
        stat_nb_neighbors: int = 20,
        stat_std_ratio: float = 2.0,
        enable_radius_outlier: bool = True,
        radius_nb_points: int = 16,
        radius_outlier_radius: float = 0.005,
        normal_radius: float = 0.1,
        normal_max_nn: int = 30,
    ) -> None:
        self._voxel_size = float(voxel_size)
        self._stat_nb_neighbors = stat_nb_neighbors
        self._stat_std_ratio = float(stat_std_ratio)
        self._enable_radius_outlier = bool(enable_radius_outlier)
        self._radius_nb_points = radius_nb_points
        self._radius_outlier_radius = float(radius_outlier_radius)
        self._normal_radius = float(normal_radius)
        self._normal_max_nn = normal_max_nn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def from_arrays(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
    ) -> "open3d.geometry.PointCloud":
        """
        Create an Open3D PointCloud from numpy arrays.

        Args:
            points: (N, 3) float32/float64 XYZ coordinates.
            colors: Optional (N, 3) uint8 RGB colors.

        Returns:
            Open3D PointCloud object.
        """
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))

        if colors is not None:
            rgb_float = colors.astype(np.float64) / 255.0
            pcd.colors = o3d.utility.Vector3dVector(rgb_float)

        log.info("Created point cloud: %d points.", len(points))
        return pcd

    def process(
        self,
        pcd: "open3d.geometry.PointCloud",
    ) -> "open3d.geometry.PointCloud":
        """
        Run the full filtering + normal-estimation pipeline.

        Args:
            pcd: Input Open3D PointCloud.

        Returns:
            Filtered and normal-estimated PointCloud ready for Poisson meshing.
        """
        import open3d as o3d

        n_start = len(pcd.points)
        log.info("Processing point cloud: start=%d points.", n_start)

        pcd = self.remove_statistical_outliers(pcd)
        if self._enable_radius_outlier:
            pcd = self.remove_radius_outliers(pcd)
        else:
            log.debug("Radius outlier removal disabled by config.")
        pcd = self.downsample(pcd)
        pcd = self.estimate_normals(pcd)

        log.info(
            "Point cloud processing done: %d -> %d points.",
            n_start,
            len(pcd.points),
        )
        return pcd

    def remove_statistical_outliers(
        self,
        pcd: "open3d.geometry.PointCloud",
    ) -> "open3d.geometry.PointCloud":
        """
        Remove statistical outliers.

        Args:
            pcd: Input point cloud.

        Returns:
            Cleaned point cloud.
        """
        import open3d as o3d

        if len(pcd.points) < self._stat_nb_neighbors * 2:
            log.debug("Too few points for statistical outlier removal; skipping.")
            return pcd

        filtered, ind = pcd.remove_statistical_outlier(
            nb_neighbors=self._stat_nb_neighbors,
            std_ratio=self._stat_std_ratio,
        )
        n_removed = len(pcd.points) - len(filtered.points)
        log.debug(
            "Statistical outlier removal: removed %d points (%.1f%%).",
            n_removed,
            100.0 * n_removed / max(len(pcd.points), 1),
        )
        return filtered

    def remove_radius_outliers(
        self,
        pcd: "open3d.geometry.PointCloud",
    ) -> "open3d.geometry.PointCloud":
        """
        Remove radius outliers.

        Args:
            pcd: Input point cloud.

        Returns:
            Cleaned point cloud.
        """
        if len(pcd.points) < self._radius_nb_points * 2:
            log.debug("Too few points for radius outlier removal; skipping.")
            return pcd

        filtered, ind = pcd.remove_radius_outlier(
            nb_points=self._radius_nb_points,
            radius=self._radius_outlier_radius,
        )
        n_removed = len(pcd.points) - len(filtered.points)
        log.debug(
            "Radius outlier removal: removed %d points (%.1f%%).",
            n_removed,
            100.0 * n_removed / max(len(pcd.points), 1),
        )
        return filtered

    def downsample(
        self,
        pcd: "open3d.geometry.PointCloud",
    ) -> "open3d.geometry.PointCloud":
        """
        Voxel-downsample the point cloud.

        Args:
            pcd: Input point cloud.

        Returns:
            Downsampled point cloud (or original if voxel_size ≤ 0).
        """
        if self._voxel_size <= 0:
            return pcd

        downsampled = pcd.voxel_down_sample(voxel_size=self._voxel_size)
        log.debug(
            "Voxel downsampling (size=%.4f): %d -> %d points.",
            self._voxel_size,
            len(pcd.points),
            len(downsampled.points),
        )
        return downsampled

    def estimate_normals(
        self,
        pcd: "open3d.geometry.PointCloud",
        orient_towards_camera: bool = True,
    ) -> "open3d.geometry.PointCloud":
        """
        Estimate normals for the point cloud.

        Args:
            pcd:                    Input point cloud.
            orient_towards_camera:  Orient normals consistently toward the camera.

        Returns:
            Point cloud with normals.
        """
        import open3d as o3d

        log.info("Estimating normals...")

        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self._normal_radius,
                max_nn=self._normal_max_nn,
            )
        )

        if orient_towards_camera:
            pcd.orient_normals_towards_camera_location(
                camera_location=np.array([0.0, 0.0, 1.0])
            )
        else:
            pcd.orient_normals_consistent_tangent_plane(k=15)

        log.debug("Normals estimated: %d normals.", len(pcd.normals))
        return pcd

    def save(
        self,
        pcd: "open3d.geometry.PointCloud",
        output_path: str,
    ) -> None:
        """
        Save a point cloud to disk.

        Supports PLY and PCD formats based on file extension.

        Args:
            pcd:         Open3D PointCloud.
            output_path: Destination file path.
        """
        import open3d as o3d

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(output_path, pcd)
        log.info("Point cloud saved: %s (%d points).", output_path, len(pcd.points))

    def load(self, path: str) -> "open3d.geometry.PointCloud":
        """
        Load a point cloud from a PLY or PCD file.

        Args:
            path: Input file path.

        Returns:
            Open3D PointCloud.
        """
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(path)
        log.info("Loaded point cloud: %s (%d points).", path, len(pcd.points))
        return pcd

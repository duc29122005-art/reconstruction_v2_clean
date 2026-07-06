"""
Template-space face geometry fusion.

This module turns a sparse/noisy DUSt3R point cloud into a complete face mesh
by using a canonical face template as topology prior.  It does not replace a
future FLAME/MICA/DECA fitting backend; it provides a production-safe fallback
that can be tested without external checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from face_template.face_model import CanonicalFaceTemplate
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class FaceGeometryFusionResult:
    """
    Output from :class:`FaceGeometryFuser`.

    Attributes:
        mesh: Open3D mesh after template fusion.
        diagnostic_pointcloud: Normalized DUSt3R point cloud in template space.
        metrics: Numeric summary for evaluation/logging.
    """

    mesh: "open3d.geometry.TriangleMesh"
    diagnostic_pointcloud: "open3d.geometry.PointCloud"
    metrics: Dict[str, float]


class FaceGeometryFuser:
    """
    Fuse DUSt3R observations into a canonical face template.

    Args:
        knn: Number of nearest DUSt3R points used per template vertex.
        max_neighbor_distance_mm: Ignore point observations farther than this.
        residual_blend: Strength of geometry residual applied to the template.
        tangential_blend: Fraction of tangential residual to keep.  Normal-only
            updates preserve topology best; a small tangential term improves fit.
        max_displacement_mm: Clamp per-vertex displacement magnitude.
        min_points: Minimum point count needed to trust DUSt3R geometry.
        smoothing_iterations: Optional Open3D Laplacian smoothing after fusion.
    """

    def __init__(
        self,
        knn: int = 8,
        max_neighbor_distance_mm: float = 28.0,
        residual_blend: float = 0.55,
        tangential_blend: float = 0.20,
        max_displacement_mm: float = 18.0,
        min_points: int = 500,
        smoothing_iterations: int = 1,
    ) -> None:
        if knn <= 0:
            raise ValueError(f"knn must be positive, got {knn}.")
        if max_neighbor_distance_mm <= 0:
            raise ValueError("max_neighbor_distance_mm must be positive.")
        if max_displacement_mm <= 0:
            raise ValueError("max_displacement_mm must be positive.")
        if min_points < 0:
            raise ValueError("min_points must be non-negative.")

        self._knn = int(knn)
        self._max_dist = float(max_neighbor_distance_mm)
        self._residual_blend = float(np.clip(residual_blend, 0.0, 1.0))
        self._tangential_blend = float(np.clip(tangential_blend, 0.0, 1.0))
        self._max_disp = float(max_displacement_mm)
        self._min_points = int(min_points)
        self._smooth_iter = max(0, int(smoothing_iterations))

    def fuse(
        self,
        template: CanonicalFaceTemplate,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
        confidences: Optional[np.ndarray] = None,
    ) -> FaceGeometryFusionResult:
        """
        Fuse observations into the template and return an Open3D mesh.

        Args:
            template: Canonical face template.
            points: Raw DUSt3R/global-alignment point cloud ``(N, 3)``.
            colors: Optional RGB uint8 colors ``(N, 3)``.
            confidences: Optional confidence values ``(N,)``.

        Returns:
            :class:`FaceGeometryFusionResult`.
        """
        import open3d as o3d

        valid_points, valid_colors, valid_conf = self._sanitize_inputs(
            points,
            colors,
            confidences,
        )

        if len(valid_points) < self._min_points:
            log.warning(
                "Too few DUSt3R points for template fusion (%d < %d); using template prior.",
                len(valid_points),
                self._min_points,
            )
            mesh = template.to_open3d_mesh()
            pcd = self._make_pointcloud(valid_points, valid_colors)
            return FaceGeometryFusionResult(
                mesh=mesh,
                diagnostic_pointcloud=pcd,
                metrics={
                    "points_used": float(len(valid_points)),
                    "vertices_updated": 0.0,
                    "coverage_ratio": 0.0,
                    "scale_factor": 1.0,
                    "mean_update_weight": 0.0,
                },
            )

        normalized_points, scale_factor = self._normalize_points_to_template(
            valid_points,
            template.vertices,
        )

        fused_vertices, fused_colors, update_weights = self._update_vertices(
            template,
            normalized_points,
            valid_colors,
            valid_conf,
        )

        fused_template = template.copy()
        fused_template.vertices = fused_vertices.astype(np.float32)
        fused_template.colors = fused_colors.astype(np.float32)

        mesh = fused_template.to_open3d_mesh()
        if self._smooth_iter > 0 and len(mesh.triangles) > 0:
            mesh = mesh.filter_smooth_laplacian(number_of_iterations=self._smooth_iter)
            mesh.compute_vertex_normals()

        pcd = self._make_pointcloud(normalized_points, valid_colors)

        vertices_updated = int((update_weights > 1e-6).sum())
        metrics = {
            "points_used": float(len(normalized_points)),
            "vertices_updated": float(vertices_updated),
            "coverage_ratio": float(vertices_updated / max(template.n_vertices, 1)),
            "scale_factor": float(scale_factor),
            "mean_update_weight": float(update_weights.mean()) if len(update_weights) else 0.0,
            "max_update_weight": float(update_weights.max()) if len(update_weights) else 0.0,
        }
        log.info(
            "Template fusion complete: points=%d, updated_vertices=%d/%d, coverage=%.1f%%.",
            len(normalized_points),
            vertices_updated,
            template.n_vertices,
            100.0 * metrics["coverage_ratio"],
        )
        return FaceGeometryFusionResult(mesh=mesh, diagnostic_pointcloud=pcd, metrics=metrics)

    def _update_vertices(
        self,
        template: CanonicalFaceTemplate,
        points: np.ndarray,
        colors: Optional[np.ndarray],
        confidences: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Update template vertices from nearest normalized points."""
        vertices = template.vertices.astype(np.float64)
        normals = template.normals.astype(np.float64)
        base_colors = (
            np.asarray(template.colors, dtype=np.float64)
            if template.colors is not None
            else np.full((template.n_vertices, 3), 0.6, dtype=np.float64)
        )

        distances, indices = self._query_knn(points, vertices, self._knn)
        if distances.ndim == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        valid = np.isfinite(distances) & (distances <= self._max_dist)
        sigma = max(self._max_dist / 2.5, 1e-6)
        dist_weights = np.exp(-0.5 * (distances / sigma) ** 2) * valid
        conf_weights = confidences[indices.clip(0, len(confidences) - 1)]
        conf_weights = self._normalize_confidence(conf_weights)
        weights = dist_weights * conf_weights
        weight_sum = weights.sum(axis=1)

        fused_vertices = vertices.copy()
        fused_colors = base_colors.copy()
        update_weights = np.zeros(template.n_vertices, dtype=np.float64)

        updatable = weight_sum > 1e-8
        if not updatable.any():
            return fused_vertices, fused_colors, update_weights

        weighted_points = (points[indices] * weights[..., None]).sum(axis=1)
        target_points = np.divide(
            weighted_points,
            weight_sum[:, None],
            out=vertices.copy(),
            where=weight_sum[:, None] > 1e-8,
        )

        residual = target_points - vertices
        normal_component = (residual * normals).sum(axis=1, keepdims=True) * normals
        tangential_component = residual - normal_component
        displacement = normal_component + self._tangential_blend * tangential_component
        displacement = self._clamp_displacement(displacement, self._max_disp)

        vertex_strength = np.clip(weight_sum / np.percentile(weight_sum[updatable], 90), 0.0, 1.0)
        vertex_strength[~updatable] = 0.0
        update_weights = vertex_strength

        fused_vertices += self._residual_blend * vertex_strength[:, None] * displacement

        if colors is not None and len(colors) == len(points):
            rgb = colors.astype(np.float64) / 255.0
            weighted_colors = (rgb[indices] * weights[..., None]).sum(axis=1)
            observed_colors = np.divide(
                weighted_colors,
                weight_sum[:, None],
                out=fused_colors.copy(),
                where=weight_sum[:, None] > 1e-8,
            )
            color_alpha = 0.85 * vertex_strength[:, None]
            fused_colors = (1.0 - color_alpha) * fused_colors + color_alpha * observed_colors

        return fused_vertices, np.clip(fused_colors, 0.0, 1.0), update_weights

    @staticmethod
    def _sanitize_inputs(
        points: np.ndarray,
        colors: Optional[np.ndarray],
        confidences: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Remove invalid points and align colors/confidence arrays."""
        if points is None:
            raise ValueError("points must not be None.")
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {pts.shape}.")

        valid = np.isfinite(pts).all(axis=1)
        pts = pts[valid]

        col_out: Optional[np.ndarray] = None
        if colors is not None:
            col = np.asarray(colors)
            if col.ndim == 2 and col.shape[1] == 3 and len(col) == len(valid):
                col_out = col[valid].astype(np.uint8)

        if confidences is not None:
            conf = np.asarray(confidences, dtype=np.float64)
            if conf.ndim == 1 and len(conf) == len(valid):
                conf_out = conf[valid]
            else:
                conf_out = np.ones(len(pts), dtype=np.float64)
        else:
            conf_out = np.ones(len(pts), dtype=np.float64)

        if len(pts) == 0:
            return pts, col_out, conf_out

        finite_conf = np.isfinite(conf_out)
        conf_out = np.where(finite_conf, conf_out, 1.0)
        return pts, col_out, conf_out

    @staticmethod
    def _normalize_confidence(conf: np.ndarray) -> np.ndarray:
        """Map arbitrary confidence values into a stable ``[0.25, 1]`` range."""
        conf = np.asarray(conf, dtype=np.float64)
        if conf.size == 0:
            return conf
        lo = np.percentile(conf, 5)
        hi = np.percentile(conf, 95)
        if hi <= lo + 1e-8:
            return np.ones_like(conf)
        norm = (conf - lo) / (hi - lo)
        return 0.25 + 0.75 * np.clip(norm, 0.0, 1.0)

    @staticmethod
    def _normalize_points_to_template(
        points: np.ndarray,
        template_vertices: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        PCA-align and scale point cloud into template coordinates.

        The scale is derived from robust XY extents.  This preserves overall
        face ratio and makes the output inspectable even when DUSt3R scale is
        arbitrary.
        """
        pts = np.asarray(points, dtype=np.float64)
        center = np.median(pts, axis=0)
        centered = pts - center

        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        axes = eigvecs[:, order]

        # Largest principal axis is usually face height, second is width,
        # smallest is depth.  Map to template x/y/z.
        aligned = np.empty_like(centered)
        aligned[:, 1] = centered @ axes[:, 0]
        aligned[:, 0] = centered @ axes[:, 1]
        aligned[:, 2] = centered @ axes[:, 2]

        # Make depth positive and centered near the template depth range.
        aligned[:, 2] -= np.percentile(aligned[:, 2], 2)

        src_min = np.percentile(aligned[:, :2], 5, axis=0)
        src_max = np.percentile(aligned[:, :2], 95, axis=0)
        src_extent = np.maximum(src_max - src_min, 1e-6)

        tmpl_min = template_vertices.min(axis=0)
        tmpl_max = template_vertices.max(axis=0)
        tmpl_extent = np.maximum(tmpl_max - tmpl_min, 1e-6)

        scale_x = tmpl_extent[0] / src_extent[0]
        scale_y = tmpl_extent[1] / src_extent[1]
        scale = float(np.median([scale_x, scale_y]))
        scale = max(scale, 1e-6)

        normalized = aligned * scale
        normalized[:, 0] -= np.median(normalized[:, 0])
        normalized[:, 1] -= np.median(normalized[:, 1])

        target_z_center = float(np.median(template_vertices[:, 2]))
        normalized[:, 2] -= np.median(normalized[:, 2])
        normalized[:, 2] += target_z_center

        return normalized.astype(np.float64), scale

    @staticmethod
    def _query_knn(
        points: np.ndarray,
        queries: np.ndarray,
        knn: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Query nearest neighbors using SciPy when available."""
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(points)
            return tree.query(queries, k=min(knn, len(points)), workers=-1)
        except Exception:
            # Deterministic fallback for environments without SciPy KDTree.
            k = min(knn, len(points))
            all_dist = np.linalg.norm(queries[:, None, :] - points[None, :, :], axis=2)
            idx = np.argsort(all_dist, axis=1)[:, :k]
            dist = np.take_along_axis(all_dist, idx, axis=1)
            return dist, idx

    @staticmethod
    def _clamp_displacement(displacement: np.ndarray, max_norm: float) -> np.ndarray:
        """Clamp displacement vectors by Euclidean norm."""
        norms = np.linalg.norm(displacement, axis=1, keepdims=True)
        scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-8))
        return displacement * scale

    @staticmethod
    def _make_pointcloud(
        points: np.ndarray,
        colors: Optional[np.ndarray],
    ) -> "open3d.geometry.PointCloud":
        """Create an Open3D point cloud for diagnostics."""
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        if points is None or len(points) == 0:
            return pcd
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        if colors is not None and len(colors) == len(points):
            pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
        return pcd

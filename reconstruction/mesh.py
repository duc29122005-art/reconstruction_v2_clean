"""
MeshGenerator — reconstruct a 3D mesh from a filtered point cloud.

Uses Open3D's Poisson Surface Reconstruction (Kazhdan et al. 2006).
Requires a point cloud with estimated normals (see PointCloudProcessor).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


class MeshGenerator:
    """
    Generate a watertight mesh from a point cloud using Poisson reconstruction.

    Args:
        poisson_depth:  Octree depth for Poisson reconstruction.
                        Higher = more detail but slower (8–11 for faces).
        poisson_scale:  Scale factor for surface trimming density threshold.
        min_triangles:  Discard meshes with fewer triangles than this.
        min_component_ratio:
                        Remove connected components whose triangle count is below
                        this fraction of the largest component (0 = keep all).
                        Cleans floating noise blobs left by Poisson on sparse clouds.
    """

    def __init__(
        self,
        poisson_depth: int = 9,
        poisson_scale: float = 1.1,
        min_triangles: int = 1000,
        min_component_ratio: float = 0.05,
    ) -> None:
        self._depth = max(4, min(14, poisson_depth))
        self._scale = float(poisson_scale)
        self._min_triangles = max(0, min_triangles)
        self._min_component_ratio = max(0.0, min(1.0, float(min_component_ratio)))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reconstruct(
        self,
        pcd: "open3d.geometry.PointCloud",
    ) -> Optional["open3d.geometry.TriangleMesh"]:
        """
        Run Poisson Surface Reconstruction on *pcd*.

        Args:
            pcd: Point cloud **with normals** (from :class:`PointCloudProcessor`).

        Returns:
            Reconstructed :class:`open3d.geometry.TriangleMesh`, or None if it
            has fewer than *min_triangles* triangles.

        Raises:
            ValueError: if the point cloud has no normals.
        """
        import open3d as o3d

        if not pcd.has_normals():
            raise ValueError(
                "Point cloud must have normals for Poisson reconstruction. "
                "Call PointCloudProcessor.estimate_normals() first."
            )

        log.info(
            "Generating Mesh (Poisson): depth=%d, scale=%.2f, n_points=%d.",
            self._depth,
            self._scale,
            len(pcd.points),
        )

        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd,
            depth=self._depth,
            scale=self._scale,
            linear_fit=False,
        )

        # Trim low-density vertices (background / artifacts).
        mesh = self._trim_by_density(mesh, densities)

        # Clean degenerate/duplicate/non-manifold geometry first, then drop any
        # small floating components it exposes (component removal is the final
        # geometry step so no later op can re-introduce slivers).
        mesh = self._clean(mesh)
        mesh = self._remove_small_components(mesh)
        mesh.compute_vertex_normals()

        n_triangles = len(mesh.triangles)
        log.info("Poisson mesh: %d triangles, %d vertices.", n_triangles, len(mesh.vertices))

        if n_triangles < self._min_triangles:
            log.warning(
                "Mesh has only %d triangles (min=%d); returning None.",
                n_triangles,
                self._min_triangles,
            )
            return None

        return mesh

    def clean(
        self,
        mesh: "open3d.geometry.TriangleMesh",
    ) -> "open3d.geometry.TriangleMesh":
        """Public proxy for mesh cleaning."""
        return self._clean(mesh)

    def save(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        output_path: str,
    ) -> None:
        """
        Save mesh to disk.

        Supported formats (by extension): .ply, .obj, .stl, .glb, .gltf.

        Args:
            mesh:        Open3D TriangleMesh.
            output_path: Destination file path.
        """
        import open3d as o3d

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(output_path, mesh)
        log.info(
            "Mesh saved: %s (%d triangles, %d vertices).",
            output_path,
            len(mesh.triangles),
            len(mesh.vertices),
        )

    def load(self, path: str) -> "open3d.geometry.TriangleMesh":
        """Load a mesh from a .ply, .obj, or .stl file."""
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(path)
        log.info(
            "Loaded mesh: %s (%d triangles).",
            path,
            len(mesh.triangles),
        )
        return mesh

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _trim_by_density(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        densities: "open3d.utility.DoubleVector",
    ) -> "open3d.geometry.TriangleMesh":
        """Remove low-density vertices from the Poisson mesh."""
        import numpy as np
        import open3d as o3d

        densities_np = np.asarray(densities)
        if len(densities_np) == 0:
            return mesh

        # Remove vertices below the quantile threshold.
        density_threshold = np.quantile(densities_np, 0.1)
        vertices_to_remove = densities_np < density_threshold
        mesh.remove_vertices_by_mask(vertices_to_remove)

        log.debug(
            "Density trimming: removed %d low-density vertices.",
            int(vertices_to_remove.sum()),
        )
        return mesh

    def _remove_small_components(
        self,
        mesh: "open3d.geometry.TriangleMesh",
    ) -> "open3d.geometry.TriangleMesh":
        """
        Remove connected components smaller than ``min_component_ratio`` of the
        largest component. Eliminates floating noise blobs that Poisson produces
        around sparse face clouds while preserving the main face surface.
        """
        import numpy as np

        if self._min_component_ratio <= 0.0 or len(mesh.triangles) == 0:
            return mesh

        triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        triangle_clusters = np.asarray(triangle_clusters)

        if len(cluster_n_triangles) <= 1:
            return mesh

        largest = int(cluster_n_triangles.max())
        min_size = self._min_component_ratio * largest
        small_cluster_ids = np.where(cluster_n_triangles < min_size)[0]
        triangles_to_remove = np.isin(triangle_clusters, small_cluster_ids)

        n_removed_tris = int(triangles_to_remove.sum())
        n_removed_comps = len(small_cluster_ids)
        if n_removed_tris > 0:
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()
            log.debug(
                "Removed %d small components (%d triangles); kept largest of %d (%d tris).",
                n_removed_comps,
                n_removed_tris,
                len(cluster_n_triangles),
                largest,
            )
        return mesh

    @staticmethod
    def _clean(mesh: "open3d.geometry.TriangleMesh") -> "open3d.geometry.TriangleMesh":
        """Remove degenerate elements and compute vertex normals."""
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
        mesh.compute_vertex_normals()
        return mesh

    def smooth(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        n_iter: int = 5,
    ) -> "open3d.geometry.TriangleMesh":
        """
        Apply Laplacian smoothing to reduce mesh noise.

        Args:
            mesh:   Input mesh.
            n_iter: Number of smoothing iterations.

        Returns:
            Smoothed mesh.
        """
        smoothed = mesh.filter_smooth_laplacian(number_of_iterations=n_iter)
        smoothed.compute_vertex_normals()
        log.debug("Mesh smoothed (%d iterations).", n_iter)
        return smoothed

"""
TextureMapper — project source images onto a 3D mesh to create texture.

Approach:
1. For each mesh vertex, find all source images that see it (positive dot product
   between vertex normal and camera direction).
2. Project the vertex onto each visible image plane.
3. Sample the pixel color from each image.
4. Blend colors (weighted by confidence / viewing angle) into a UV atlas.

The UV unwrapping uses a simple camera-projection approach.
For production-quality texture, a dedicated UV-unwrapping library is recommended.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger
from utils.geometry import project_points
from dust3r_module.camera import CameraParameters

log = get_logger(__name__)


class TextureMapper:
    """
    Map RGB colors from source images onto mesh vertices / UV texture.

    Two output modes:
    - **vertex_color**: color stored per vertex (fast, lower quality).
    - **uv_atlas**: full UV texture atlas (slower, higher quality).

    Args:
        texture_size:    Resolution of the UV texture atlas (pixels).
        blend_mode:      Color blending mode: "weighted" | "best_angle" | "simple".
    """

    def __init__(
        self,
        texture_size: int = 2048,
        blend_mode: str = "weighted",
    ) -> None:
        if blend_mode not in ("weighted", "best_angle", "simple"):
            raise ValueError(
                f"blend_mode must be 'weighted', 'best_angle', or 'simple'; got {blend_mode!r}."
            )
        self._texture_size = texture_size
        self._blend_mode = blend_mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def colorize_vertices(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        source_images: List[np.ndarray],
        cameras: List[CameraParameters],
    ) -> "open3d.geometry.TriangleMesh":
        """
        Assign per-vertex colors by projecting vertices into source images.

        Args:
            mesh:          Open3D TriangleMesh (must have vertex normals).
            source_images: BGR images corresponding to each camera.
            cameras:       List of :class:`~dust3r_module.camera.CameraParameters`,
                           one per source image.

        Returns:
            Mesh with per-vertex colors set.
        """
        import open3d as o3d

        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        vertices = np.asarray(mesh.vertices)      # (V, 3)
        normals = np.asarray(mesh.vertex_normals)  # (V, 3)
        n_verts = len(vertices)

        log.info(
            "Colorizing %d vertices from %d images.", n_verts, len(source_images)
        )

        # Accumulate weighted color per vertex.
        color_acc = np.zeros((n_verts, 3), dtype=np.float64)
        weight_acc = np.zeros(n_verts, dtype=np.float64)

        for cam, img_bgr in zip(cameras, source_images):
            h, w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)

            R = cam.rotation.astype(np.float64)     # (3, 3)
            t = cam.translation.astype(np.float64)  # (3,)
            K = cam.K.astype(np.float64)

            # Project all vertices.
            pts_2d = project_points(vertices, R, t, K)  # (V, 2)

            # Camera direction (from world toward camera center)
            cam_dir = -R.T @ np.array([0.0, 0.0, 1.0])

            # Per-vertex visibility weight: dot(normal, -cam_dir) > 0 = facing camera
            view_dir = np.array([0.0, 0.0, 1.0])
            cam_to_world_z = (R.T @ view_dir)
            dots = (normals * cam_to_world_z).sum(axis=1)  # (V,)

            visible = dots > 0.05  # facing the camera

            # Bounds check
            valid_x = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w - 1)
            valid_y = (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h - 1)
            valid = visible & valid_x & valid_y

            if not valid.any():
                continue

            # Sample colors with bilinear interpolation.
            px = pts_2d[valid, 0].astype(np.float32)
            py = pts_2d[valid, 1].astype(np.float32)
            colors = self._sample_bilinear(img_rgb, px, py)  # (N, 3)

            if self._blend_mode == "weighted":
                weights = np.maximum(dots[valid], 0.0)
            else:
                weights = np.ones(valid.sum())

            color_acc[valid] += colors * weights[:, None]
            weight_acc[valid] += weights

        # Normalize.
        valid_mask = weight_acc > 1e-8
        vertex_colors = np.zeros((n_verts, 3), dtype=np.float64)
        vertex_colors[valid_mask] = (
            color_acc[valid_mask] / weight_acc[valid_mask, None]
        ).clip(0, 255) / 255.0

        # Fill uncolored vertices with mean color.
        if valid_mask.any() and (~valid_mask).any():
            mean_color = vertex_colors[valid_mask].mean(axis=0)
            vertex_colors[~valid_mask] = mean_color

        mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
        log.info(
            "Vertex colorization done: %.1f%% vertices colored.",
            100.0 * valid_mask.sum() / max(n_verts, 1),
        )
        return mesh

    def save_textured_obj(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        output_path: str,
        texture_image: Optional[np.ndarray] = None,
    ) -> None:
        """
        Export mesh as OBJ with optional MTL and texture image.

        Args:
            mesh:          Open3D TriangleMesh (with vertex colors or UV).
            output_path:   Path to output .obj file.
            texture_image: Optional (H, W, 3) RGB texture image.  If provided,
                           a .png file is saved alongside the .obj.
        """
        import open3d as o3d

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        if texture_image is not None:
            tex_path = Path(output_path).with_suffix(".png")
            cv2.imwrite(str(tex_path), cv2.cvtColor(texture_image, cv2.COLOR_RGB2BGR))
            log.info("Texture image saved: %s", tex_path)

        o3d.io.write_triangle_mesh(
            output_path,
            mesh,
            write_vertex_normals=True,
            write_vertex_colors=True,
        )
        log.info("OBJ exported: %s", output_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_bilinear(
        image: np.ndarray,
        px: np.ndarray,
        py: np.ndarray,
    ) -> np.ndarray:
        """
        Sample pixel values using bilinear interpolation.

        Args:
            image: (H, W, 3) float image.
            px:    (N,) x pixel coordinates.
            py:    (N,) y pixel coordinates.

        Returns:
            (N, 3) sampled colors.
        """
        h, w = image.shape[:2]

        x0 = np.floor(px).astype(int).clip(0, w - 2)
        y0 = np.floor(py).astype(int).clip(0, h - 2)
        x1 = x0 + 1
        y1 = y0 + 1

        wx = (px - x0).astype(np.float64)[:, None]  # fractional weights
        wy = (py - y0).astype(np.float64)[:, None]

        c00 = image[y0, x0]   # (N, 3)
        c10 = image[y1, x0]
        c01 = image[y0, x1]
        c11 = image[y1, x1]

        return (
            c00 * (1 - wy) * (1 - wx)
            + c10 * wy * (1 - wx)
            + c01 * (1 - wy) * wx
            + c11 * wy * wx
        )

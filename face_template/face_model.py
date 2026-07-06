"""
Canonical face mesh template.

The production target is a replaceable face-model layer: FLAME, MICA, DECA,
EMOCA, MediaPipe Face Mesh, or another 3DMM can implement the same conceptual
role.  This module provides a deterministic parametric template that is always
available, allowing the pipeline to produce a complete face mesh even when
heavy external face-model checkpoints are not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class CanonicalFaceTemplateConfig:
    """
    Parameters for the built-in canonical face template.

    The units are millimeter-like relative units.  They are not biometric
    ground truth, but they give the output a stable human-face scale and make
    global reconstruction easier to inspect.
    """

    rows: int = 72
    cols: int = 56
    width_mm: float = 150.0
    height_mm: float = 210.0
    depth_mm: float = 58.0
    nose_height_mm: float = 24.0
    eye_socket_depth_mm: float = 5.0
    mouth_relief_mm: float = 3.0
    default_color_rgb: tuple[float, float, float] = (0.72, 0.56, 0.48)


@dataclass
class CanonicalFaceTemplate:
    """
    A canonical face template with stable topology.

    Attributes:
        vertices: ``(V, 3)`` array in canonical template coordinates.
        triangles: ``(F, 3)`` integer triangle indices.
        normals: ``(V, 3)`` vertex normals.
        uv: ``(V, 2)`` normalized template coordinates in ``[0, 1]``.
        colors: Optional ``(V, 3)`` RGB colors in ``[0, 1]``.
        config: Template configuration used to build this mesh.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    colors: Optional[np.ndarray]
    config: CanonicalFaceTemplateConfig

    @property
    def n_vertices(self) -> int:
        """Number of vertices."""
        return int(self.vertices.shape[0])

    @property
    def n_triangles(self) -> int:
        """Number of triangles."""
        return int(self.triangles.shape[0])

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(min_xyz, max_xyz)`` for the template vertices."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def copy(self) -> "CanonicalFaceTemplate":
        """Return a deep copy of the template arrays."""
        return CanonicalFaceTemplate(
            vertices=self.vertices.copy(),
            triangles=self.triangles.copy(),
            normals=self.normals.copy(),
            uv=self.uv.copy(),
            colors=None if self.colors is None else self.colors.copy(),
            config=self.config,
        )

    def to_open3d_mesh(self) -> "open3d.geometry.TriangleMesh":
        """
        Convert the template to an Open3D triangle mesh.

        Returns:
            Open3D TriangleMesh with normals and optional vertex colors.
        """
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(self.vertices.astype(np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(self.triangles.astype(np.int32))
        if self.colors is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                np.clip(self.colors, 0.0, 1.0).astype(np.float64)
            )
        mesh.compute_vertex_normals()
        return mesh


class ParametricFaceTemplateBuilder:
    """
    Build the deterministic fallback face template.

    The mesh is a dense UV grid warped into a face-like oval with analytic
    relief for nose, eye sockets, cheeks, and lips.  It is deliberately smooth:
    real per-person detail is injected later by the geometry-fusion stage.
    """

    def __init__(self, config: Optional[CanonicalFaceTemplateConfig] = None) -> None:
        self._config = config or CanonicalFaceTemplateConfig()
        if self._config.rows < 8 or self._config.cols < 8:
            raise ValueError("Template rows/cols must be at least 8.")

    def build(self) -> CanonicalFaceTemplate:
        """Build and return a canonical face template."""
        cfg = self._config

        u_vals = np.linspace(-1.0, 1.0, cfg.cols, dtype=np.float64)
        v_vals = np.linspace(-1.0, 1.0, cfg.rows, dtype=np.float64)
        vertices = np.zeros((cfg.rows * cfg.cols, 3), dtype=np.float64)
        uv = np.zeros((cfg.rows * cfg.cols, 2), dtype=np.float64)

        half_w = cfg.width_mm / 2.0
        half_h = cfg.height_mm / 2.0
        base_depth = cfg.depth_mm

        for r, v in enumerate(v_vals):
            # Face oval: narrower at forehead/chin, broader around cheeks.
            cheek_width = 0.58 + 0.42 * (1.0 - abs(v) ** 1.8)
            chin_taper = 1.0 - 0.18 * max(-v - 0.35, 0.0)
            forehead_taper = 1.0 - 0.10 * max(v - 0.55, 0.0)
            row_width = half_w * cheek_width * chin_taper * forehead_taper

            for c, u in enumerate(u_vals):
                idx = r * cfg.cols + c
                x = u * row_width
                y = v * half_h

                # Smooth convex base surface.
                radial = min(1.0, 0.75 * u * u + 0.80 * v * v)
                z = base_depth * np.sqrt(max(0.0, 1.0 - radial)) * 0.55

                # Analytic facial relief.  v is positive upward.  The features
                # are intentionally conservative; per-person evidence is added
                # later by fusion and aligned-crop texture.
                z += 8.0 * self._gaussian(u, v, 0.0, 0.22, 0.07, 0.34)   # nose bridge
                z += cfg.nose_height_mm * self._gaussian(u, v, 0.0, -0.07, 0.13, 0.22)
                z += 8.0 * self._gaussian(u, v, 0.0, -0.23, 0.16, 0.10)  # nose tip/base
                z -= 6.0 * self._gaussian(u, v, -0.10, -0.25, 0.045, 0.04)  # nostril
                z -= 6.0 * self._gaussian(u, v, 0.10, -0.25, 0.045, 0.04)
                z += 8.0 * self._gaussian(u, v, -0.33, -0.10, 0.28, 0.32)
                z += 8.0 * self._gaussian(u, v, 0.33, -0.10, 0.28, 0.32)
                z += 4.0 * self._gaussian(u, v, -0.34, 0.46, 0.22, 0.07)  # brow ridge
                z += 4.0 * self._gaussian(u, v, 0.34, 0.46, 0.22, 0.07)
                z -= 1.65 * cfg.eye_socket_depth_mm * self._gaussian(u, v, -0.34, 0.34, 0.18, 0.10)
                z -= 1.65 * cfg.eye_socket_depth_mm * self._gaussian(u, v, 0.34, 0.34, 0.18, 0.10)
                z += 2.4 * self._gaussian(u, v, -0.34, 0.29, 0.19, 0.035)  # lower eyelid
                z += 2.4 * self._gaussian(u, v, 0.34, 0.29, 0.19, 0.035)
                z += cfg.mouth_relief_mm * self._gaussian(u, v, 0.0, -0.45, 0.29, 0.055)
                z -= 5.0 * self._gaussian(u, v, 0.0, -0.51, 0.30, 0.030)  # mouth crease
                z += 0.85 * cfg.mouth_relief_mm * self._gaussian(u, v, 0.0, -0.58, 0.27, 0.060)
                z -= 3.0 * self._gaussian(u, v, 0.0, -0.70, 0.35, 0.18)

                vertices[idx] = [x, y, z]
                uv[idx] = [(u + 1.0) * 0.5, (v + 1.0) * 0.5]

        triangles = self._build_grid_triangles(cfg.rows, cfg.cols)
        normals = self._estimate_normals(vertices, triangles)
        colors = np.tile(np.asarray(cfg.default_color_rgb, dtype=np.float64), (vertices.shape[0], 1))

        log.info(
            "Built canonical face template: %d vertices, %d triangles.",
            vertices.shape[0],
            triangles.shape[0],
        )
        return CanonicalFaceTemplate(
            vertices=vertices.astype(np.float32),
            triangles=triangles.astype(np.int32),
            normals=normals.astype(np.float32),
            uv=uv.astype(np.float32),
            colors=colors.astype(np.float32),
            config=cfg,
        )

    @staticmethod
    def _gaussian(
        u: float,
        v: float,
        u0: float,
        v0: float,
        su: float,
        sv: float,
    ) -> float:
        """Evaluate an anisotropic Gaussian in normalized UV space."""
        du = (u - u0) / max(su, 1e-6)
        dv = (v - v0) / max(sv, 1e-6)
        return float(np.exp(-0.5 * (du * du + dv * dv)))

    @staticmethod
    def _build_grid_triangles(rows: int, cols: int) -> np.ndarray:
        """Triangulate a regular ``rows x cols`` grid."""
        triangles: list[tuple[int, int, int]] = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                i00 = r * cols + c
                i01 = i00 + 1
                i10 = (r + 1) * cols + c
                i11 = i10 + 1
                triangles.append((i00, i10, i01))
                triangles.append((i01, i10, i11))
        return np.asarray(triangles, dtype=np.int32)

    @staticmethod
    def _estimate_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Estimate area-weighted vertex normals."""
        normals = np.zeros_like(vertices, dtype=np.float64)
        for tri in triangles:
            p0, p1, p2 = vertices[tri]
            n = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(n)
            if norm > 1e-12:
                n = n / norm
                normals[tri] += n

        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-12)

        # Make sure normals generally face the viewer/front direction.
        flip = normals[:, 2].mean() < 0.0
        if flip:
            normals *= -1.0
        return normals

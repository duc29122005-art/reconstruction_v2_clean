"""
Persistent template geometry state for identity-level fusion.

The current template fuser consumes a merged point cloud in one pass. This
state object is the first step toward eKYC-style incremental fusion, where each
observation updates only the vertices it can see with confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from face_template.face_model import CanonicalFaceTemplate
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class GeometryStateUpdate:
    """Summary of one geometry-state update."""

    n_observations: int
    n_vertices_updated: int
    mean_confidence: float
    mean_displacement: float
    rejected_count: int


@dataclass
class IdentityGeometryState:
    """
    Persistent per-vertex reconstruction state for one identity.

    Attributes:
        vertices: Current fused vertex positions.
        normals: Template or current vertex normals.
        confidence: Per-vertex accumulated confidence.
        variance: Per-vertex residual variance proxy.
        visibility_count: Number of accepted observations per vertex.
        last_update_frame: Last frame index that updated each vertex.
        last_observation_id: Last observation id that updated each vertex.
        semantic_regions: Per-vertex region labels.
    """

    vertices: np.ndarray
    normals: np.ndarray
    confidence: np.ndarray
    variance: np.ndarray
    visibility_count: np.ndarray
    last_update_frame: np.ndarray
    last_observation_id: np.ndarray
    semantic_regions: np.ndarray

    @classmethod
    def from_template(cls, template: CanonicalFaceTemplate) -> "IdentityGeometryState":
        """Create a geometry state from a canonical template."""
        vertices = np.asarray(template.vertices, dtype=np.float64).copy()
        normals = np.asarray(template.normals, dtype=np.float64).copy()
        n_vertices = len(vertices)
        return cls(
            vertices=vertices,
            normals=normals,
            confidence=np.zeros(n_vertices, dtype=np.float64),
            variance=np.zeros(n_vertices, dtype=np.float64),
            visibility_count=np.zeros(n_vertices, dtype=np.int32),
            last_update_frame=np.full(n_vertices, -1, dtype=np.int32),
            last_observation_id=np.full(n_vertices, "", dtype=object),
            semantic_regions=cls._semantic_regions_from_uv(template.uv),
        )

    @property
    def n_vertices(self) -> int:
        """Number of vertices in the state."""
        return int(len(self.vertices))

    @property
    def coverage_ratio(self) -> float:
        """Fraction of vertices with at least one accepted update."""
        if self.n_vertices == 0:
            return 0.0
        return float((self.visibility_count > 0).sum() / self.n_vertices)

    def update_vertices(
        self,
        vertex_indices: np.ndarray,
        observed_points: np.ndarray,
        confidences: Optional[np.ndarray] = None,
        frame_idx: int = -1,
        observation_id: str = "",
        residual_blend: float = 0.55,
        tangential_blend: float = 0.20,
        max_displacement: float = 18.0,
        max_residual: float = 36.0,
    ) -> GeometryStateUpdate:
        """
        Update vertices from canonical-space observed points.

        Args:
            vertex_indices: Vertex index for each observed point.
            observed_points: Canonical-space observed points, ``(N, 3)``.
            confidences: Optional confidence values, ``(N,)``.
            frame_idx: Source frame index.
            observation_id: Source observation id.
            residual_blend: Global update strength.
            tangential_blend: Tangential residual fraction.
            max_displacement: Per-update displacement clamp.
            max_residual: Reject observations farther than this from the vertex.
        """
        idx = np.asarray(vertex_indices, dtype=np.int64).reshape(-1)
        pts = np.asarray(observed_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"observed_points must have shape (N, 3), got {pts.shape}.")
        if len(idx) != len(pts):
            raise ValueError("vertex_indices and observed_points must have the same length.")

        if confidences is None:
            conf = np.ones(len(idx), dtype=np.float64)
        else:
            conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
            if len(conf) != len(idx):
                raise ValueError("confidences must match vertex_indices length.")

        valid = (
            (idx >= 0)
            & (idx < self.n_vertices)
            & np.isfinite(pts).all(axis=1)
            & np.isfinite(conf)
            & (conf > 0.0)
        )
        rejected = int((~valid).sum())
        if not valid.any():
            return GeometryStateUpdate(0, 0, 0.0, 0.0, rejected)

        idx = idx[valid]
        pts = pts[valid]
        conf = self._normalize_confidence(conf[valid])

        residuals = pts - self.vertices[idx]
        residual_norms = np.linalg.norm(residuals, axis=1)
        plausible = residual_norms <= float(max_residual)
        rejected += int((~plausible).sum())
        if not plausible.any():
            return GeometryStateUpdate(len(idx), 0, 0.0, 0.0, rejected)

        idx = idx[plausible]
        pts = pts[plausible]
        conf = conf[plausible]

        unique_idx = np.unique(idx)
        displacements: list[float] = []
        updated = 0
        for vertex_idx in unique_idx:
            mask = idx == vertex_idx
            local_conf = conf[mask]
            weight_sum = float(local_conf.sum())
            if weight_sum <= 1e-8:
                continue

            target = (pts[mask] * local_conf[:, None]).sum(axis=0) / weight_sum
            residual = target - self.vertices[vertex_idx]
            normal = self.normals[vertex_idx]
            normal_norm = float(np.linalg.norm(normal))
            if normal_norm <= 1e-8:
                normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                normal = normal / normal_norm

            normal_component = float(np.dot(residual, normal)) * normal
            tangential_component = residual - normal_component
            displacement = normal_component + float(tangential_blend) * tangential_component
            displacement = self._clamp_vector(displacement, float(max_displacement))

            previous_conf = float(self.confidence[vertex_idx])
            update_conf = weight_sum
            alpha = update_conf / max(previous_conf + update_conf, 1e-8)
            alpha = float(np.clip(alpha * float(residual_blend), 0.0, 1.0))

            applied = alpha * displacement
            self.vertices[vertex_idx] += applied
            self.confidence[vertex_idx] = min(previous_conf + update_conf, 1e6)
            self.visibility_count[vertex_idx] += int(mask.sum())
            self.last_update_frame[vertex_idx] = int(frame_idx)
            self.last_observation_id[vertex_idx] = str(observation_id)

            disp_norm = float(np.linalg.norm(applied))
            old_variance = float(self.variance[vertex_idx])
            self.variance[vertex_idx] = 0.90 * old_variance + 0.10 * disp_norm * disp_norm
            displacements.append(disp_norm)
            updated += 1

        mean_conf = float(np.mean(self.confidence[unique_idx])) if len(unique_idx) else 0.0
        mean_disp = float(np.mean(displacements)) if displacements else 0.0
        log.debug(
            "Geometry state update: vertices=%d, mean_conf=%.3f, mean_disp=%.3f.",
            updated,
            mean_conf,
            mean_disp,
        )
        return GeometryStateUpdate(
            n_observations=int(len(idx)),
            n_vertices_updated=updated,
            mean_confidence=mean_conf,
            mean_displacement=mean_disp,
            rejected_count=rejected,
        )

    def region_coverage(self) -> dict[str, float]:
        """Return observed coverage ratio per semantic region."""
        coverage: dict[str, float] = {}
        for region in sorted(set(str(r) for r in self.semantic_regions.tolist())):
            mask = self.semantic_regions == region
            if not mask.any():
                coverage[region] = 0.0
            else:
                coverage[region] = float((self.visibility_count[mask] > 0).sum() / mask.sum())
        return coverage

    @staticmethod
    def _normalize_confidence(confidences: np.ndarray) -> np.ndarray:
        """Normalize arbitrary confidence values to a stable positive range."""
        conf = np.asarray(confidences, dtype=np.float64)
        if conf.size == 0:
            return conf
        lo = float(np.percentile(conf, 5))
        hi = float(np.percentile(conf, 95))
        if hi <= lo + 1e-8:
            return np.ones_like(conf)
        scaled = (conf - lo) / (hi - lo)
        return 0.25 + 0.75 * np.clip(scaled, 0.0, 1.0)

    @staticmethod
    def _clamp_vector(vector: np.ndarray, max_norm: float) -> np.ndarray:
        """Clamp a vector by Euclidean norm."""
        norm = float(np.linalg.norm(vector))
        if norm <= max_norm or norm <= 1e-8:
            return vector
        return vector * (max_norm / norm)

    @staticmethod
    def _semantic_regions_from_uv(uv: np.ndarray) -> np.ndarray:
        """Assign coarse semantic region labels from template UV coordinates."""
        uv_arr = np.asarray(uv, dtype=np.float64)
        regions = np.full(len(uv_arr), "central_face", dtype=object)
        if uv_arr.ndim != 2 or uv_arr.shape[1] != 2:
            return regions

        u = uv_arr[:, 0]
        v = uv_arr[:, 1]
        regions[u < 0.33] = "left_face"
        regions[u > 0.67] = "right_face"
        regions[v < 0.30] = "lower_face"
        regions[v > 0.70] = "upper_face"
        center_mask = (u >= 0.33) & (u <= 0.67) & (v >= 0.30) & (v <= 0.70)
        regions[center_mask] = "central_face"
        return regions


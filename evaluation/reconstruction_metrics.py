"""Quality metrics for reconstructed face geometry."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ReconstructionQualityReport:
    """
    Numeric quality summary for a reconstructed face.

    Attributes:
        n_points: Number of diagnostic point-cloud points.
        n_vertices: Number of mesh vertices.
        n_triangles: Number of mesh triangles.
        bbox_width: Mesh bounding-box width.
        bbox_height: Mesh bounding-box height.
        bbox_depth: Mesh bounding-box depth.
        depth_to_width_ratio: ``bbox_depth / bbox_width``.
        template_coverage_ratio: Fraction of template vertices updated by fusion.
        mean_update_weight: Mean confidence/update strength from fusion.
        status: ``"ok"``, ``"warning"``, or ``"failed"``.
        notes: Human-readable assessment.
    """

    n_points: int
    n_vertices: int
    n_triangles: int
    bbox_width: float
    bbox_height: float
    bbox_depth: float
    depth_to_width_ratio: float
    template_coverage_ratio: float
    mean_update_weight: float
    status: str
    notes: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


class ReconstructionQualityEvaluator:
    """Evaluate reconstructed mesh and diagnostic point cloud."""

    def __init__(
        self,
        min_vertices: int = 1500,
        min_triangles: int = 2500,
        min_depth_width_ratio: float = 0.12,
        min_template_coverage: float = 0.15,
    ) -> None:
        self._min_vertices = int(min_vertices)
        self._min_triangles = int(min_triangles)
        self._min_depth_width_ratio = float(min_depth_width_ratio)
        self._min_template_coverage = float(min_template_coverage)

    def evaluate(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        pointcloud: Optional["open3d.geometry.PointCloud"] = None,
        fusion_metrics: Optional[Dict[str, float]] = None,
    ) -> ReconstructionQualityReport:
        """
        Compute quality metrics.

        Args:
            mesh: Reconstructed mesh.
            pointcloud: Optional diagnostic point cloud.
            fusion_metrics: Optional metrics returned by geometry fusion.

        Returns:
            :class:`ReconstructionQualityReport`.
        """
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        n_points = len(pointcloud.points) if pointcloud is not None else 0
        n_vertices = len(vertices)
        n_triangles = len(triangles)

        if n_vertices > 0:
            bbox_min = vertices.min(axis=0)
            bbox_max = vertices.max(axis=0)
            extent = bbox_max - bbox_min
        else:
            extent = np.zeros(3, dtype=np.float64)

        bbox_width = float(extent[0])
        bbox_height = float(extent[1])
        bbox_depth = float(extent[2])
        depth_ratio = float(bbox_depth / max(bbox_width, 1e-8))

        fusion_metrics = fusion_metrics or {}
        coverage = float(fusion_metrics.get("coverage_ratio", 0.0))
        mean_update = float(fusion_metrics.get("mean_update_weight", 0.0))

        warnings: list[str] = []
        if n_vertices < self._min_vertices:
            warnings.append(f"low vertex count ({n_vertices} < {self._min_vertices})")
        if n_triangles < self._min_triangles:
            warnings.append(f"low triangle count ({n_triangles} < {self._min_triangles})")
        if depth_ratio < self._min_depth_width_ratio:
            warnings.append(
                f"flat geometry (depth/width={depth_ratio:.3f} < {self._min_depth_width_ratio:.3f})"
            )
        if coverage < self._min_template_coverage:
            warnings.append(
                f"low observed coverage ({coverage:.3f} < {self._min_template_coverage:.3f})"
            )

        status = "ok" if not warnings else "warning"
        if n_vertices == 0 or n_triangles == 0:
            status = "failed"
            warnings.append("empty mesh")

        notes = "; ".join(warnings) if warnings else "reconstruction metrics within configured thresholds"
        report = ReconstructionQualityReport(
            n_points=n_points,
            n_vertices=n_vertices,
            n_triangles=n_triangles,
            bbox_width=bbox_width,
            bbox_height=bbox_height,
            bbox_depth=bbox_depth,
            depth_to_width_ratio=depth_ratio,
            template_coverage_ratio=coverage,
            mean_update_weight=mean_update,
            status=status,
            notes=notes,
        )
        log.info(
            "Quality report: status=%s, vertices=%d, triangles=%d, depth/width=%.3f, coverage=%.1f%%.",
            report.status,
            report.n_vertices,
            report.n_triangles,
            report.depth_to_width_ratio,
            100.0 * report.template_coverage_ratio,
        )
        return report

    @staticmethod
    def save(report: ReconstructionQualityReport, output_path: str) -> None:
        """Save a report as JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
        log.info("Reconstruction quality report saved: %s", path)

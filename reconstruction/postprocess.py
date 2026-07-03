"""
PostProcessor — orchestrate the full reconstruction pipeline after DUSt3R.

Combines:
1. PointCloudProcessor  — filter raw DUSt3R point maps
2. MeshGenerator        — Poisson surface reconstruction
3. TextureMapper        — vertex colorization
4. Export               — OBJ, PLY, GLB
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from reconstruction.pointcloud import PointCloudProcessor
from reconstruction.mesh import MeshGenerator
from reconstruction.texture import TextureMapper
from dust3r_module.global_alignment import GlobalAlignmentResult
from dust3r_module.camera import CameraParameters, save_camera_parameters
from dust3r_module.pointmap import ProcessedPointMap

log = get_logger(__name__)


class PostProcessor:
    """
    Coordinate the full post-DUSt3R reconstruction pipeline.

    Args:
        output_folder:  Directory where all outputs will be saved.
        pointcloud_cfg: Config dict for :class:`PointCloudProcessor`.
        mesh_cfg:       Config dict for :class:`MeshGenerator`.
        texture_cfg:    Config dict for :class:`TextureMapper`.
        save_ply:       Save point cloud as PLY.
        save_obj:       Save mesh as OBJ with texture.
        save_glb:       Save mesh as GLB.
        save_cameras:   Save camera parameters as JSON.
    """

    def __init__(
        self,
        output_folder: str = "output",
        pointcloud_cfg: Optional[Dict[str, Any]] = None,
        mesh_cfg: Optional[Dict[str, Any]] = None,
        texture_cfg: Optional[Dict[str, Any]] = None,
        save_ply: bool = True,
        save_obj: bool = True,
        save_glb: bool = True,
        save_cameras: bool = True,
    ) -> None:
        self._output = Path(output_folder)
        self._output.mkdir(parents=True, exist_ok=True)

        pc_cfg = pointcloud_cfg or {}
        self._pc_processor = PointCloudProcessor(**pc_cfg)

        m_cfg = mesh_cfg or {}
        self._mesh_gen = MeshGenerator(**m_cfg)

        t_cfg = texture_cfg or {}
        self._texmapper = TextureMapper(**t_cfg)

        self._save_ply = save_ply
        self._save_obj = save_obj
        self._save_glb = save_glb
        self._save_cameras = save_cameras

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        alignment_result: GlobalAlignmentResult,
        cameras: List[CameraParameters],
        source_images: Optional[List[np.ndarray]] = None,
    ) -> Dict[str, str]:
        """
        Run the full post-processing pipeline.

        Args:
            alignment_result: Output of :class:`~dust3r_module.global_alignment.GlobalAligner`.
            cameras:          Camera parameters extracted from the alignment.
            source_images:    BGR source images for texture mapping (optional).

        Returns:
            Dict mapping output type to saved file path.
        """
        log.info("=" * 60)
        log.info("Starting 3D reconstruction post-processing.")
        log.info("=" * 60)

        output_files: Dict[str, str] = {}

        # ---- 1. Build point cloud ----------------------------------------
        log.info("Generating Point Cloud...")
        if alignment_result.points3d is None or len(alignment_result.points3d) == 0:
            raise RuntimeError(
                "GlobalAlignmentResult contains no 3D points. "
                "Check DUSt3R output and confidence threshold."
            )

        pcd = self._pc_processor.from_arrays(
            alignment_result.points3d,
            alignment_result.colors,
        )

        log.info("Filtering point cloud...")
        pcd = self._pc_processor.process(pcd)

        if self._save_ply:
            ply_path = str(self._output / "face_pointcloud.ply")
            self._pc_processor.save(pcd, ply_path)
            output_files["pointcloud_ply"] = ply_path

        # ---- 2. Mesh reconstruction ---------------------------------------
        log.info("Generating Mesh (Poisson Surface Reconstruction)...")
        mesh = self._mesh_gen.reconstruct(pcd)

        if mesh is None:
            log.error("Mesh generation failed (too few triangles).")
            return output_files

        # ---- 3. Texture mapping ------------------------------------------
        if source_images and cameras:
            log.info("Applying texture mapping...")
            mesh = self._texmapper.colorize_vertices(mesh, source_images, cameras)
        else:
            log.info("No source images provided — skipping texture mapping.")
            mesh.compute_vertex_normals()

        # ---- 4. Export OBJ -----------------------------------------------
        if self._save_obj:
            log.info("Exporting OBJ...")
            obj_path = str(self._output / "face_mesh.obj")
            self._texmapper.save_textured_obj(mesh, obj_path)
            output_files["mesh_obj"] = obj_path

        # ---- 5. Export PLY (mesh) ----------------------------------------
        mesh_ply_path = str(self._output / "face_mesh.ply")
        self._mesh_gen.save(mesh, mesh_ply_path)
        output_files["mesh_ply"] = mesh_ply_path

        # ---- 6. Export GLB -----------------------------------------------
        if self._save_glb:
            log.info("Exporting GLB...")
            glb_path = str(self._output / "face_mesh.glb")
            try:
                self._export_glb(mesh, glb_path)
                output_files["mesh_glb"] = glb_path
            except Exception as exc:
                log.warning("GLB export failed: %s", exc)

        # ---- 7. Camera parameters ----------------------------------------
        if self._save_cameras and cameras:
            cam_path = str(self._output / "cameras.json")
            save_camera_parameters(cameras, cam_path)
            output_files["cameras_json"] = cam_path

        # ---- Summary -------------------------------------------------------
        log.info("=" * 60)
        log.info("Reconstruction complete.  Output files:")
        for key, path in output_files.items():
            log.info("  %-20s %s", key + ":", path)
        log.info("=" * 60)

        return output_files

    def run_from_pointmap(
        self,
        pointmap: ProcessedPointMap,
        cameras: List[CameraParameters],
        source_images: Optional[List[np.ndarray]] = None,
    ) -> Dict[str, str]:
        """
        Alternative entry point: start from a pre-extracted :class:`ProcessedPointMap`.

        Args:
            pointmap:      Pre-extracted point cloud data.
            cameras:       Camera parameters.
            source_images: BGR source images for texture mapping (optional).

        Returns:
            Dict mapping output type to saved file path.
        """
        log.info("Post-processing from ProcessedPointMap (%d points).", pointmap.n_points)

        pcd = self._pc_processor.from_arrays(pointmap.points, pointmap.colors)
        pcd = self._pc_processor.process(pcd)

        mesh = self._mesh_gen.reconstruct(pcd)
        if mesh is None:
            return {}

        if source_images and cameras:
            mesh = self._texmapper.colorize_vertices(mesh, source_images, cameras)

        output_files: Dict[str, str] = {}

        if self._save_ply:
            p = str(self._output / "face_pointcloud.ply")
            self._pc_processor.save(pcd, p)
            output_files["pointcloud_ply"] = p

        if self._save_obj:
            p = str(self._output / "face_mesh.obj")
            self._texmapper.save_textured_obj(mesh, p)
            output_files["mesh_obj"] = p

        p = str(self._output / "face_mesh.ply")
        self._mesh_gen.save(mesh, p)
        output_files["mesh_ply"] = p

        if self._save_cameras and cameras:
            p = str(self._output / "cameras.json")
            save_camera_parameters(cameras, p)
            output_files["cameras_json"] = p

        return output_files

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _export_glb(
        mesh: "open3d.geometry.TriangleMesh",
        output_path: str,
    ) -> None:
        """Export mesh to GLB via trimesh."""
        try:
            import trimesh
            import numpy as np

            vertices = np.asarray(mesh.vertices)
            faces = np.asarray(mesh.triangles)
            vertex_colors = None
            if mesh.has_vertex_colors():
                vc = np.asarray(mesh.vertex_colors)
                vertex_colors = (vc * 255).clip(0, 255).astype(np.uint8)

            tm = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                vertex_colors=vertex_colors,
                process=False,
            )
            tm.export(output_path)
            log.info("GLB saved: %s", output_path)

        except ImportError:
            # Fallback: use Open3D's built-in GLB support if available
            import open3d as o3d
            o3d.io.write_triangle_mesh(output_path, mesh)
            log.info("GLB saved via Open3D: %s", output_path)

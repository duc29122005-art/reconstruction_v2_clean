"""
Template-guided post-processing for single-video face reconstruction.

Instead of using Poisson reconstruction as the final topology, this processor
uses a canonical face template and fuses DUSt3R geometry into it.  The result is
a complete, inspectable face mesh even when the input face is small or sparse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from dust3r_module.camera import CameraParameters, save_camera_parameters
from dust3r_module.global_alignment import GlobalAlignmentResult
from evaluation.reconstruction_metrics import ReconstructionQualityEvaluator
from face_template.face_model import (
    CanonicalFaceTemplate,
    CanonicalFaceTemplateConfig,
    ParametricFaceTemplateBuilder,
)
from face_template.mica_adapter import MICAAdapter, MICAAdapterConfig
from fusion.geometry_fusion import FaceGeometryFuser
from reconstruction.mesh import MeshGenerator
from reconstruction.texture import TextureMapper
from utils.logger import get_logger

log = get_logger(__name__)


class TemplateFusionPostProcessor:
    """
    Produce a complete face mesh by fusing DUSt3R points into a face template.

    Args:
        output_folder: Directory where outputs are saved.
        template_cfg: Config for the built-in canonical face template.
        fusion_cfg: Config for :class:`fusion.geometry_fusion.FaceGeometryFuser`.
        texture_cfg: Config for :class:`reconstruction.texture.TextureMapper`.
        evaluation_cfg: Config for quality-report thresholds.
        save_ply: Save diagnostic point cloud and mesh PLY.
        save_obj: Save OBJ mesh with vertex colors.
        save_glb: Save GLB mesh.
        save_cameras: Save DUSt3R camera JSON.
    """

    def __init__(
        self,
        output_folder: str = "output",
        template_cfg: Optional[Dict[str, Any]] = None,
        face_model_cfg: Optional[Dict[str, Any]] = None,
        fusion_cfg: Optional[Dict[str, Any]] = None,
        texture_cfg: Optional[Dict[str, Any]] = None,
        evaluation_cfg: Optional[Dict[str, Any]] = None,
        save_ply: bool = True,
        save_obj: bool = True,
        save_glb: bool = True,
        save_cameras: bool = True,
    ) -> None:
        self._output = Path(output_folder)
        self._output.mkdir(parents=True, exist_ok=True)

        template_cfg = template_cfg or {}
        self._template_config = CanonicalFaceTemplateConfig(
            rows=int(template_cfg.get("rows", 72)),
            cols=int(template_cfg.get("cols", 56)),
            width_mm=float(template_cfg.get("width_mm", 150.0)),
            height_mm=float(template_cfg.get("height_mm", 210.0)),
            depth_mm=float(template_cfg.get("depth_mm", 58.0)),
            nose_height_mm=float(template_cfg.get("nose_height_mm", 24.0)),
            eye_socket_depth_mm=float(template_cfg.get("eye_socket_depth_mm", 5.0)),
            mouth_relief_mm=float(template_cfg.get("mouth_relief_mm", 3.0)),
        )
        self._face_model_cfg = face_model_cfg or {}

        fusion_cfg = fusion_cfg or {}
        self._fuser = FaceGeometryFuser(
            knn=int(fusion_cfg.get("knn", 8)),
            max_neighbor_distance_mm=float(fusion_cfg.get("max_neighbor_distance_mm", 28.0)),
            residual_blend=float(fusion_cfg.get("residual_blend", 0.55)),
            tangential_blend=float(fusion_cfg.get("tangential_blend", 0.20)),
            max_displacement_mm=float(fusion_cfg.get("max_displacement_mm", 18.0)),
            min_points=int(fusion_cfg.get("min_points", 500)),
            smoothing_iterations=int(fusion_cfg.get("smoothing_iterations", 1)),
        )

        texture_cfg = texture_cfg or {}
        self._texmapper = TextureMapper(
            texture_size=int(texture_cfg.get("texture_size", 2048)),
            blend_mode=str(texture_cfg.get("blending", "weighted")),
        )
        self._use_aligned_crop_colors = bool(
            texture_cfg.get("use_aligned_crop_colors", True)
        )
        self._save_uv_texture = bool(texture_cfg.get("save_uv_texture", True))
        self._uv_texture_size = max(256, int(texture_cfg.get("texture_size", 2048)))
        self._max_aligned_texture_frames = max(
            1,
            int(texture_cfg.get("max_aligned_texture_frames", 12)),
        )

        evaluation_cfg = evaluation_cfg or {}
        self._evaluator = ReconstructionQualityEvaluator(
            min_vertices=int(evaluation_cfg.get("min_vertices", 1500)),
            min_triangles=int(evaluation_cfg.get("min_triangles", 2500)),
            min_depth_width_ratio=float(evaluation_cfg.get("min_depth_width_ratio", 0.12)),
            min_template_coverage=float(evaluation_cfg.get("min_template_coverage", 0.15)),
        )

        self._save_ply = bool(save_ply)
        self._save_obj = bool(save_obj)
        self._save_glb = bool(save_glb)
        self._save_cameras = bool(save_cameras)

    def run(
        self,
        alignment_result: GlobalAlignmentResult,
        cameras: List[CameraParameters],
        source_images: Optional[List[np.ndarray]] = None,
        project_texture: bool = False,
    ) -> Dict[str, str]:
        """
        Run template-fusion post-processing.

        Args:
            alignment_result: DUSt3R global alignment result.
            cameras: Camera parameters from DUSt3R.
            source_images: Optional BGR images for camera projection texture.
            project_texture: Whether to re-project source images onto the fused
                template mesh.  Disabled by default because DUSt3R pose
                convention must be verified before using it for template-space
                texture projection.

        Returns:
            Dict mapping output labels to file paths.
        """
        import open3d as o3d

        if alignment_result.points3d is None or len(alignment_result.points3d) == 0:
            raise RuntimeError(
                "GlobalAlignmentResult contains no 3D points; cannot run template fusion."
            )

        log.info("=" * 60)
        log.info("Starting Template-Guided Face Geometry Fusion.")
        log.info("=" * 60)

        template = self._build_face_template(source_images)
        fusion_result = self._fuser.fuse(
            template=template,
            points=alignment_result.points3d,
            colors=alignment_result.colors,
            confidences=alignment_result.confidences,
        )
        mesh = fusion_result.mesh

        if self._use_aligned_crop_colors and source_images:
            log.info("Applying canonical UV colors from aligned face crops.")
            mesh = self._colorize_from_aligned_crops(mesh, template.uv, source_images)

        if project_texture and source_images and cameras:
            log.info("Applying camera-projection texture to fused template mesh.")
            mesh = self._texmapper.colorize_vertices(mesh, source_images, cameras)
        else:
            log.info("Using fused vertex colors; camera-projection texture disabled.")

        output_files: Dict[str, str] = {}

        if self._save_ply:
            pcd_path = str(self._output / "face_pointcloud_template_space.ply")
            o3d.io.write_point_cloud(pcd_path, fusion_result.diagnostic_pointcloud)
            output_files["pointcloud_ply"] = pcd_path
            log.info("Template-space point cloud saved: %s", pcd_path)

        if self._save_obj:
            obj_path = str(self._output / "face_mesh.obj")
            texture_image = None
            if (
                self._save_uv_texture
                and self._use_aligned_crop_colors
                and source_images
            ):
                texture_image = self._build_aligned_crop_texture(source_images)

            if texture_image is not None:
                texture_path = self._export_uv_textured_obj(
                    mesh=mesh,
                    uv=template.uv,
                    texture_rgb=texture_image,
                    output_path=obj_path,
                )
                output_files["texture_png"] = texture_path
                blender_files = self._create_blender_import_package(
                    obj_path=obj_path,
                    texture_path=texture_path,
                )
                output_files.update(blender_files)
            else:
                self._texmapper.save_textured_obj(mesh, obj_path)
            output_files["mesh_obj"] = obj_path

        mesh_ply_path = str(self._output / "face_mesh.ply")
        MeshGenerator(min_triangles=0).save(mesh, mesh_ply_path)
        output_files["mesh_ply"] = mesh_ply_path

        if self._save_glb:
            glb_path = str(self._output / "face_mesh.glb")
            try:
                self._export_glb(mesh, glb_path)
                output_files["mesh_glb"] = glb_path
            except Exception as exc:
                log.warning("GLB export failed: %s", exc)

        if self._save_cameras and cameras:
            cam_path = str(self._output / "cameras.json")
            save_camera_parameters(cameras, cam_path)
            output_files["cameras_json"] = cam_path

        report = self._evaluator.evaluate(
            mesh=mesh,
            pointcloud=fusion_result.diagnostic_pointcloud,
            fusion_metrics=fusion_result.metrics,
        )
        report_path = str(self._output / "quality_report.json")
        self._evaluator.save(report, report_path)
        output_files["quality_report_json"] = report_path

        log.info("=" * 60)
        log.info("Template fusion reconstruction complete. Output files:")
        for key, path in output_files.items():
            log.info("  %-24s %s", key + ":", path)
        log.info("=" * 60)
        return output_files

    def _build_face_template(
        self,
        source_images: Optional[List[np.ndarray]],
    ) -> CanonicalFaceTemplate:
        """
        Build the canonical topology for this reconstruction.

        `analytic` is the always-available fallback. `mica` runs the external
        MICA repo and uses its metrically scaled neutral identity mesh.
        """
        backend = str(self._face_model_cfg.get("backend", "analytic")).lower()
        if backend in {"analytic", "parametric", "fallback"}:
            log.info("Using analytic canonical face template backend.")
            return ParametricFaceTemplateBuilder(self._template_config).build()

        if backend == "mica":
            if not source_images:
                raise RuntimeError("face_model.backend='mica' requires source face images.")
            mica_cfg = self._face_model_cfg.get("mica", {})
            adapter = MICAAdapter(
                MICAAdapterConfig(
                    mica_root=str(mica_cfg.get("root", "")),
                    checkpoint_path=str(mica_cfg.get("checkpoint_path", "")),
                    python_executable=str(mica_cfg.get("python_executable", "")),
                    max_input_frames=int(mica_cfg.get("max_input_frames", 5)),
                    timeout_sec=int(mica_cfg.get("timeout_sec", 900)),
                    keep_workdir=bool(mica_cfg.get("keep_workdir", False)),
                    fallback_to_analytic=bool(mica_cfg.get("fallback_to_analytic", True)),
                )
            )
            try:
                fit = adapter.fit_from_images(
                    source_images,
                    output_dir=self._output,
                )
                log.info(
                    "Using MICA face-model backend: %d mesh output(s).",
                    len(fit.mesh_paths),
                )
                return fit.template
            except Exception as exc:
                if bool(mica_cfg.get("fallback_to_analytic", True)):
                    log.warning(
                        "MICA backend unavailable (%s). Falling back to analytic template.",
                        exc,
                    )
                    return ParametricFaceTemplateBuilder(self._template_config).build()
                raise

        raise ValueError(
            "face_model.backend must be 'analytic' or 'mica', "
            f"got {backend!r}."
        )

    def _create_blender_import_package(
        self,
        obj_path: str,
        texture_path: str,
    ) -> Dict[str, str]:
        """
        Create a clean Blender import folder with only the required OBJ assets.

        The main output directory intentionally contains diagnostic files such
        as point clouds, GLB, PLY, cameras, and logs.  Importing all of them into
        Blender creates duplicate meshes and dense point clouds on top of the
        final face.  This package keeps the artist/reviewer path unambiguous.
        """
        import shutil

        obj = Path(obj_path)
        mtl = obj.with_suffix(".mtl")
        texture = Path(texture_path)
        package_dir = self._output / "blender_import"
        package_dir.mkdir(parents=True, exist_ok=True)

        copied: Dict[str, str] = {}
        for src in (obj, mtl, texture):
            if not src.exists():
                log.warning("Blender package skipped missing file: %s", src)
                continue
            dst = package_dir / src.name
            shutil.copy2(src, dst)
            copied[f"blender_{src.suffix.lstrip('.')}"] = str(dst)

        readme_path = package_dir / "IMPORT_IN_BLENDER.txt"
        readme_path.write_text(
            "\n".join(
                [
                    "Import only face_mesh.obj in this folder.",
                    "Keep face_mesh.mtl and face_mesh_texture.png next to it.",
                    "Do not import face_mesh.ply, face_mesh.glb, or face_pointcloud_template_space.ply together with this OBJ.",
                    "Those files are alternative/diagnostic exports and will overlap the final face in Blender.",
                    "Use Material Preview or Rendered viewport to see the texture.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        copied["blender_readme"] = str(readme_path)
        log.info("Blender import package saved: %s", package_dir)
        return copied

    def _build_aligned_crop_texture(
        self,
        source_images: List[np.ndarray],
    ) -> Optional[np.ndarray]:
        """
        Build a canonical RGB texture atlas from aligned face crops.

        The built-in template uses canonical UV coordinates that match the
        aligned crop coordinate system: left-to-right maps to U and forehead to
        chin maps to V.  A median texture is robust for small video faces because
        it suppresses occasional blink frames, tracking jitter, and side-view
        stretching without inventing a new identity texture.
        """
        import cv2

        resized_images: list[np.ndarray] = []
        for img_bgr in self._select_texture_images(source_images):
            if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(
                img_rgb,
                (self._uv_texture_size, self._uv_texture_size),
                interpolation=cv2.INTER_LANCZOS4,
            )
            resized_images.append(resized.astype(np.float32))

        if not resized_images:
            log.warning("No valid aligned crops available for UV texture export.")
            return None

        texture = np.median(np.stack(resized_images, axis=0), axis=0)
        texture = self._enhance_texture_detail(texture.astype(np.uint8))
        log.info(
            "Canonical UV texture built from %d aligned crops at %dx%d.",
            len(resized_images),
            self._uv_texture_size,
            self._uv_texture_size,
        )
        return texture

    @staticmethod
    def _enhance_texture_detail(texture_rgb: np.ndarray) -> np.ndarray:
        """Apply conservative local contrast and sharpening to a UV texture."""
        import cv2

        lab = cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
        enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

        blurred = cv2.GaussianBlur(enhanced_rgb, (0, 0), sigmaX=0.8)
        sharpened = cv2.addWeighted(enhanced_rgb, 1.35, blurred, -0.35, 0.0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _export_uv_textured_obj(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        uv: np.ndarray,
        texture_rgb: np.ndarray,
        output_path: str,
    ) -> str:
        """
        Export a Blender-friendly OBJ with explicit UVs, MTL, and PNG texture.

        Open3D's OBJ writer stores vertex colors, but many DCC tools display
        those poorly or ignore them.  Writing `vt` coordinates and a material
        with `map_Kd` makes the real aligned face crop texture visible in
        Blender, MeshLab, and common web conversion tools.
        """
        import cv2

        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        triangles = np.asarray(mesh.triangles, dtype=np.int64)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)

        if len(vertices) == 0 or len(triangles) == 0:
            raise ValueError("Cannot export UV OBJ: mesh has no vertices or triangles.")
        if len(uv) != len(vertices):
            raise ValueError(
                f"Cannot export UV OBJ: uv count {len(uv)} != vertex count {len(vertices)}."
            )

        obj_path = Path(output_path)
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        texture_path = obj_path.with_name(f"{obj_path.stem}_texture.png")
        mtl_path = obj_path.with_suffix(".mtl")

        cv2.imwrite(str(texture_path), cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2BGR))

        material_name = "face_template_texture"
        with mtl_path.open("w", encoding="utf-8", newline="\n") as mtl_file:
            mtl_file.write(f"newmtl {material_name}\n")
            mtl_file.write("Ka 1.000000 1.000000 1.000000\n")
            mtl_file.write("Kd 1.000000 1.000000 1.000000\n")
            mtl_file.write("Ks 0.000000 0.000000 0.000000\n")
            mtl_file.write("d 1.000000\n")
            mtl_file.write("illum 2\n")
            mtl_file.write(f"map_Kd {texture_path.name}\n")

        clipped_uv = np.clip(uv.astype(np.float64), 0.0, 1.0)
        with obj_path.open("w", encoding="utf-8", newline="\n") as obj_file:
            obj_file.write(f"mtllib {mtl_path.name}\n")
            obj_file.write("o Face3D_TemplateFusion\n")

            for x, y, z in vertices:
                obj_file.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")

            for u_coord, v_coord in clipped_uv:
                obj_file.write(f"vt {u_coord:.9f} {v_coord:.9f}\n")

            for nx, ny, nz in normals:
                obj_file.write(f"vn {nx:.9f} {ny:.9f} {nz:.9f}\n")

            obj_file.write(f"usemtl {material_name}\n")
            for tri in triangles:
                i0, i1, i2 = (int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1)
                obj_file.write(
                    f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}\n"
                )

        log.info("UV textured OBJ exported: %s", obj_path)
        log.info("MTL saved: %s", mtl_path)
        log.info("Texture image saved: %s", texture_path)
        return str(texture_path)

    @staticmethod
    def _export_glb(
        mesh: "open3d.geometry.TriangleMesh",
        output_path: str,
    ) -> None:
        """Export an Open3D mesh to GLB using trimesh when available."""
        try:
            import trimesh

            vertices = np.asarray(mesh.vertices)
            faces = np.asarray(mesh.triangles)
            vertex_colors = None
            if mesh.has_vertex_colors():
                vc = np.asarray(mesh.vertex_colors)
                vertex_colors = (vc * 255).clip(0, 255).astype(np.uint8)

            trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                vertex_colors=vertex_colors,
                process=False,
            ).export(output_path)
            log.info("GLB saved: %s", output_path)
        except ImportError:
            import open3d as o3d

            o3d.io.write_triangle_mesh(output_path, mesh)
            log.info("GLB saved via Open3D: %s", output_path)

    def _colorize_from_aligned_crops(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        uv: np.ndarray,
        source_images: List[np.ndarray],
    ) -> "open3d.geometry.TriangleMesh":
        """
        Color template vertices by sampling aligned face crops in canonical UV.

        The selected frames are already aligned to a common face coordinate
        system by InsightFace landmarks.  Sampling them through template UV
        preserves eyes, eyebrows, lips, moles, and skin-tone cues even when
        DUSt3R camera poses are too uncertain for projection texture.
        """
        import cv2
        import open3d as o3d

        n_vertices = len(mesh.vertices)
        if len(uv) != n_vertices:
            log.warning(
                "Cannot apply aligned crop colors: uv=%d, vertices=%d.",
                len(uv),
                n_vertices,
            )
            return mesh

        images = self._select_texture_images(source_images)
        sampled_colors: list[np.ndarray] = []

        for img_bgr in images:
            if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
            h, w = img_rgb.shape[:2]

            px = np.clip(uv[:, 0], 0.0, 1.0) * (w - 1)
            py = (1.0 - np.clip(uv[:, 1], 0.0, 1.0)) * (h - 1)
            sampled_colors.append(self._sample_bilinear(img_rgb, px, py))

        if not sampled_colors:
            log.warning("No valid aligned crops available for template coloring.")
            return mesh

        # Median blending is robust to side-view stretch, blink frames, and
        # small alignment errors while keeping real face appearance.
        colors = np.median(np.stack(sampled_colors, axis=0), axis=0)
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))
        log.info(
            "Aligned crop coloring done: %d vertices from %d crops.",
            n_vertices,
            len(sampled_colors),
        )
        return mesh

    def _select_texture_images(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Pick an evenly spaced subset of aligned crops for texture blending."""
        if len(images) <= self._max_aligned_texture_frames:
            return list(images)
        indices = np.linspace(
            0,
            len(images) - 1,
            self._max_aligned_texture_frames,
            dtype=int,
        )
        return [images[int(i)] for i in indices]

    @staticmethod
    def _sample_bilinear(
        image: np.ndarray,
        px: np.ndarray,
        py: np.ndarray,
    ) -> np.ndarray:
        """Sample RGB image colors at floating-point pixel coordinates."""
        h, w = image.shape[:2]
        x0 = np.floor(px).astype(int).clip(0, w - 2)
        y0 = np.floor(py).astype(int).clip(0, h - 2)
        x1 = x0 + 1
        y1 = y0 + 1

        wx = (px - x0).astype(np.float64)[:, None]
        wy = (py - y0).astype(np.float64)[:, None]

        c00 = image[y0, x0]
        c01 = image[y0, x1]
        c10 = image[y1, x0]
        c11 = image[y1, x1]
        return (
            c00 * (1.0 - wx) * (1.0 - wy)
            + c01 * wx * (1.0 - wy)
            + c10 * (1.0 - wx) * wy
            + c11 * wx * wy
        )

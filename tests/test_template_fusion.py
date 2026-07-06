"""Unit tests for template-guided reconstruction modules."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_face_enhancer_returns_target_size() -> None:
    from enhancement.face_enhancer import FaceEnhancer

    image = np.random.randint(0, 255, (60, 60, 3), dtype=np.uint8)
    enhancer = FaceEnhancer(enabled=True, target_size=512)
    result = enhancer.enhance(image)

    assert result.image.shape == (512, 512, 3)
    assert result.image.dtype == np.uint8
    assert result.sharpness_after >= 0.0


def test_parametric_template_builds_valid_mesh() -> None:
    from face_template.face_model import (
        CanonicalFaceTemplateConfig,
        ParametricFaceTemplateBuilder,
    )

    template = ParametricFaceTemplateBuilder(
        CanonicalFaceTemplateConfig(rows=16, cols=12)
    ).build()

    assert template.vertices.shape == (16 * 12, 3)
    assert template.triangles.shape[1] == 3
    assert template.normals.shape == template.vertices.shape
    assert template.n_triangles == (16 - 1) * (12 - 1) * 2


def test_geometry_fuser_updates_template_with_synthetic_points() -> None:
    pytest.importorskip("open3d")

    from face_template.face_model import (
        CanonicalFaceTemplateConfig,
        ParametricFaceTemplateBuilder,
    )
    from fusion.geometry_fusion import FaceGeometryFuser

    template = ParametricFaceTemplateBuilder(
        CanonicalFaceTemplateConfig(rows=24, cols=18)
    ).build()
    rng = np.random.default_rng(7)
    sample_idx = rng.choice(template.n_vertices, size=600, replace=True)
    points = template.vertices[sample_idx].astype(np.float64)
    points += rng.normal(0.0, 2.0, size=points.shape)
    points[:, 2] += 4.0
    colors = np.full((len(points), 3), [180, 140, 120], dtype=np.uint8)
    conf = np.full(len(points), 5.0, dtype=np.float32)

    fuser = FaceGeometryFuser(min_points=100, smoothing_iterations=0)
    result = fuser.fuse(template, points, colors=colors, confidences=conf)

    assert len(result.mesh.vertices) == template.n_vertices
    assert len(result.mesh.triangles) == template.n_triangles
    assert result.metrics["vertices_updated"] > 0
    assert result.metrics["coverage_ratio"] > 0.0


def test_reconstruction_quality_report(tmp_path) -> None:
    pytest.importorskip("open3d")

    import open3d as o3d
    from evaluation.reconstruction_metrics import ReconstructionQualityEvaluator

    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=8)
    mesh.compute_vertex_normals()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.random.rand(100, 3))

    evaluator = ReconstructionQualityEvaluator(
        min_vertices=1,
        min_triangles=1,
        min_depth_width_ratio=0.01,
        min_template_coverage=0.0,
    )
    report = evaluator.evaluate(
        mesh,
        pcd,
        fusion_metrics={"coverage_ratio": 0.5, "mean_update_weight": 0.4},
    )
    assert report.status == "ok"

    path = tmp_path / "quality_report.json"
    evaluator.save(report, str(path))
    assert path.exists()


def test_template_postprocessor_colors_from_aligned_crop(tmp_path) -> None:
    pytest.importorskip("open3d")

    import numpy as np
    from face_template.face_model import (
        CanonicalFaceTemplateConfig,
        ParametricFaceTemplateBuilder,
    )
    from reconstruction.template_postprocess import TemplateFusionPostProcessor

    template = ParametricFaceTemplateBuilder(
        CanonicalFaceTemplateConfig(rows=12, cols=10)
    ).build()
    mesh = template.to_open3d_mesh()

    # Horizontal/vertical gradient makes UV sampling easy to verify.
    h, w = 64, 64
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]  # B
    img[..., 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]  # G
    img[..., 2] = 128  # R

    proc = TemplateFusionPostProcessor(output_folder=str(tmp_path / "template_color"))
    colored = proc._colorize_from_aligned_crops(mesh, template.uv, [img])

    colors = np.asarray(colored.vertex_colors)
    assert colors.shape == (template.n_vertices, 3)
    assert colors.std(axis=0).sum() > 0.01


def test_template_postprocessor_exports_uv_textured_obj(tmp_path) -> None:
    pytest.importorskip("open3d")

    from face_template.face_model import (
        CanonicalFaceTemplateConfig,
        ParametricFaceTemplateBuilder,
    )
    from reconstruction.template_postprocess import TemplateFusionPostProcessor

    template = ParametricFaceTemplateBuilder(
        CanonicalFaceTemplateConfig(rows=12, cols=10)
    ).build()
    mesh = template.to_open3d_mesh()
    texture_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    texture_rgb[..., 0] = 180
    texture_rgb[..., 1] = np.linspace(80, 220, 128, dtype=np.uint8)[None, :]
    texture_rgb[..., 2] = 120

    output_dir = tmp_path / "uv_export"
    proc = TemplateFusionPostProcessor(output_folder=str(output_dir))
    obj_path = output_dir / "face_mesh.obj"
    texture_path = proc._export_uv_textured_obj(
        mesh=mesh,
        uv=template.uv,
        texture_rgb=texture_rgb,
        output_path=str(obj_path),
    )

    mtl_path = output_dir / "face_mesh.mtl"
    assert obj_path.exists()
    assert mtl_path.exists()
    assert os.path.exists(texture_path)

    obj_text = obj_path.read_text(encoding="utf-8")
    mtl_text = mtl_path.read_text(encoding="utf-8")
    assert "vt " in obj_text
    assert "usemtl face_template_texture" in obj_text
    assert "map_Kd face_mesh_texture.png" in mtl_text
    assert "/1" in obj_text

    package = proc._create_blender_import_package(
        obj_path=str(obj_path),
        texture_path=texture_path,
    )
    package_dir = output_dir / "blender_import"
    assert (package_dir / "face_mesh.obj").exists()
    assert (package_dir / "face_mesh.mtl").exists()
    assert (package_dir / "face_mesh_texture.png").exists()
    assert (package_dir / "IMPORT_IN_BLENDER.txt").exists()
    assert package["blender_readme"].endswith("IMPORT_IN_BLENDER.txt")


def test_mica_adapter_loads_meshes_as_template(tmp_path) -> None:
    pytest.importorskip("trimesh")

    from face_template.mica_adapter import MICAAdapter

    mesh_path = tmp_path / "mesh.obj"
    mesh_path.write_text(
        "\n".join(
            [
                "v -1.0 -1.0 0.0",
                "v 1.0 -1.0 0.0",
                "v 1.0 1.0 0.4",
                "v -1.0 1.0 0.2",
                "f 1 2 3",
                "f 1 3 4",
                "",
            ]
        ),
        encoding="utf-8",
    )

    template = MICAAdapter.load_meshes_as_template([mesh_path])

    assert template.n_vertices == 4
    assert template.n_triangles == 2
    assert template.vertices.shape == (4, 3)
    assert template.uv.shape == (4, 2)
    assert np.isfinite(template.normals).all()


def test_template_postprocessor_mica_fallback(tmp_path) -> None:
    from reconstruction.template_postprocess import TemplateFusionPostProcessor

    proc = TemplateFusionPostProcessor(
        output_folder=str(tmp_path / "mica_fallback"),
        face_model_cfg={
            "backend": "mica",
            "mica": {
                "root": str(tmp_path / "missing_mica"),
                "fallback_to_analytic": True,
            },
        },
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    template = proc._build_face_template([image])

    assert template.n_vertices > 0
    assert template.n_triangles > 0

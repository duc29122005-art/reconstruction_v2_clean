"""Unit tests for reconstruction/ module (PointCloud, Mesh, Texture)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try importing open3d; skip all tests if not available.
try:
    import open3d as o3d
    _HAS_O3D = True
except ImportError:
    _HAS_O3D = False

pytestmark = pytest.mark.skipif(not _HAS_O3D, reason="open3d not installed")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def random_pointcloud():
    """Create a random Open3D PointCloud (sphere-like)."""
    n = 2000
    theta = np.random.uniform(0, np.pi, n)
    phi = np.random.uniform(0, 2 * np.pi, n)
    r = np.random.uniform(0.9, 1.1, n)
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    points = np.stack([x, y, z], axis=1).astype(np.float64)
    colors = np.random.rand(n, 3).astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


# ---------------------------------------------------------------------------
# PointCloudProcessor
# ---------------------------------------------------------------------------

class TestPointCloudProcessor:

    def test_from_arrays(self):
        from reconstruction.pointcloud import PointCloudProcessor
        proc = PointCloudProcessor()
        pts = np.random.rand(500, 3).astype(np.float32)
        col = np.random.randint(0, 255, (500, 3), dtype=np.uint8)
        pcd = proc.from_arrays(pts, col)
        assert len(pcd.points) == 500
        assert pcd.has_colors()

    def test_from_arrays_no_color(self):
        from reconstruction.pointcloud import PointCloudProcessor
        proc = PointCloudProcessor()
        pts = np.random.rand(100, 3).astype(np.float32)
        pcd = proc.from_arrays(pts)
        assert len(pcd.points) == 100

    def test_downsample(self, random_pointcloud):
        from reconstruction.pointcloud import PointCloudProcessor
        proc = PointCloudProcessor(voxel_size=0.1)
        downsampled = proc.downsample(random_pointcloud)
        # Should have fewer points after downsampling.
        assert len(downsampled.points) <= len(random_pointcloud.points)

    def test_statistical_outlier_removal(self, random_pointcloud):
        from reconstruction.pointcloud import PointCloudProcessor
        # Add extreme outlier points.
        import open3d as o3d
        outlier_pts = np.array([[10.0, 10.0, 10.0], [-10.0, -10.0, -10.0]])
        pts_all = np.vstack([
            np.asarray(random_pointcloud.points),
            outlier_pts,
        ])
        pcd_with_outliers = o3d.geometry.PointCloud()
        pcd_with_outliers.points = o3d.utility.Vector3dVector(pts_all)

        proc = PointCloudProcessor(stat_nb_neighbors=20, stat_std_ratio=2.0)
        cleaned = proc.remove_statistical_outliers(pcd_with_outliers)
        assert len(cleaned.points) < len(pcd_with_outliers.points)

    def test_estimate_normals(self, random_pointcloud):
        from reconstruction.pointcloud import PointCloudProcessor
        proc = PointCloudProcessor()
        pcd_with_normals = proc.estimate_normals(random_pointcloud)
        assert pcd_with_normals.has_normals()
        assert len(pcd_with_normals.normals) == len(pcd_with_normals.points)

    def test_save_load(self, random_pointcloud, tmp_path):
        from reconstruction.pointcloud import PointCloudProcessor
        proc = PointCloudProcessor()
        path = str(tmp_path / "test.ply")
        proc.save(random_pointcloud, path)
        loaded = proc.load(path)
        assert len(loaded.points) == len(random_pointcloud.points)


# ---------------------------------------------------------------------------
# MeshGenerator
# ---------------------------------------------------------------------------

class TestMeshGenerator:

    @pytest.fixture
    def dense_sphere_pcd(self):
        """Dense sphere point cloud with normals for Poisson reconstruction."""
        n = 5000
        theta = np.random.uniform(0, np.pi, n)
        phi = np.random.uniform(0, 2 * np.pi, n)
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        points = np.stack([x, y, z], axis=1)
        normals = points.copy()  # outward normals for sphere

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.normals = o3d.utility.Vector3dVector(normals)
        return pcd

    def test_reconstruct_sphere(self, dense_sphere_pcd):
        from reconstruction.mesh import MeshGenerator
        gen = MeshGenerator(poisson_depth=6, min_triangles=100)
        mesh = gen.reconstruct(dense_sphere_pcd)
        assert mesh is not None
        assert len(mesh.triangles) >= 100

    def test_reconstruct_requires_normals(self):
        from reconstruction.mesh import MeshGenerator
        gen = MeshGenerator(poisson_depth=6)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.random.rand(100, 3))
        # No normals — should raise ValueError.
        with pytest.raises(ValueError, match="normals"):
            gen.reconstruct(pcd)

    def test_save_load_ply(self, dense_sphere_pcd, tmp_path):
        from reconstruction.mesh import MeshGenerator
        gen = MeshGenerator(poisson_depth=5, min_triangles=0)
        mesh = gen.reconstruct(dense_sphere_pcd)
        if mesh is None:
            pytest.skip("Reconstruction produced no mesh.")
        path = str(tmp_path / "test_mesh.ply")
        gen.save(mesh, path)
        loaded = gen.load(path)
        assert len(loaded.vertices) > 0

    def test_smooth(self, dense_sphere_pcd):
        from reconstruction.mesh import MeshGenerator
        gen = MeshGenerator(poisson_depth=5, min_triangles=0)
        mesh = gen.reconstruct(dense_sphere_pcd)
        if mesh is None:
            pytest.skip("Reconstruction produced no mesh.")
        smoothed = gen.smooth(mesh, n_iter=2)
        assert len(smoothed.triangles) > 0


# ---------------------------------------------------------------------------
# TextureMapper
# ---------------------------------------------------------------------------

class TestTextureMapper:

    @pytest.fixture
    def simple_mesh_and_cameras(self):
        """Simple planar mesh + one camera looking at it."""
        from dust3r_module.camera import CameraParameters

        # Unit square in XY plane
        verts = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        normals = np.tile([0, 0, 1], (4, 1)).astype(np.float64)

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(tris)
        mesh.vertex_normals = o3d.utility.Vector3dVector(normals)

        # Camera looking down Z axis
        cam = CameraParameters(
            image_index=0,
            pose_w2c=np.eye(4, dtype=np.float32),
            pose_c2w=np.eye(4, dtype=np.float32),
            K=np.array([[512, 0, 256], [0, 512, 256], [0, 0, 1]], dtype=np.float32),
            focal_x=512.0, focal_y=512.0,
            cx=256.0, cy=256.0,
            image_width=512, image_height=512,
        )
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        return mesh, [cam], [img]

    def test_colorize_vertices(self, simple_mesh_and_cameras):
        from reconstruction.texture import TextureMapper
        mesh, cameras, images = simple_mesh_and_cameras
        mapper = TextureMapper(blend_mode="weighted")
        colored_mesh = mapper.colorize_vertices(mesh, images, cameras)
        assert colored_mesh.has_vertex_colors()

    def test_colorize_empty_camera_list(self, simple_mesh_and_cameras):
        from reconstruction.texture import TextureMapper
        mesh, _, _ = simple_mesh_and_cameras
        mapper = TextureMapper()
        # Empty cameras — should return mesh without crashing.
        colored_mesh = mapper.colorize_vertices(mesh, [], [])
        # Mesh may or may not have colors; just ensure it didn't crash.
        assert colored_mesh is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""
Open3DViewer — interactive 3D visualization using Open3D.

Supports:
- Point cloud visualization
- Mesh visualization (with/without texture)
- Dual display: point cloud + mesh side by side
- Camera frustum overlays
- Screenshot saving
- Headless rendering for server environments
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from dust3r_module.camera import CameraParameters

log = get_logger(__name__)

# Detect headless environments (SSH, CI, etc.)
_HEADLESS = os.environ.get("DISPLAY", "") == "" and os.name != "nt"


class Open3DViewer:
    """
    Interactive 3D viewer for reconstruction results.

    Example::

        viewer = Open3DViewer()
        viewer.show_pointcloud(pcd, window_title="Face Point Cloud")
        viewer.show_mesh(mesh, window_title="Face Mesh")

    Args:
        width:           Window width in pixels.
        height:          Window height in pixels.
        background_color: RGB background color [0,1] (default: dark gray).
        point_size:      Point rendering size.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        background_color: Tuple[float, float, float] = (0.15, 0.15, 0.15),
        point_size: float = 2.0,
    ) -> None:
        self._width = width
        self._height = height
        self._bg_color = list(background_color)
        self._point_size = point_size

    # ------------------------------------------------------------------
    # Point cloud
    # ------------------------------------------------------------------

    def show_pointcloud(
        self,
        pcd: "open3d.geometry.PointCloud",
        window_title: str = "Face3D — Point Cloud",
        screenshot_path: Optional[str] = None,
    ) -> None:
        """
        Display the point cloud in an interactive window.

        Args:
            pcd:             Open3D PointCloud.
            window_title:    Window title.
            screenshot_path: If provided, save a screenshot here and close.
        """
        import open3d as o3d

        if _HEADLESS or screenshot_path:
            self._render_offscreen([pcd], screenshot_path or "pointcloud.png")
            return

        log.info("Showing point cloud (%d points). Press Q to quit.", len(pcd.points))

        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name=window_title,
            width=self._width,
            height=self._height,
        )
        vis.add_geometry(pcd)
        self._set_render_options(vis)
        vis.run()
        if screenshot_path:
            vis.capture_screen_image(screenshot_path)
            log.info("Screenshot saved: %s", screenshot_path)
        vis.destroy_window()

    # ------------------------------------------------------------------
    # Mesh
    # ------------------------------------------------------------------

    def show_mesh(
        self,
        mesh: "open3d.geometry.TriangleMesh",
        window_title: str = "Face3D — Mesh",
        screenshot_path: Optional[str] = None,
        wireframe: bool = False,
    ) -> None:
        """
        Display the mesh in an interactive window.

        Args:
            mesh:            Open3D TriangleMesh.
            window_title:    Window title.
            screenshot_path: Save screenshot here instead of interactive display.
            wireframe:       Show wireframe overlay.
        """
        import open3d as o3d

        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        if _HEADLESS or screenshot_path:
            self._render_offscreen([mesh], screenshot_path or "mesh.png")
            return

        log.info(
            "Showing mesh (%d triangles). Press Q to quit.",
            len(mesh.triangles),
        )

        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name=window_title,
            width=self._width,
            height=self._height,
        )
        vis.add_geometry(mesh)
        self._set_render_options(vis)

        if wireframe:
            render_opts = vis.get_render_option()
            render_opts.mesh_show_wireframe = True

        vis.run()
        if screenshot_path:
            vis.capture_screen_image(screenshot_path)
            log.info("Screenshot saved: %s", screenshot_path)
        vis.destroy_window()

    # ------------------------------------------------------------------
    # Combined view
    # ------------------------------------------------------------------

    def show_reconstruction(
        self,
        pcd: Optional["open3d.geometry.PointCloud"] = None,
        mesh: Optional["open3d.geometry.TriangleMesh"] = None,
        cameras: Optional[List[CameraParameters]] = None,
        window_title: str = "Face3D — Reconstruction",
        screenshot_path: Optional[str] = None,
    ) -> None:
        """
        Show a combined view of point cloud, mesh, and camera frustums.

        Args:
            pcd:             Optional point cloud to display.
            mesh:            Optional mesh to display.
            cameras:         Optional list of camera parameters for frustum overlay.
            window_title:    Window title.
            screenshot_path: Save screenshot path.
        """
        import open3d as o3d

        geometries = []

        if pcd is not None:
            geometries.append(pcd)
        if mesh is not None:
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            geometries.append(mesh)
        if cameras:
            frustums = self._create_camera_frustums(cameras)
            geometries.extend(frustums)

        if not geometries:
            log.warning("No geometries to display.")
            return

        if _HEADLESS or screenshot_path:
            self._render_offscreen(geometries, screenshot_path or "reconstruction.png")
            return

        log.info(
            "Showing reconstruction (%s). Press Q to quit.",
            ", ".join(
                filter(
                    None,
                    [
                        f"{len(pcd.points)} pts" if pcd else None,
                        f"{len(mesh.triangles)} tris" if mesh else None,
                        f"{len(cameras)} cams" if cameras else None,
                    ],
                )
            ),
        )

        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name=window_title,
            width=self._width,
            height=self._height,
        )
        for g in geometries:
            vis.add_geometry(g)
        self._set_render_options(vis)
        vis.run()
        if screenshot_path:
            Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
            vis.capture_screen_image(screenshot_path)
            log.info("Screenshot saved: %s", screenshot_path)
        vis.destroy_window()

    # ------------------------------------------------------------------
    # Static render (always saves, does not open a window)
    # ------------------------------------------------------------------

    def save_screenshot(
        self,
        geometries: List[Any],
        output_path: str,
        zoom: float = 0.8,
    ) -> None:
        """
        Render geometries offscreen and save as an image.

        Args:
            geometries:  List of Open3D geometry objects.
            output_path: Destination PNG path.
            zoom:        Camera zoom level.
        """
        self._render_offscreen(geometries, output_path, zoom=zoom)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_render_options(self, vis: "open3d.visualization.Visualizer") -> None:
        """Apply rendering preferences to a visualizer."""
        opts = vis.get_render_option()
        opts.background_color = np.array(self._bg_color)
        opts.point_size = self._point_size
        opts.light_on = True

    def _render_offscreen(
        self,
        geometries: List[Any],
        output_path: str,
        zoom: float = 0.8,
    ) -> None:
        """Render to an image file using Open3D's offscreen renderer."""
        try:
            import open3d as o3d

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

            vis = o3d.visualization.Visualizer()
            vis.create_window(
                visible=False,
                width=self._width,
                height=self._height,
            )
            for g in geometries:
                vis.add_geometry(g)
            self._set_render_options(vis)
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(output_path)
            vis.destroy_window()
            log.info("Screenshot saved: %s", output_path)

        except Exception as exc:
            log.warning("Offscreen rendering failed: %s", exc)

    @staticmethod
    def _create_camera_frustums(
        cameras: List[CameraParameters],
        scale: float = 0.05,
    ) -> List["open3d.geometry.LineSet"]:
        """Create Open3D LineSet objects representing camera frustums."""
        import open3d as o3d

        frustums = []
        for cam in cameras:
            frustum = o3d.geometry.LineSet.create_camera_visualization(
                cam.image_width,
                cam.image_height,
                cam.K.astype(np.float64),
                cam.pose_w2c.astype(np.float64),
                scale=scale,
            )
            frustums.append(frustum)
        return frustums


from typing import Any  # noqa: E402

"""
MICA face-model adapter.

MICA predicts a metrically scaled neutral identity face shape from RGB face
images. This adapter keeps MICA behind a replaceable backend boundary: the
main pipeline can request a canonical template, while the external MICA repo,
checkpoint, and FLAME assets remain optional runtime dependencies.

Official MICA repository:
    https://github.com/Zielon/MICA
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from face_template.face_model import (
    CanonicalFaceTemplate,
    CanonicalFaceTemplateConfig,
)
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class MICAAdapterConfig:
    """
    Runtime configuration for the MICA adapter.

    Attributes:
        mica_root: Path to a local clone of `Zielon/MICA`. If empty, `MICA_ROOT`
            from the environment is used.
        checkpoint_path: Path to `mica.tar`. If empty, MICA's default
            `data/pretrained/mica.tar` under `mica_root` is used.
        python_executable: Python executable for the MICA environment. If empty,
            the current Python executable is used.
        max_input_frames: Maximum aligned crops sent to MICA.
        timeout_sec: Subprocess timeout for MICA inference.
        keep_workdir: Keep temporary MICA input/output folders for debugging.
        fallback_to_analytic: Let caller fallback when MICA is unavailable.
    """

    mica_root: str = ""
    checkpoint_path: str = ""
    python_executable: str = ""
    max_input_frames: int = 5
    timeout_sec: int = 900
    keep_workdir: bool = False
    fallback_to_analytic: bool = True


@dataclass(frozen=True)
class MICAFitResult:
    """
    Result of a MICA template fit.

    Attributes:
        template: Canonical template built from MICA mesh output.
        mesh_paths: Mesh paths produced by MICA and used for aggregation.
        workdir: Temporary or configured work directory.
    """

    template: CanonicalFaceTemplate
    mesh_paths: tuple[str, ...]
    workdir: str


class MICAAdapter:
    """
    Adapter that runs external MICA inference and converts its mesh to template form.

    MICA requires external assets that cannot be bundled automatically:
    FLAME2020 and `mica.tar`. The adapter validates these paths before running.
    """

    def __init__(self, config: Optional[MICAAdapterConfig] = None) -> None:
        self._config = config or MICAAdapterConfig()

    def is_available(self) -> bool:
        """Return whether the configured MICA runtime appears available."""
        try:
            self._resolve_paths()
            return True
        except FileNotFoundError:
            return False

    def fit_from_images(
        self,
        images_bgr: Iterable[np.ndarray],
        output_dir: str | Path,
    ) -> MICAFitResult:
        """
        Run MICA on selected aligned face crops and return an averaged template.

        Args:
            images_bgr: BGR aligned face crops.
            output_dir: Directory for adapter artifacts when `keep_workdir` is true.

        Raises:
            FileNotFoundError: Required MICA files are missing.
            RuntimeError: MICA failed or produced no mesh.
        """
        mica_root, checkpoint_path, python_executable = self._resolve_paths()
        selected_images = self._select_images(list(images_bgr))
        if not selected_images:
            raise RuntimeError("MICA adapter received no valid face images.")

        base_output = Path(output_dir)
        base_output.mkdir(parents=True, exist_ok=True)

        temp_ctx = None
        if self._config.keep_workdir:
            workdir = base_output / "mica_work"
            if workdir.exists():
                shutil.rmtree(workdir)
            workdir.mkdir(parents=True, exist_ok=True)
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="face3d_mica_")
            workdir = Path(temp_ctx.name)

        try:
            input_dir = workdir / "input"
            output_mesh_dir = workdir / "output"
            arcface_dir = workdir / "arcface"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_mesh_dir.mkdir(parents=True, exist_ok=True)
            arcface_dir.mkdir(parents=True, exist_ok=True)

            for idx, image in enumerate(selected_images):
                path = input_dir / f"frame_{idx:04d}.png"
                cv2.imwrite(str(path), image)

            self._run_mica(
                mica_root=mica_root,
                checkpoint_path=checkpoint_path,
                python_executable=python_executable,
                input_dir=input_dir,
                output_dir=output_mesh_dir,
                arcface_dir=arcface_dir,
            )
            mesh_paths = tuple(str(path) for path in sorted(output_mesh_dir.glob("*/mesh.obj")))
            if not mesh_paths:
                mesh_paths = tuple(str(path) for path in sorted(output_mesh_dir.glob("*/mesh.ply")))
            if not mesh_paths:
                raise RuntimeError(f"MICA produced no mesh files under {output_mesh_dir}.")

            template = self.load_meshes_as_template(mesh_paths)
            log.info(
                "MICA template built from %d mesh output(s): vertices=%d, triangles=%d.",
                len(mesh_paths),
                template.n_vertices,
                template.n_triangles,
            )
            return MICAFitResult(
                template=template,
                mesh_paths=mesh_paths,
                workdir=str(workdir),
            )
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()

    @staticmethod
    def load_meshes_as_template(mesh_paths: Iterable[str | Path]) -> CanonicalFaceTemplate:
        """
        Convert one or more MICA mesh outputs into a CanonicalFaceTemplate.

        MICA outputs the same FLAME topology for each input frame. Multiple
        outputs are aggregated by vertex-wise median to reduce frame noise.
        """
        try:
            import trimesh
        except ImportError as exc:
            raise ImportError("trimesh is required to load MICA mesh outputs.") from exc

        paths = [Path(path) for path in mesh_paths]
        if not paths:
            raise ValueError("mesh_paths must not be empty.")

        vertices_list: list[np.ndarray] = []
        faces_ref: Optional[np.ndarray] = None
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"MICA mesh not found: {path}")
            mesh = trimesh.load_mesh(str(path), process=False)
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int32)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
                raise ValueError(f"Invalid MICA vertices in {path}.")
            if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
                raise ValueError(f"Invalid MICA faces in {path}.")
            if faces_ref is None:
                faces_ref = faces
            elif faces.shape != faces_ref.shape or not np.array_equal(faces, faces_ref):
                raise ValueError("All MICA meshes must share the same topology.")
            vertices_list.append(vertices)

        vertices = np.median(np.stack(vertices_list, axis=0), axis=0)
        triangles = faces_ref if faces_ref is not None else np.zeros((0, 3), dtype=np.int32)
        normals = MICAAdapter._estimate_normals(vertices, triangles)
        uv = MICAAdapter._uv_from_xy(vertices)
        colors = np.tile(
            np.asarray(CanonicalFaceTemplateConfig().default_color_rgb, dtype=np.float64),
            (len(vertices), 1),
        )
        return CanonicalFaceTemplate(
            vertices=vertices.astype(np.float32),
            triangles=triangles.astype(np.int32),
            normals=normals.astype(np.float32),
            uv=uv.astype(np.float32),
            colors=colors.astype(np.float32),
            config=CanonicalFaceTemplateConfig(
                rows=1,
                cols=max(8, len(vertices)),
                width_mm=float(np.ptp(vertices[:, 0])),
                height_mm=float(np.ptp(vertices[:, 1])),
                depth_mm=float(np.ptp(vertices[:, 2])),
            ),
        )

    def _resolve_paths(self) -> tuple[Path, Path, str]:
        """Resolve and validate the external MICA runtime paths."""
        mica_root_raw = self._config.mica_root or os.environ.get("MICA_ROOT", "")
        if not mica_root_raw:
            raise FileNotFoundError(
                "MICA root is not configured. Set face_model.mica.root or MICA_ROOT."
            )
        mica_root = Path(mica_root_raw).expanduser().resolve()
        demo_py = mica_root / "demo.py"
        if not demo_py.exists():
            raise FileNotFoundError(f"MICA demo.py not found: {demo_py}")

        checkpoint_raw = self._config.checkpoint_path
        checkpoint_path = (
            Path(checkpoint_raw).expanduser().resolve()
            if checkpoint_raw
            else mica_root / "data" / "pretrained" / "mica.tar"
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"MICA checkpoint not found: {checkpoint_path}")

        flame_dir = mica_root / "data" / "pretrained" / "FLAME2020"
        if not flame_dir.exists():
            raise FileNotFoundError(
                f"FLAME2020 assets not found: {flame_dir}. "
                "Download them from the FLAME website as required by MICA."
            )

        python_executable = self._config.python_executable or sys.executable
        return mica_root, checkpoint_path, python_executable

    def _run_mica(
        self,
        mica_root: Path,
        checkpoint_path: Path,
        python_executable: str,
        input_dir: Path,
        output_dir: Path,
        arcface_dir: Path,
    ) -> None:
        """Run MICA's official demo entry point as a subprocess."""
        cmd = [
            python_executable,
            "demo.py",
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "-a",
            str(arcface_dir),
            "-m",
            str(checkpoint_path),
        ]
        log.info("Running MICA: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            cwd=str(mica_root),
            capture_output=True,
            text=True,
            timeout=max(30, int(self._config.timeout_sec)),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "MICA inference failed.\n"
                f"STDOUT:\n{proc.stdout[-4000:]}\n"
                f"STDERR:\n{proc.stderr[-4000:]}"
            )
        if proc.stdout:
            log.debug("MICA stdout: %s", proc.stdout[-2000:])
        if proc.stderr:
            log.debug("MICA stderr: %s", proc.stderr[-2000:])

    def _select_images(self, images_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Select evenly spaced valid images for MICA inference."""
        valid = [
            img for img in images_bgr
            if isinstance(img, np.ndarray)
            and img.ndim == 3
            and img.shape[2] == 3
            and img.dtype == np.uint8
            and img.size > 0
        ]
        if len(valid) <= max(1, self._config.max_input_frames):
            return [img.copy() for img in valid]
        indices = np.linspace(0, len(valid) - 1, max(1, self._config.max_input_frames), dtype=int)
        return [valid[int(i)].copy() for i in indices]

    @staticmethod
    def _uv_from_xy(vertices: np.ndarray) -> np.ndarray:
        """Generate approximate UVs from mesh XY coordinates."""
        xy = np.asarray(vertices[:, :2], dtype=np.float64)
        lo = np.percentile(xy, 1, axis=0)
        hi = np.percentile(xy, 99, axis=0)
        extent = np.maximum(hi - lo, 1e-8)
        uv = (xy - lo) / extent
        uv = np.clip(uv, 0.0, 1.0)
        uv[:, 1] = 1.0 - uv[:, 1]
        return uv

    @staticmethod
    def _estimate_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Estimate area-weighted vertex normals."""
        normals = np.zeros_like(vertices, dtype=np.float64)
        for tri in triangles:
            p0, p1, p2 = vertices[tri]
            normal = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(normal))
            if norm > 1e-12:
                normals[tri] += normal / norm
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-12)
        if normals[:, 2].mean() < 0.0:
            normals *= -1.0
        return normals


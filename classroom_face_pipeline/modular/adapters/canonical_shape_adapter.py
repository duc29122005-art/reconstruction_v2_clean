from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch
from skimage.transform import resize

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class ParametricFaceModelDescriptor:
    model_name: str
    model_version: str
    model_hash: str
    shape_basis_name: str
    shape_basis_version: str
    shape_dimension: int
    topology_hash: str
    vertex_count: int
    face_count: int
    coordinate_system_ref: str
    units: str

    @property
    def manifest_hash(self) -> str:
        return canonical_hash(self.__dict__)


@dataclass(frozen=True)
class ShapeEstimationResult:
    shape_coefficients: object
    base_vertices: object
    faces: object
    frame_weights: object
    frame_support: object
    uncertainty: object
    model_manifest_hash: str
    mesh_obj: str | None = None
    preview_png: bytes | None = None


class CanonicalShapeAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    model_descriptor: ParametricFaceModelDescriptor

    def estimate_shape(
        self,
        *,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> ShapeEstimationResult: ...


class DeterministicCanonicalShapeAdapter:
    adapter_name = "deterministic_canonical_shape_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        shape_dimension: int = 8,
        vertex_count: int = 5,
        fail_identity_keys: tuple[str, ...] = (),
        coefficient_offset: float = 0.0,
    ) -> None:
        self.fail_identity_keys = set(fail_identity_keys)
        self.coefficient_offset = float(coefficient_offset)
        faces = np.asarray(((0, 1, 2), (0, 2, 3), (0, 3, 4)), dtype=np.int32)
        self._faces = faces
        topology_hash = canonical_hash(
            {
                "faces": faces.tolist(),
                "vertex_ordering": "deterministic_shape_vertices_v1",
                "face_ordering": "deterministic_shape_faces_v1",
            }
        )
        self.model_descriptor = ParametricFaceModelDescriptor(
            model_name="deterministic_flame_contract",
            model_version="1.0.0",
            model_hash=canonical_hash({"asset": "deterministic_flame_contract", "version": "1.0.0"}),
            shape_basis_name="deterministic_shape_basis",
            shape_basis_version="1.0.0",
            shape_dimension=shape_dimension,
            topology_hash=topology_hash,
            vertex_count=vertex_count,
            face_count=int(faces.shape[0]),
            coordinate_system_ref="canonical_face_model_right_handed_y_up_v1@1.0.0",
            units="meters",
        )

    def estimate_shape(
        self,
        *,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> ShapeEstimationResult:
        evidence = dict(original_evidence)  # type: ignore[arg-type]
        identity_key = str(evidence.get("identity_key", "identity"))
        if identity_key in self.fail_identity_keys:
            raise RuntimeError("MODEL_SHAPE_ESTIMATION_IDENTITY_FAILED")
        sequence_indices = np.asarray(evidence["sequence_indices"], dtype=np.int32)
        valid = np.asarray(evidence["valid"], dtype=np.bool_)
        confidence = np.asarray(evidence["confidence"], dtype=np.float32)
        sequence_length = int(evidence["sequence_length"])
        weights = np.zeros((sequence_length,), dtype=np.float32)
        if len(sequence_indices):
            support = valid.mean(axis=1).astype(np.float32) * np.clip(confidence.mean(axis=1), 0.0, 1.0)
            if enhanced_evidence is not None:
                support = support * (1.0 + 0.05 * np.asarray(enhanced_evidence["accepted_frame"], dtype=np.float32))
            support = np.where(np.isfinite(support), support, 0.0)
            support = np.maximum(support, 0.0)
            if float(support.sum()) > 0.0:
                weights[sequence_indices] = support / float(support.sum())
        coeff = np.zeros((self.model_descriptor.shape_dimension,), dtype=np.float32)
        frame_indices = np.asarray(evidence["frame_indices"], dtype=np.float32)
        base = float(frame_indices.mean()) if frame_indices.size else 0.0
        for index in range(coeff.shape[0]):
            coeff[index] = self.coefficient_offset + (index + 1) * 0.01 + base * 0.0001
        vertices = np.asarray(
            [
                [-0.05, 0.05, 0.0],
                [0.05, 0.05, 0.0],
                [0.04, -0.02, 0.02],
                [0.0, -0.07, 0.01],
                [-0.04, -0.02, 0.02],
            ],
            dtype=np.float32,
        )
        uncertainty = {
            "global_shape_uncertainty": float(1.0 / max(1, np.count_nonzero(weights))),
            "per_coefficient_uncertainty": np.full(coeff.shape, 0.05, dtype=np.float32),
            "regional_geometry_uncertainty": {
                region: {"uncertainty": 0.1, "support_count": int(np.count_nonzero(weights)), "calibration_ref": "deterministic_shape_uncertainty_v1"}
                for region in ("forehead", "eyes", "nose", "mouth", "jaw", "cheeks", "global_face")
            },
            "support_count": int(np.count_nonzero(weights)),
            "calibration_ref": "deterministic_shape_uncertainty_v1",
        }
        return ShapeEstimationResult(
            shape_coefficients=coeff,
            base_vertices=vertices,
            faces=self._faces.copy(),
            frame_weights=weights,
            frame_support={"valid_frame_count": int(np.count_nonzero(weights))},
            uncertainty=uncertainty,
            model_manifest_hash=self.model_descriptor.manifest_hash,
        )


class DecaCanonicalShapeAdapter:
    adapter_name = "deca_canonical_shape_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        deca_repo: Path,
        device: str = "cuda",
        max_frames: int = 8,
    ) -> None:
        self.deca_repo = deca_repo.resolve()
        self.device = device
        self.max_frames = int(max_frames)
        topology_path = self.deca_repo / "data" / "head_template.obj"
        checkpoint_path = self.deca_repo / "data" / "deca_model.tar"
        self.checkpoint_hash = _file_sha256(checkpoint_path)
        self.license_resource_manifest = "DECA_FLAME_research_license_manifest@1.0.0"
        self.real_model_inference = True
        faces = _read_obj_faces(topology_path)
        self._faces = faces
        self.model_descriptor = ParametricFaceModelDescriptor(
            model_name="DECA_FLAME",
            model_version="deca_model_tar",
            model_hash=self.checkpoint_hash,
            shape_basis_name="FLAME_shape_space",
            shape_basis_version="FLAME2020_DECA",
            shape_dimension=100,
            topology_hash=_flame_topology_hash(faces),
            vertex_count=5023,
            face_count=int(faces.shape[0]),
            coordinate_system_ref="canonical_face_model_right_handed_y_up_v1@1.0.0",
            units="meters",
        )
        self._model = None

    def estimate_shape(
        self,
        *,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> ShapeEstimationResult:
        evidence = dict(original_evidence)  # type: ignore[arg-type]
        crop_paths = [Path(path) for path in evidence.get("face_crop_paths", ())]
        if not crop_paths:
            raise RuntimeError("MODEL_DECA_CANONICAL_SHAPE_NO_FACE_CROPS")
        model = self._load_model()
        device = self._effective_device()
        selected = crop_paths[: max(1, self.max_frames)]
        shapes: list[np.ndarray] = []
        for path in selected:
            image = _load_face_tensor(path, device=device)
            with torch.no_grad():
                codedict = model.encode(image)
            shapes.append(codedict["shape"][0].detach().cpu().numpy().astype(np.float32))
        shape = np.mean(np.stack(shapes, axis=0), axis=0).astype(np.float32)
        first_image = _load_face_tensor(selected[0], device=device)
        with torch.no_grad():
            codedict = model.encode(first_image)
            codedict["shape"] = torch.from_numpy(shape[None]).to(device)
            codedict["exp"] = torch.zeros_like(codedict["exp"])
            codedict["pose"] = torch.zeros_like(codedict["pose"])
            opdict = model.decode(codedict, rendering=False, vis_lmk=False, return_vis=False, use_detail=False)
        vertices = opdict["verts"][0].detach().cpu().numpy().astype(np.float32)
        sequence_indices = np.asarray(evidence["sequence_indices"], dtype=np.int32)
        sequence_length = int(evidence["sequence_length"])
        weights = np.zeros((sequence_length,), dtype=np.float32)
        if len(sequence_indices):
            used = sequence_indices[: len(selected)]
            weights[used] = 1.0 / float(len(used))
        uncertainty = {
            "global_shape_uncertainty": float(1.0 / max(1, len(selected))),
            "per_coefficient_uncertainty": np.full(shape.shape, 0.05, dtype=np.float32),
            "regional_geometry_uncertainty": {
                region: {"uncertainty": 0.1, "support_count": len(selected), "calibration_ref": "deca_smoke_uncertainty_v1"}
                for region in ("forehead", "eyes", "nose", "mouth", "jaw", "cheeks", "global_face")
            },
            "support_count": len(selected),
            "calibration_ref": "deca_smoke_uncertainty_v1",
        }
        return ShapeEstimationResult(
            shape_coefficients=shape,
            base_vertices=vertices,
            faces=self._faces.copy(),
            frame_weights=weights,
            frame_support={"valid_frame_count": len(selected), "backend": "deca"},
            uncertainty=uncertainty,
            model_manifest_hash=self.model_descriptor.manifest_hash,
            mesh_obj=_obj_text(vertices, self._faces),
            preview_png=_preview_png(vertices, self._faces),
        )

    def _effective_device(self) -> str:
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA_DECA_CANONICAL_SHAPE_DEVICE_UNAVAILABLE")
        return self.device

    def _load_model(self):
        if self._model is not None:
            return self._model
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        if not (self.deca_repo / "decalib").is_dir():
            raise FileNotFoundError(f"DECA_REPO_NOT_FOUND: {self.deca_repo}")
        if not (self.deca_repo / "data" / "deca_model.tar").is_file():
            raise FileNotFoundError(f"DECA_CHECKPOINT_NOT_FOUND: {self.deca_repo / 'data' / 'deca_model.tar'}")
        sys.path.insert(0, str(self.deca_repo))
        import decalib.deca as deca_module
        from decalib.deca import DECA
        from decalib.utils.config import cfg as deca_cfg

        deca_module.DECA._setup_renderer = lambda self, model_cfg: None
        deca_cfg.rasterizer_type = "standard"
        deca_cfg.model.use_tex = False
        deca_cfg.model.extract_tex = False
        self._model = DECA(config=deca_cfg, device=self._effective_device())
        self._model.eval()
        return self._model


def _load_face_tensor(path: Path, *, device: str) -> torch.Tensor:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"DECA_FACE_CROP_READ_FAILED: {path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image_224 = resize(image_rgb, (224, 224), preserve_range=True, anti_aliasing=True).astype(np.float32)
    return torch.from_numpy(image_224.transpose(2, 0, 1)).unsqueeze(0).to(device)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _read_obj_faces(path: Path) -> np.ndarray:
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("f "):
                tri = [int(token.split("/")[0]) - 1 for token in line.strip().split()[1:]]
                if len(tri) == 3:
                    faces.append(tri)
    if not faces:
        raise RuntimeError(f"DECA_TOPOLOGY_READ_FAILED: {path}")
    return np.asarray(faces, dtype=np.int32)


def _flame_topology_hash(faces: np.ndarray) -> str:
    return canonical_hash(
        {
            "faces": faces.astype(np.int32).tolist(),
            "vertex_ordering": "flame_vertices_from_deca_v1",
            "face_ordering": "flame_faces_from_deca_head_template_obj_v1",
        }
    )


def _obj_text(vertices: np.ndarray, faces: np.ndarray) -> str:
    lines = ["# DECA/FLAME canonical shape mesh"]
    lines.extend(f"v {float(x):.8f} {float(y):.8f} {float(z):.8f}" for x, y, z in vertices)
    lines.extend(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}" for a, b, c in faces)
    return "\n".join(lines) + "\n"


def _preview_png(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    points = vertices[:, :2].copy()
    points[:, 1] *= -1.0
    minimum = points.min(axis=0)
    span = np.maximum(points.max(axis=0) - minimum, 1e-6)
    points = (points - minimum) / span
    points = points * 420.0 + 46.0
    canvas = np.full((512, 512, 3), 255, dtype=np.uint8)
    step = max(1, len(faces) // 4500)
    for tri in faces[::step]:
        cv2.polylines(canvas, [points[tri].astype(np.int32)], isClosed=True, color=(35, 35, 35), thickness=1, lineType=cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("DECA_PREVIEW_ENCODE_FAILED")
    return bytes(encoded)

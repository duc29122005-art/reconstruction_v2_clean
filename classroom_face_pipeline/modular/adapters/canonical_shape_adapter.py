from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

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

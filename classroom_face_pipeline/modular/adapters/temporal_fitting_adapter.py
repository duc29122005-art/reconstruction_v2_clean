from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class TemporalFittingModelDescriptor:
    model_name: str
    model_version: str
    model_hash: str
    expression_basis_name: str
    expression_basis_version: str
    expression_dimension: int
    jaw_parameterization: str
    head_pose_parameterization: str
    camera_model: str
    topology_hash: str
    coordinate_system_ref: str
    pose_convention_ref: str

    @property
    def manifest_hash(self) -> str:
        return canonical_hash(self.__dict__)


@dataclass(frozen=True)
class TemporalFittingResult:
    expression_coefficients: object
    jaw_pose: object
    head_pose: object
    camera_parameters: object
    frame_confidence: object
    regional_confidence: object
    frame_valid: object
    failure_masks: object
    reprojection_error: object
    temporal_metrics: object
    model_manifest_hash: str
    ordered_frame_manifest_hash: str


class TemporalFittingAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    model_descriptor: TemporalFittingModelDescriptor

    def fit_sequence(
        self,
        *,
        canonical_shape: object,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> TemporalFittingResult: ...


class DeterministicTemporalFittingAdapter:
    adapter_name = "deterministic_temporal_fitting_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        expression_dimension: int = 6,
        fail_identity_keys: tuple[str, ...] = (),
        invalid_frame_indices: tuple[int, ...] = (),
    ) -> None:
        self.fail_identity_keys = set(fail_identity_keys)
        self.invalid_frame_indices = set(invalid_frame_indices)
        self.model_descriptor = TemporalFittingModelDescriptor(
            model_name="deterministic_flame_temporal_fit",
            model_version="1.0.0",
            model_hash=canonical_hash({"asset": "deterministic_temporal_fit", "version": "1.0.0"}),
            expression_basis_name="deterministic_expression_basis",
            expression_basis_version="1.0.0",
            expression_dimension=expression_dimension,
            jaw_parameterization="axis_angle_3d_radians",
            head_pose_parameterization="yaw_pitch_roll_radians_zxy",
            camera_model="weak_perspective_scale_tx_ty",
            topology_hash=str(canonical_shape_hash_placeholder()),
            coordinate_system_ref="canonical_face_model_right_handed_y_up_v1@1.0.0",
            pose_convention_ref="face_pose_camera_v1@1.0.0",
        )

    def fit_sequence(
        self,
        *,
        canonical_shape: object,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> TemporalFittingResult:
        evidence = dict(original_evidence)  # type: ignore[arg-type]
        identity_key = str(evidence.get("identity_key", "identity"))
        if identity_key in self.fail_identity_keys:
            raise RuntimeError("MODEL_TEMPORAL_FITTING_LOAD_FAILED")
        sequence_length = int(evidence["sequence_length"])
        sequence_hash = str(evidence["ordered_frame_manifest_hash"])
        confidence = np.asarray(evidence["confidence"], dtype=np.float32)
        valid = np.asarray(evidence["valid"], dtype=np.bool_)
        expression = np.zeros((sequence_length, self.model_descriptor.expression_dimension), dtype=np.float32)
        for idx in range(sequence_length):
            expression[idx] = (idx + 1) * 0.005 + np.arange(self.model_descriptor.expression_dimension, dtype=np.float32) * 0.001
        jaw = np.zeros((sequence_length, 3), dtype=np.float32)
        head = np.zeros((sequence_length, 3), dtype=np.float32)
        camera = np.zeros((sequence_length, 3), dtype=np.float32)
        camera[:, 0] = 1.0
        frame_confidence = np.clip(confidence.mean(axis=1) * valid.mean(axis=1), 0.0, 1.0).astype(np.float32)
        frame_valid = frame_confidence >= 0.25
        for idx in self.invalid_frame_indices:
            if 0 <= idx < sequence_length:
                frame_valid[idx] = False
                frame_confidence[idx] = 0.0
        regional_confidence = np.repeat(frame_confidence[:, None], 7, axis=1).astype(np.float32)
        failure_masks = ~frame_valid
        reprojection_error = np.where(frame_valid, 0.05 + (1.0 - frame_confidence) * 0.05, np.nan).astype(np.float32)
        return TemporalFittingResult(
            expression_coefficients=expression,
            jaw_pose=jaw,
            head_pose=head,
            camera_parameters=camera,
            frame_confidence=frame_confidence,
            regional_confidence=regional_confidence,
            frame_valid=frame_valid,
            failure_masks=failure_masks,
            reprojection_error=reprojection_error,
            temporal_metrics={
                "temporal_expression_stability": 0.98,
                "maximum_parameter_jump": float(np.max(np.abs(np.diff(expression, axis=0)))) if sequence_length > 1 else 0.0,
            },
            model_manifest_hash=self.model_descriptor.manifest_hash,
            ordered_frame_manifest_hash=sequence_hash,
        )


def canonical_shape_hash_placeholder() -> str:
    return "stage08_topology_hash_locked_at_runtime"

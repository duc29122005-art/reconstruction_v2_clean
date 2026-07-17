from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class NeutralRigModelDescriptor:
    model_name: str
    model_version: str
    model_hash: str
    expression_basis_name: str
    expression_basis_version: str
    expression_dimension: int
    jaw_parameterization: str
    topology_hash: str
    coordinate_system_ref: str
    pose_convention_ref: str

    @property
    def manifest_hash(self) -> str:
        return canonical_hash(self.__dict__)


@dataclass(frozen=True)
class NeutralRigResult:
    neutral_expression: object
    neutral_jaw_pose: object
    regional_uncertainty: object
    candidate_scores: object
    restriction_mask: object
    fallback_provenance: object
    validation_metrics: object
    model_manifest_hash: str
    shape_coefficients_hash: str
    expression_source_hash: str
    ordered_frame_manifest_hash: str


class NeutralRigAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    model_descriptor: NeutralRigModelDescriptor

    def build_neutral_rig(
        self,
        *,
        canonical_shape: object,
        temporal_fit: object,
        expression_refinement: object,
        original_evidence: object,
        quality_selection: object,
        device_context: DeviceContext,
    ) -> NeutralRigResult: ...


class DeterministicNeutralRigAdapter:
    adapter_name = "deterministic_neutral_rig_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, expression_dimension: int = 6, fail_identity_keys: tuple[str, ...] = ()) -> None:
        self.fail_identity_keys = set(fail_identity_keys)
        self.model_descriptor = NeutralRigModelDescriptor(
            model_name="deterministic_neutral_rig_builder",
            model_version="1.0.0",
            model_hash=canonical_hash({"asset": "deterministic_neutral_rig_builder", "version": "1.0.0"}),
            expression_basis_name="deterministic_expression_basis",
            expression_basis_version="1.0.0",
            expression_dimension=expression_dimension,
            jaw_parameterization="axis_angle_3d_radians",
            topology_hash="stage08_topology_hash_locked_at_runtime",
            coordinate_system_ref="canonical_face_model_right_handed_y_up_v1@1.0.0",
            pose_convention_ref="face_pose_camera_v1@1.0.0",
        )

    def build_neutral_rig(
        self,
        *,
        canonical_shape: object,
        temporal_fit: object,
        expression_refinement: object,
        original_evidence: object,
        quality_selection: object,
        device_context: DeviceContext,
    ) -> NeutralRigResult:
        refined = dict(expression_refinement)  # type: ignore[arg-type]
        identity_key = str(refined.get("identity_key", "identity"))
        if identity_key in self.fail_identity_keys:
            raise RuntimeError("MODEL_NEUTRAL_RIG_LOAD_FAILED")
        expression = np.asarray(refined["effective_refined_expression"], dtype=np.float32)
        rollback = np.asarray(refined["rollback_mask"], dtype=np.bool_)
        usable = ~rollback
        if np.any(usable):
            neutral_expression = np.median(expression[usable], axis=0).astype(np.float32)
        else:
            neutral_expression = np.zeros((self.model_descriptor.expression_dimension,), dtype=np.float32)
        neutral_jaw = np.zeros((3,), dtype=np.float32)
        regional_uncertainty = np.repeat(0.1 + float(np.mean(rollback)) * 0.2, 7).astype(np.float32)
        candidate_scores = np.where(usable, 1.0, 0.0).astype(np.float32)
        return NeutralRigResult(
            neutral_expression=neutral_expression,
            neutral_jaw_pose=neutral_jaw,
            regional_uncertainty=regional_uncertainty,
            candidate_scores=candidate_scores,
            restriction_mask=rollback,
            fallback_provenance={"fallback_used": bool(not np.any(usable)), "source": "stage10_effective_refined_expression"},
            validation_metrics={
                "neutral_confidence": float(np.mean(candidate_scores)) if candidate_scores.size else 0.0,
                "candidate_count": int(np.count_nonzero(usable)),
            },
            model_manifest_hash=self.model_descriptor.manifest_hash,
            shape_coefficients_hash=str(dict(canonical_shape)["shape_coefficients_hash"]),  # type: ignore[arg-type]
            expression_source_hash=str(refined["expression_source_hash"]),
            ordered_frame_manifest_hash=str(refined["ordered_frame_manifest_hash"]),
        )

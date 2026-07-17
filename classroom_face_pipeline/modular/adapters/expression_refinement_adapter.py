from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class ExpressionRefinementModelDescriptor:
    model_name: str
    model_version: str
    model_hash: str
    expression_basis_name: str
    expression_basis_version: str
    expression_dimension: int
    pose_convention_ref: str

    @property
    def manifest_hash(self) -> str:
        return canonical_hash(self.__dict__)


@dataclass(frozen=True)
class ExpressionRefinementResult:
    refinement_delta: object
    effective_refined_expression: object
    regional_confidence: object
    rollback_mask: object
    rollback_evidence: object
    refinement_metrics: object
    model_manifest_hash: str
    ordered_frame_manifest_hash: str
    baseline_expression_hash: str


class ExpressionRefinementAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    model_descriptor: ExpressionRefinementModelDescriptor

    def refine_sequence(
        self,
        *,
        temporal_fit: object,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> ExpressionRefinementResult: ...


class DeterministicExpressionRefinementAdapter:
    adapter_name = "deterministic_expression_refinement_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        expression_dimension: int = 6,
        rollback_indices: tuple[int, ...] = (),
        fail_identity_keys: tuple[str, ...] = (),
    ) -> None:
        self.rollback_indices = set(rollback_indices)
        self.fail_identity_keys = set(fail_identity_keys)
        self.model_descriptor = ExpressionRefinementModelDescriptor(
            model_name="deterministic_expression_refiner",
            model_version="1.0.0",
            model_hash=canonical_hash({"asset": "deterministic_expression_refiner", "version": "1.0.0"}),
            expression_basis_name="deterministic_expression_basis",
            expression_basis_version="1.0.0",
            expression_dimension=expression_dimension,
            pose_convention_ref="face_pose_camera_v1@1.0.0",
        )

    def refine_sequence(
        self,
        *,
        temporal_fit: object,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> ExpressionRefinementResult:
        fit = dict(temporal_fit)  # type: ignore[arg-type]
        identity_key = str(fit.get("identity_key", "identity"))
        if identity_key in self.fail_identity_keys:
            raise RuntimeError("MODEL_EXPRESSION_REFINEMENT_LOAD_FAILED")
        baseline = np.asarray(fit["expression_coefficients"], dtype=np.float32)
        frame_valid = np.asarray(fit["frame_valid"], dtype=np.bool_)
        sequence_length, expression_dimension = baseline.shape
        delta = np.zeros_like(baseline)
        delta[:, 0] = np.where(frame_valid, 0.002, 0.0)
        rollback_mask = ~frame_valid
        for idx in self.rollback_indices:
            if 0 <= idx < sequence_length:
                rollback_mask[idx] = True
        effective = baseline + delta
        effective[rollback_mask] = baseline[rollback_mask]
        regional_confidence = np.repeat(np.where(rollback_mask, 0.2, 0.85)[:, None], 7, axis=1).astype(np.float32)
        rollback_evidence = {
            "rollback_count": int(np.count_nonzero(rollback_mask)),
            "reasons": ["baseline_frame_invalid"] if np.any(rollback_mask) else [],
        }
        return ExpressionRefinementResult(
            refinement_delta=delta,
            effective_refined_expression=effective,
            regional_confidence=regional_confidence,
            rollback_mask=rollback_mask,
            rollback_evidence=rollback_evidence,
            refinement_metrics={
                "mean_delta_magnitude": float(np.mean(np.abs(delta))) if delta.size else 0.0,
                "rollback_ratio": float(np.mean(rollback_mask)) if rollback_mask.size else 0.0,
            },
            model_manifest_hash=self.model_descriptor.manifest_hash,
            ordered_frame_manifest_hash=str(fit["ordered_frame_manifest_hash"]),
            baseline_expression_hash=str(fit["baseline_expression_hash"]),
        )

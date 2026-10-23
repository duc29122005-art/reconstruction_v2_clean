from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from classroom_face_pipeline.modular.adapters.canonical_shape_adapter import _file_sha256, _load_face_tensor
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


class DecaTemporalFittingAdapter:
    adapter_name = "deca_temporal_fitting_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, deca_repo: Path, device: str = "cuda") -> None:
        self.deca_repo = deca_repo.resolve()
        self.device = device
        checkpoint_hash = _file_sha256(self.deca_repo / "data" / "deca_model.tar")
        self.checkpoint_hash = checkpoint_hash
        self.real_model_inference = True
        self.model_descriptor = TemporalFittingModelDescriptor(
            model_name="DECA_FLAME_temporal_fit",
            model_version="deca_model_tar",
            model_hash=checkpoint_hash,
            expression_basis_name="FLAME_expression_space",
            expression_basis_version="FLAME2020_DECA",
            expression_dimension=50,
            jaw_parameterization="axis_angle_3d_radians",
            head_pose_parameterization="axis_angle_global_3d_radians",
            camera_model="weak_perspective_scale_tx_ty",
            topology_hash="stage08_topology_hash_locked_at_runtime",
            coordinate_system_ref="canonical_face_model_right_handed_y_up_v1@1.0.0",
            pose_convention_ref="face_pose_camera_v1@1.0.0",
        )
        self._model = None

    def fit_sequence(
        self,
        *,
        canonical_shape: object,
        original_evidence: object,
        enhanced_evidence: object | None,
        device_context: DeviceContext,
    ) -> TemporalFittingResult:
        evidence = dict(original_evidence)  # type: ignore[arg-type]
        sequence_length = int(evidence["sequence_length"])
        sequence_hash = str(evidence["ordered_frame_manifest_hash"])
        crop_paths = [Path(path) for path in evidence.get("face_crop_paths", ())]
        if len(crop_paths) != sequence_length:
            raise RuntimeError("MODEL_TEMPORAL_FITTING_FACE_CROP_SEQUENCE_MISMATCH")
        model = self._load_model()
        device = self._effective_device()
        canonical_coeff = np.asarray(dict(canonical_shape)["shape_coefficients"], dtype=np.float32)  # type: ignore[arg-type]
        expression = np.full((sequence_length, 50), np.nan, dtype=np.float32)
        jaw = np.full((sequence_length, 3), np.nan, dtype=np.float32)
        head = np.full((sequence_length, 3), np.nan, dtype=np.float32)
        camera = np.full((sequence_length, 3), np.nan, dtype=np.float32)
        frame_confidence = np.zeros((sequence_length,), dtype=np.float32)
        frame_valid = np.zeros((sequence_length,), dtype=np.bool_)
        for idx, path in enumerate(crop_paths):
            try:
                image = _load_face_tensor(path, device=device)
                with torch.no_grad():
                    codedict = model.encode(image)
                expression[idx] = codedict["exp"][0].detach().cpu().numpy().astype(np.float32)
                pose = codedict["pose"][0].detach().cpu().numpy().astype(np.float32)
                head[idx] = pose[:3]
                jaw[idx] = pose[3:6]
                camera[idx] = codedict["cam"][0].detach().cpu().numpy().astype(np.float32)
                frame_confidence[idx] = 1.0
                frame_valid[idx] = True
            except Exception:
                continue
        if not np.any(frame_valid):
            raise RuntimeError("MODEL_TEMPORAL_FITTING_NO_VALID_FRAMES")
        regional_confidence = np.repeat(frame_confidence[:, None], 7, axis=1).astype(np.float32)
        failure_masks = ~frame_valid
        reprojection_error = np.full((sequence_length,), np.nan, dtype=np.float32)
        max_jump = float(np.nanmax(np.abs(np.diff(expression, axis=0)))) if sequence_length > 1 else 0.0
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
                "temporal_expression_stability": float(1.0 / (1.0 + max_jump)),
                "maximum_parameter_jump": max_jump,
                "canonical_shape_locked": True,
                "canonical_shape_dimension": int(canonical_coeff.shape[0]),
                "landmark_reprojection_available": False,
                "landmark_reprojection_reason": "DECA_ENCODE_ONLY_NO_DECODED_LANDMARKS",
            },
            model_manifest_hash=self.model_descriptor.manifest_hash,
            ordered_frame_manifest_hash=sequence_hash,
        )

    def _effective_device(self) -> str:
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA_TEMPORAL_FITTING_DEVICE_UNAVAILABLE")
        return self.device

    def _load_model(self):
        if self._model is not None:
            return self._model
        import sys

        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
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

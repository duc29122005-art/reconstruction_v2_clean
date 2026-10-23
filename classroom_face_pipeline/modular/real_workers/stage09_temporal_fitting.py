from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.temporal_fitting_adapter import (
    DeterministicTemporalFittingAdapter,
    TemporalFittingAdapter,
    TemporalFittingModelDescriptor,
    TemporalFittingResult,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext
from classroom_face_pipeline.modular.shared_camera import fit_shared_weak_perspective_camera


REGION_NAMES = ("left_eye", "right_eye", "nose", "mouth", "jaw_contour", "cheeks", "global_face")


@dataclass(frozen=True)
class TemporalFittingPolicy:
    policy_name: str = "shared_camera_temporal_fitting_policy"
    policy_version: str = "1.1.0"
    minimum_sequence_frames: int = 2
    minimum_valid_frame_ratio: float = 0.5
    landmark_loss_weight: float = 1.0
    original_evidence_weight: float = 1.0
    enhanced_evidence_weight: float = 0.5
    expression_prior_weight: float = 0.05
    jaw_prior_weight: float = 0.05
    head_pose_prior_weight: float = 0.05
    camera_prior_weight: float = 0.05
    expression_temporal_weight: float = 0.1
    jaw_temporal_weight: float = 0.1
    pose_temporal_weight: float = 0.1
    camera_temporal_weight: float = 0.1
    maximum_shared_camera_scale_cv: float = 0.12
    maximum_reprojection_error: float = 0.2
    maximum_parameter_jump: float = 0.5
    minimum_contiguous_pair_ratio: float = 0.8
    minimum_frame_confidence: float = 0.25
    allow_partial_sequence: bool = True
    pose_convention_ref: str = "face_pose_camera_v1@1.0.0"


class RealStage09TemporalFittingWorker:
    worker_name = "real_stage09_temporal_fitting"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        fitting_adapter: TemporalFittingAdapter | None = None,
        policy: TemporalFittingPolicy | None = None,
    ) -> None:
        self.fitting_adapter = fitting_adapter or DeterministicTemporalFittingAdapter()
        if self.fitting_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or TemporalFittingPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage08, stage06, stage07 = _refs(context)
        roots = {
            package.stage_id: context.package_store.joinpath(*package.package_path.split("/"))
            for package in (stage08, stage06, *( [stage07] if stage07 is not None else [] ))
        }
        stage08_root = roots["08_canonical_shape"]
        stage06_root = roots["06_original_branch"]
        stage04_root = _stage04_root_from_stage06(context, stage06, stage06_root)
        frame_timestamps = _frame_timestamps_from_stage04(context, stage06, stage04_root)
        shape_sequence_hash = json.loads((stage08_root / "manifests" / "sequence_manifest_ref.json").read_text())["ordered_frame_manifest_hash"]
        sequence = _read_jsonl(stage06_root / "manifests" / "ordered_frame_manifest.jsonl")
        sequence_summary = json.loads((stage06_root / "manifests" / "ordered_frame_manifest_summary.json").read_text())
        sequence_hash = str(sequence_summary["ordered_frame_manifest_hash"])
        if file_sha256(stage06_root / "manifests" / "ordered_frame_manifest.jsonl") != sequence_hash:
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
        if shape_sequence_hash != sequence_hash:
            raise ValueError("LINEAGE_CANONICAL_SHAPE_HASH_MISMATCH")
        shape_coeff_path = stage08_root / "shape" / "shape_coefficients.npy"
        shape_coeff_hash_before = file_sha256(shape_coeff_path)
        shape_descriptor = json.loads((stage08_root / "model" / "face_model_descriptor.json").read_text())
        enhanced = _load_enhanced(stage07, roots.get("07_enhancement"), sequence_hash, len(sequence))
        valid = np.load(stage06_root / "landmarks" / "landmark_valid.npy")
        confidence = np.load(stage06_root / "landmarks" / "landmark_confidence.npy")
        landmarks = np.load(stage06_root / "landmarks" / "landmarks_face.npy")
        by_identity: dict[str, list[int]] = {}
        for row in sequence:
            by_identity.setdefault(str(row["identity_key"]), []).append(int(row["sequence_index"]))

        identity_rows: list[dict[str, object]] = []
        frame_rows: list[dict[str, object]] = []
        source_rows: list[dict[str, object]] = []
        failure_rows: list[dict[str, object]] = []
        failed_identities: list[str] = []
        first_result: TemporalFittingResult | None = None
        identity_results: dict[str, TemporalFittingResult] = {}
        expression = np.full((len(sequence), self.fitting_adapter.model_descriptor.expression_dimension), np.nan, np.float32)
        jaw = np.full((len(sequence), 3), np.nan, np.float32)
        head = np.full((len(sequence), 3), np.nan, np.float32)
        camera = np.full((len(sequence), 3), np.nan, np.float32)
        frame_confidence = np.zeros((len(sequence),), np.float32)
        regional_confidence = np.zeros((len(sequence), len(REGION_NAMES)), np.float32)
        frame_valid = np.zeros((len(sequence),), np.bool_)
        failure_masks = np.ones((len(sequence),), np.bool_)
        reprojection_error = np.full((len(sequence),), np.nan, np.float32)
        identity_shape_hashes: dict[str, str] = {}

        for identity_key in sorted(by_identity):
            indices = by_identity[identity_key]
            identity_sequence = [
                {**sequence[index], "global_sequence_index": index, "sequence_index": local_index}
                for local_index, index in enumerate(indices)
            ]
            identity_shape_path = stage08_root / "shape" / "identities" / identity_key / "shape_coefficients.npy"
            if not identity_shape_path.is_file():
                identity_shape_path = shape_coeff_path
            identity_shape_hash = file_sha256(identity_shape_path)
            identity_shape_hashes[identity_key] = identity_shape_hash
            canonical_shape = {
                "shape_coefficients": np.load(identity_shape_path),
                "descriptor": shape_descriptor,
                "coefficient_hash": identity_shape_hash,
            }
            original_evidence = {
                "identity_key": identity_key,
                "sequence_length": len(identity_sequence),
                "ordered_frame_manifest_hash": sequence_hash,
                "valid": valid[indices],
                "confidence": confidence[indices],
                "landmarks": landmarks[indices],
                "face_crop_paths": [
                    str(stage04_root / str(row["face_crop_ref"])) for row in identity_sequence
                ],
            }
            enhanced_evidence = _identity_enhanced(enhanced, indices)
            try:
                result = self.fitting_adapter.fit_sequence(
                    canonical_shape=canonical_shape,
                    original_evidence=original_evidence,
                    enhanced_evidence=enhanced_evidence if enhanced_evidence["usable"] else None,
                    device_context=context.device_context,
                )
                _validate_result(result, self.fitting_adapter.model_descriptor, len(identity_sequence), sequence_hash, self.policy)
                _annotate_temporal_gate_metrics(result, identity_sequence, self.policy)
                result = _enforce_shared_camera(result, self.policy)
                if first_result is None:
                    first_result = result
                identity_results[identity_key] = result
                expression[indices] = np.asarray(result.expression_coefficients)
                jaw[indices] = np.asarray(result.jaw_pose)
                head[indices] = np.asarray(result.head_pose)
                camera[indices] = np.asarray(result.camera_parameters)
                frame_confidence[indices] = np.asarray(result.frame_confidence)
                regional_confidence[indices] = np.asarray(result.regional_confidence)
                frame_valid[indices] = np.asarray(result.frame_valid)
                failure_masks[indices] = np.asarray(result.failure_masks)
                reprojection_error[indices] = np.asarray(result.reprojection_error)
                gate, reason = _gate(result, self.policy)
                identity_rows.append(_identity_summary(identity_key, identity_sequence, result, gate, reason, enhanced_evidence))
                frame_rows.extend(_frame_rows(identity_key, identity_sequence, result, enhanced_evidence))
                source_rows.extend(_source_rows(identity_key, identity_sequence, enhanced_evidence))
                failure_rows.extend(_failure_rows(identity_key, identity_sequence, result))
            except Exception as exc:
                failed_identities.append(identity_key)
                identity_rows.append(
                    {
                        "identity_key": identity_key,
                        "sequence_length": len(indices),
                        "valid_frame_count": 0,
                        "effective_frame_count": 0.0,
                        "fitting_status": "rejected",
                        "gate_recommendation": "rejected",
                        "failure_reason": str(exc),
                    }
                )
        if first_result is None:
            raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")
        if any(
            file_sha256(stage08_root / "shape" / "identities" / identity_key / "shape_coefficients.npy") != shape_hash
            for identity_key, shape_hash in identity_shape_hashes.items()
            if (stage08_root / "shape" / "identities" / identity_key / "shape_coefficients.npy").is_file()
        ):
            raise ValueError("LINEAGE_CANONICAL_SHAPE_HASH_MISMATCH")
        combined_result = TemporalFittingResult(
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
                "identity_count": len(identity_results),
                "failed_identity_count": len(failed_identities),
            },
            model_manifest_hash=first_result.model_manifest_hash,
            ordered_frame_manifest_hash=sequence_hash,
        )
        paths = _write_artifacts(
            context=context,
            stage08_ref=stage08,
            stage06_ref=stage06,
            stage07_ref=stage07,
            sequence_hash=sequence_hash,
            shape_coeff_hash=shape_coeff_hash_before,
            result=combined_result,
            identity_results=identity_results,
            identity_shape_hashes=identity_shape_hashes,
            descriptor=self.fitting_adapter.model_descriptor,
            policy=self.policy,
            adapter=self.fitting_adapter,
            identity_rows=identity_rows,
            frame_rows=frame_rows,
            source_rows=source_rows,
            failure_rows=failure_rows,
            frame_sequence_rows=_frame_sequence_rows(sequence, stage04_root, frame_timestamps),
            failed_identities=failed_identities,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(_package_lineage(package) for package in (stage08, stage06, *( [stage07] if stage07 is not None else [] ))),
            input_identity_hashes=tuple(package.content_hash for package in (stage08, stage06, *( [stage07] if stage07 is not None else [] ))) + (sequence_hash, shape_coeff_hash_before),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "sequence_length": len(sequence),
                "identity_count": len(by_identity),
                "failed_identity_count": len(failed_identities),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="temporal_fitting_package",
        )


def _refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"08_canonical_shape", "06_original_branch"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["08_canonical_shape"], refs["06_original_branch"], refs.get("07_enhancement")


def _stage04_root_from_stage06(context: WorkerExecutionContext, stage06, stage06_root: Path) -> Path:
    lineage = json.loads((stage06_root / "manifests" / "source_lineage.json").read_text(encoding="utf-8"))
    stage04 = lineage.get("stage04")
    if not isinstance(stage04, dict):
        raise ValueError("LINEAGE_STAGE06_STAGE04_REF_MISSING")
    version = str(stage04.get("version", ""))
    if not version:
        raise ValueError("LINEAGE_STAGE06_STAGE04_VERSION_MISSING")
    return context.package_store / stage06.run_id / "04_context_crops" / version


def _frame_timestamps_from_stage04(context: WorkerExecutionContext, stage06, stage04_root: Path) -> dict[int, float | None]:
    lineage_path = stage04_root / "manifests" / "source_lineage.json"
    if not lineage_path.exists():
        return {}
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    stage01 = lineage.get("stage01")
    if not isinstance(stage01, dict):
        return {}
    version = str(stage01.get("version", ""))
    if not version:
        return {}
    frame_manifest = context.package_store / stage06.run_id / "01_video_index" / version / "outputs" / "frame_manifest.json"
    if not frame_manifest.exists():
        return {}
    payload = json.loads(frame_manifest.read_text(encoding="utf-8"))
    return {
        int(frame["frame_index"]): frame.get("timestamp_seconds")
        for frame in payload.get("frames", [])
    }


def _load_enhanced(stage07, root: Path | None, sequence_hash: str, sequence_length: int) -> dict[str, object]:
    if stage07 is None or root is None:
        return {"status": "not_available", "usable": False, "allowed": np.zeros((sequence_length, 8), dtype=np.bool_), "rejected": np.zeros((sequence_length, 8), dtype=np.bool_)}
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    if lineage.get("ordered_frame_manifest_hash") != sequence_hash:
        raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
    allowed = np.load(root / "masks" / "enhanced_region_allowed.npy")
    rejected = np.load(root / "masks" / "enhanced_region_rejected.npy")
    if allowed.shape[0] != sequence_length or rejected.shape[0] != sequence_length:
        raise ValueError("CONTRACT_TEMPORAL_SEQUENCE_LENGTH_MISMATCH")
    usable = bool(np.any(allowed))
    return {"status": "available_accepted" if usable else "rejected_unusable", "usable": usable, "allowed": allowed, "rejected": rejected}


def _identity_enhanced(enhanced: dict[str, object], indices: list[int]) -> dict[str, object]:
    allowed = np.asarray(enhanced["allowed"], dtype=np.bool_)[indices]
    return {"status": enhanced["status"], "usable": bool(enhanced["usable"]) and bool(np.any(allowed)), "allowed": allowed}


def _validate_result(result: TemporalFittingResult, descriptor: TemporalFittingModelDescriptor, sequence_length: int, sequence_hash: str, policy: TemporalFittingPolicy) -> None:
    expr = np.asarray(result.expression_coefficients)
    jaw = np.asarray(result.jaw_pose)
    head = np.asarray(result.head_pose)
    camera = np.asarray(result.camera_parameters)
    frame_conf = np.asarray(result.frame_confidence)
    regional = np.asarray(result.regional_confidence)
    frame_valid = np.asarray(result.frame_valid)
    failure = np.asarray(result.failure_masks)
    reproj = np.asarray(result.reprojection_error)
    if result.ordered_frame_manifest_hash != sequence_hash:
        raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
    if result.model_manifest_hash != descriptor.manifest_hash:
        raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")
    if descriptor.pose_convention_ref != policy.pose_convention_ref:
        raise ValueError("CONTRACT_POSE_CONVENTION_MISMATCH")
    if expr.shape != (sequence_length, descriptor.expression_dimension):
        raise ValueError("CONTRACT_EXPRESSION_DIMENSION_INVALID")
    if jaw.shape != (sequence_length, 3):
        raise ValueError("CONTRACT_JAW_PARAMETERIZATION_INVALID")
    if head.shape != (sequence_length, 3):
        raise ValueError("CONTRACT_POSE_CONVENTION_MISMATCH")
    if camera.shape != (sequence_length, 3):
        raise ValueError("CONTRACT_CAMERA_PARAMETERIZATION_INVALID")
    if frame_conf.shape != frame_valid.shape or frame_conf.shape != failure.shape or frame_conf.shape != reproj.shape or frame_conf.shape != (sequence_length,):
        raise ValueError("CONTRACT_TEMPORAL_SEQUENCE_LENGTH_MISMATCH")
    if regional.shape != (sequence_length, len(REGION_NAMES)):
        raise ValueError("CONTRACT_TEMPORAL_FIT_TENSOR_INVALID")
    valid_mask = frame_valid.astype(bool)
    finite_arrays = (frame_conf, regional)
    if any(not np.isfinite(array).all() for array in finite_arrays):
        raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")
    if valid_mask.any() and any(not np.isfinite(array[valid_mask]).all() for array in (expr, jaw, head, camera)):
        raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")
    reprojection_available = bool(result.temporal_metrics.get("landmark_reprojection_available", True))
    if reprojection_available and not np.isfinite(reproj[frame_valid.astype(bool)]).all():
        raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")


def _enforce_shared_camera(
    result: TemporalFittingResult,
    policy: TemporalFittingPolicy,
) -> TemporalFittingResult:
    original = np.asarray(result.camera_parameters, dtype=np.float32)
    valid = np.asarray(result.frame_valid, dtype=np.bool_) & np.isfinite(original).all(axis=1)
    if not np.any(valid):
        raise ValueError("QUALITY_SHARED_CAMERA_SUPPORT_INSUFFICIENT")
    shared = fit_shared_weak_perspective_camera(original, valid_mask=valid)
    enforced = original.copy()
    enforced[valid] = np.asarray([shared.scale, shared.tx, shared.ty], dtype=np.float32)
    metrics = dict(result.temporal_metrics)
    metrics.update(
        {
            "shared_camera_policy": "robust_median_weak_perspective_enforced",
            "shared_camera_parameters": [shared.scale, shared.tx, shared.ty],
            "shared_camera_scale_cv_before": shared.scale_cv,
            "shared_camera_residual_rms": shared.residual_rms,
            "shared_camera_inlier_count": int(np.count_nonzero(shared.inlier_mask)),
            "shared_camera_valid_count": int(np.count_nonzero(valid)),
            "shared_camera_scale_cv_threshold": policy.maximum_shared_camera_scale_cv,
            "original_camera_parameters": original.tolist(),
            "shared_camera_acceptance_status": (
                "approved"
                if shared.scale_cv <= policy.maximum_shared_camera_scale_cv
                else "review_required"
            ),
        }
    )
    return replace(result, camera_parameters=enforced, temporal_metrics=metrics)


def _gate(result: TemporalFittingResult, policy: TemporalFittingPolicy) -> tuple[str, str]:
    valid = np.asarray(result.frame_valid, dtype=np.bool_)
    ratio = float(np.mean(valid)) if valid.size else 0.0
    reproj = np.asarray(result.reprojection_error, dtype=np.float32)
    reprojection_available = bool(result.temporal_metrics.get("landmark_reprojection_available", True))
    finite_reprojection = valid & np.isfinite(reproj)
    mean_error = float(np.mean(reproj[finite_reprojection])) if np.any(finite_reprojection) else None
    if ratio < policy.minimum_valid_frame_ratio:
        return "rejected", "QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT"
    if not reprojection_available:
        return "review_required", "GEOMETRY_REPROJECTION_REQUIRES_MANUAL_REVIEW"
    if mean_error is not None and mean_error > policy.maximum_reprojection_error:
        return "rejected", "QUALITY_REPROJECTION_ERROR_HIGH"
    if result.temporal_metrics.get("shared_camera_acceptance_status") != "approved":
        return "review_required", "QUALITY_SHARED_CAMERA_SCALE_UNSTABLE"
    if not bool(result.temporal_metrics.get("temporal_gate_evaluable", True)):
        return "review_required", "QUALITY_TEMPORAL_SEQUENCE_SPARSE"
    if float(result.temporal_metrics.get("maximum_contiguous_parameter_jump", result.temporal_metrics.get("maximum_parameter_jump", 0.0))) > policy.maximum_parameter_jump:
        return "review_required", "QUALITY_EXPRESSION_SEQUENCE_UNSTABLE"
    if ratio < 0.9:
        return "review_required", "QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT"
    return "approved", "temporal_fit_policy_approved"


def _annotate_temporal_gate_metrics(result: TemporalFittingResult, sequence, policy: TemporalFittingPolicy) -> None:
    metrics = result.temporal_metrics
    if not isinstance(metrics, dict):
        return
    frame_valid = np.asarray(result.frame_valid, dtype=np.bool_)
    expr = np.asarray(result.expression_coefficients, dtype=np.float32)
    jaw = np.asarray(result.jaw_pose, dtype=np.float32)
    head = np.asarray(result.head_pose, dtype=np.float32)
    camera = np.asarray(result.camera_parameters, dtype=np.float32)
    contiguous_jumps: list[float] = []
    non_contiguous_pair_count = 0
    total_pairs = max(len(sequence) - 1, 0)
    for idx in range(total_pairs):
        source_delta = int(sequence[idx + 1]["frame_index"]) - int(sequence[idx]["frame_index"])
        if source_delta != 1:
            non_contiguous_pair_count += 1
            continue
        if not (bool(frame_valid[idx]) and bool(frame_valid[idx + 1])):
            continue
        jumps = (
            np.max(np.abs(expr[idx + 1] - expr[idx])),
            np.max(np.abs(jaw[idx + 1] - jaw[idx])),
            np.max(np.abs(head[idx + 1] - head[idx])),
            np.max(np.abs(camera[idx + 1] - camera[idx])),
        )
        finite_jumps = [float(value) for value in jumps if np.isfinite(value)]
        if finite_jumps:
            contiguous_jumps.append(max(finite_jumps))
    contiguous_pair_count = len(contiguous_jumps)
    contiguous_pair_ratio = float(contiguous_pair_count / total_pairs) if total_pairs else 1.0
    metrics["contiguous_pair_count"] = contiguous_pair_count
    metrics["non_contiguous_pair_count"] = non_contiguous_pair_count
    metrics["contiguous_pair_ratio"] = contiguous_pair_ratio
    metrics["maximum_contiguous_parameter_jump"] = max(contiguous_jumps) if contiguous_jumps else 0.0
    metrics["temporal_gate_evaluable"] = contiguous_pair_ratio >= policy.minimum_contiguous_pair_ratio
    if not metrics["temporal_gate_evaluable"]:
        metrics["temporal_gate_not_evaluable_reason"] = "non_contiguous_source_frames"


def _identity_summary(identity_key: str, sequence, result: TemporalFittingResult, gate: str, reason: str, enhanced) -> dict[str, object]:
    valid = np.asarray(result.frame_valid, dtype=np.bool_)
    reproj = np.asarray(result.reprojection_error, dtype=np.float32)
    return {
        "identity_key": identity_key,
        "sequence_length": len(sequence),
        "valid_frame_count": int(np.count_nonzero(valid)),
        "effective_frame_count": float(np.count_nonzero(valid)),
        "mean_reprojection_error": None if not np.any(valid) else round(float(np.nanmean(reproj[valid])), 6),
        "temporal_expression_stability": result.temporal_metrics.get("temporal_expression_stability"),
        "pose_coverage": ("deterministic_sequence_proxy",),
        "original_frame_count": len(sequence),
        "enhanced_frame_count": int(np.count_nonzero(np.asarray(enhanced.get("allowed", [])))),
        "original_fallback_region_count": int(np.size(enhanced.get("allowed", [])) - np.count_nonzero(np.asarray(enhanced.get("allowed", [])))) if enhanced.get("usable") else len(sequence) * len(REGION_NAMES),
        "fitting_status": gate,
        "gate_recommendation": gate,
        "reason_code": reason,
    }


def _frame_rows(identity_key: str, sequence, result: TemporalFittingResult, enhanced) -> list[dict[str, object]]:
    valid = np.asarray(result.frame_valid, dtype=np.bool_)
    confidence = np.asarray(result.frame_confidence)
    reproj = np.asarray(result.reprojection_error)
    rows = []
    for row in sequence:
        idx = int(row["sequence_index"])
        global_idx = int(row.get("global_sequence_index", idx))
        rows.append(
            {
                "identity_key": identity_key,
                "sequence_index": global_idx,
                "frame_index": int(row["frame_index"]),
                "frame_checksum": row["frame_checksum"],
                "crop_id": row["crop_id"],
                "expression_valid": bool(valid[idx]),
                "jaw_valid": bool(valid[idx]),
                "head_pose_valid": bool(valid[idx]),
                "camera_valid": bool(valid[idx]),
                "frame_confidence": float(confidence[idx]),
                "reprojection_error": None if not np.isfinite(reproj[idx]) else float(reproj[idx]),
                "effective_evidence_source": "enhanced" if bool(enhanced.get("usable")) and np.any(np.asarray(enhanced.get("allowed"))[idx]) else "original",
                "failure_reasons": () if bool(valid[idx]) else ("QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT",),
            }
        )
    return rows


def _source_rows(identity_key: str, sequence, enhanced) -> list[dict[str, object]]:
    allowed = np.asarray(enhanced.get("allowed", np.zeros((len(sequence), len(REGION_NAMES)), dtype=np.bool_)))
    rows = []
    for row in sequence:
        idx = int(row["sequence_index"])
        global_idx = int(row.get("global_sequence_index", idx))
        rows.append(
            {
                "identity_key": identity_key,
                "sequence_index": global_idx,
                "regions": {region: ("enhanced" if idx < allowed.shape[0] and col < allowed.shape[1] and bool(allowed[idx, col]) else "original") for col, region in enumerate(REGION_NAMES)},
            }
        )
    return rows


def _failure_rows(identity_key: str, sequence, result: TemporalFittingResult) -> list[dict[str, object]]:
    failure = np.asarray(result.failure_masks, dtype=np.bool_)
    return [
        {
            "identity_key": identity_key,
            "sequence_index": int(row.get("global_sequence_index", row["sequence_index"])),
            "failure": bool(failure[int(row["sequence_index"])]),
            "failure_code": None if not failure[int(row["sequence_index"])] else "QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT",
        }
        for row in sequence
    ]


def _frame_sequence_rows(sequence, stage04_root: Path, frame_timestamps: dict[int, float | None]) -> list[dict[str, object]]:
    rows = []
    for row in sequence:
        frame_index = int(row["frame_index"])
        crop_ref = str(row["face_crop_ref"])
        rows.append(
            {
                "row_index": int(row["sequence_index"]),
                "sequence_index": int(row["sequence_index"]),
                "source_frame_index": frame_index,
                "timestamp_seconds": frame_timestamps.get(frame_index, row.get("timestamp_seconds")),
                "identity_key": row["identity_key"],
                "tracklet_id": row["tracklet_id"],
                "crop_id": row["crop_id"],
                "crop_path": str(stage04_root / crop_ref),
                "face_crop_ref": crop_ref,
                "frame_checksum": row["frame_checksum"],
                "reconstruction_rank": row.get("reconstruction_rank"),
            }
        )
    return rows


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result = kwargs["result"]
    descriptor = kwargs["descriptor"]
    policy = kwargs["policy"]
    adapter = kwargs["adapter"]
    lineage = cap.write_text(
        "manifests/source_lineage.json",
        json.dumps(
            {
                "stage08": _package_lineage(kwargs["stage08_ref"]),
                "stage06": _package_lineage(kwargs["stage06_ref"]),
                "stage07": None if kwargs["stage07_ref"] is None else _package_lineage(kwargs["stage07_ref"]),
                "ordered_frame_manifest_hash": kwargs["sequence_hash"],
                "stage08_shape_coefficients_hash": kwargs["shape_coeff_hash"],
            },
            sort_keys=True,
        ),
    )
    immutable_shape_ref = cap.write_text(
        "manifests/immutable_shape_reference.json",
        json.dumps(
            {
                "source_run_id": kwargs["stage08_ref"].run_id,
                "source_stage": "08_canonical_shape",
                "source_version": kwargs["stage08_ref"].version,
                "shape_coefficients_path": "shape/shape_coefficients.npy",
                "shape_coefficients_checksum": kwargs["shape_coeff_hash"],
                "identity_shape_coefficients_checksums": kwargs["identity_shape_hashes"],
                "immutable": True,
            },
            sort_keys=True,
        ),
    )
    seq_ref = cap.write_text("manifests/ordered_frame_manifest_ref.json", json.dumps({"ordered_frame_manifest_hash": kwargs["sequence_hash"]}, sort_keys=True))
    policy_path = cap.write_text("manifests/fitting_policy.json", json.dumps(_plain(policy), sort_keys=True))
    adapter_path = cap.write_text("manifests/adapter_provenance.json", json.dumps({"adapter_name": adapter.adapter_name, "adapter_version": adapter.adapter_version, "model_descriptor": _plain(descriptor), "model_manifest_hash": descriptor.manifest_hash}, sort_keys=True))
    source_path = _write_jsonl(cap, "manifests/effective_evidence_source.jsonl", kwargs["source_rows"])
    frame_sequence_path = cap.write_text(
        "manifests/frame_sequence_manifest.json",
        json.dumps(
            {
                "schema_name": "stage09_frame_sequence_manifest",
                "schema_version": "1.0.0",
                "ordered_frame_manifest_hash": kwargs["sequence_hash"],
                "frames": kwargs["frame_sequence_rows"],
            },
            sort_keys=True,
        ),
    )
    expression_path = cap.write_bytes("parameters/expression_coefficients.npy", _npy(np.asarray(result.expression_coefficients, dtype=np.float32)))
    jaw_path = cap.write_bytes("parameters/jaw_pose.npy", _npy(np.asarray(result.jaw_pose, dtype=np.float32)))
    head_path = cap.write_bytes("parameters/head_pose.npy", _npy(np.asarray(result.head_pose, dtype=np.float32)))
    camera_path = cap.write_bytes("parameters/camera_parameters.npy", _npy(np.asarray(result.camera_parameters, dtype=np.float32)))
    identity_parameter_paths: list[tuple[str, Path]] = []
    for identity_key, identity_result in sorted(kwargs["identity_results"].items()):
        identity_root = f"parameters/identities/{identity_key}"
        original_camera = np.asarray(
            identity_result.temporal_metrics.get(
                "original_camera_parameters",
                identity_result.camera_parameters,
            ),
            dtype=np.float32,
        )
        shared_camera = np.asarray(identity_result.camera_parameters, dtype=np.float32)
        camera_residual = np.linalg.norm(original_camera - shared_camera, axis=1).astype(np.float32)
        identity_parameter_paths.extend(
            (
                (
                    "temporal_expression_parameters",
                    cap.write_bytes(
                        f"{identity_root}/expression_coefficients.npy",
                        _npy(np.asarray(identity_result.expression_coefficients, dtype=np.float32)),
                    ),
                ),
                (
                    "temporal_jaw_pose",
                    cap.write_bytes(
                        f"{identity_root}/jaw_pose.npy",
                        _npy(np.asarray(identity_result.jaw_pose, dtype=np.float32)),
                    ),
                ),
                (
                    "temporal_head_pose",
                    cap.write_bytes(
                        f"{identity_root}/head_pose.npy",
                        _npy(np.asarray(identity_result.head_pose, dtype=np.float32)),
                    ),
                ),
                (
                    "temporal_camera_parameters",
                    cap.write_bytes(
                        f"{identity_root}/camera_parameters.npy",
                        _npy(np.asarray(identity_result.camera_parameters, dtype=np.float32)),
                    ),
                ),
                (
                    "temporal_camera_parameters",
                    cap.write_bytes(
                        f"{identity_root}/camera_parameters_original.npy",
                        _npy(original_camera),
                    ),
                ),
                (
                    "temporal_fit_metrics",
                    cap.write_bytes(
                        f"{identity_root}/camera_shared_residual.npy",
                        _npy(camera_residual),
                    ),
                ),
            )
        )
    frame_conf_path = cap.write_bytes("confidence/frame_confidence.npy", _npy(np.asarray(result.frame_confidence, dtype=np.float32)))
    regional_conf_path = cap.write_bytes("confidence/regional_confidence.npy", _npy(np.asarray(result.regional_confidence, dtype=np.float32)))
    frame_valid_path = cap.write_bytes("confidence/frame_valid.npy", _npy(np.asarray(result.frame_valid, dtype=np.bool_)))
    reproj_path = cap.write_bytes("errors/reprojection_error.npy", _npy(np.asarray(result.reprojection_error, dtype=np.float32)))
    jump = np.asarray([result.temporal_metrics.get("maximum_parameter_jump", 0.0)], dtype=np.float32)
    jump_path = cap.write_bytes("errors/parameter_jump_metrics.npy", _npy(jump))
    failure_mask_path = cap.write_bytes("errors/failure_masks.npy", _npy(np.asarray(result.failure_masks, dtype=np.bool_)))
    failure_codes_path = _write_jsonl(cap, "errors/failure_codes.jsonl", kwargs["failure_rows"])
    projected = np.zeros((len(np.asarray(result.frame_valid)), 5, 2), dtype=np.float32)
    projected_path = cap.write_bytes("validation/projected_landmarks.npy", _npy(projected))
    visibility_path = cap.write_bytes("validation/visibility_predictions.npy", _npy(np.asarray(result.regional_confidence, dtype=np.float32)))
    overlay_path = _write_jsonl(cap, "validation/overlay_manifest.jsonl", kwargs["frame_rows"])
    identity_summary_path = _write_jsonl(cap, "metrics/identity_fitting_summary.jsonl", kwargs["identity_rows"])
    stage_summary_path = cap.write_text("metrics/stage_fitting_summary.json", json.dumps({"schema_name": "temporal_fitting_package", "failed_identity_count": len(kwargs["failed_identities"]), "sequence_length": len(np.asarray(result.frame_valid))}, sort_keys=True))
    temporal_metrics_path = cap.write_text("metrics/temporal_metrics.json", json.dumps(_plain(result.temporal_metrics), sort_keys=True))
    package_path = cap.write_text("outputs/temporal_fitting_package.json", json.dumps({"schema_name": "temporal_fitting_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True, "shape_source": "stage08_immutable_reference"}, sort_keys=True))
    return (
        ("effective_evidence_source_manifest", lineage),
        ("effective_evidence_source_manifest", immutable_shape_ref),
        ("effective_evidence_source_manifest", seq_ref),
        ("temporal_fit_policy", policy_path),
        ("temporal_fit_policy", adapter_path),
        ("effective_evidence_source_manifest", source_path),
        ("effective_evidence_source_manifest", frame_sequence_path),
        ("temporal_expression_parameters", expression_path),
        ("temporal_jaw_pose", jaw_path),
        ("temporal_head_pose", head_path),
        ("temporal_camera_parameters", camera_path),
        ("temporal_fit_confidence", frame_conf_path),
        ("temporal_fit_confidence", regional_conf_path),
        ("temporal_fit_confidence", frame_valid_path),
        ("temporal_reprojection_error", reproj_path),
        ("temporal_fit_metrics", jump_path),
        ("temporal_fit_failure_mask", failure_mask_path),
        ("temporal_fit_failure_mask", failure_codes_path),
        ("temporal_fit_validation_overlay", projected_path),
        ("temporal_fit_validation_overlay", visibility_path),
        ("temporal_fit_validation_overlay", overlay_path),
        ("temporal_fit_metrics", identity_summary_path),
        ("temporal_fit_metrics", stage_summary_path),
        ("temporal_fit_metrics", temporal_metrics_path),
        ("temporal_fitting_package", package_path),
    ) + tuple(identity_parameter_paths)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, "application/x-npy" if path.suffix == ".npy" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json"), file_sha256(path), path.stat().st_size, shape, dtype)


def _npy(array) -> bytes:
    buffer = BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(_plain(row), sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def _package_lineage(package) -> dict[str, str]:
    return {"stage_id": package.stage_id, "version": package.version, "content_hash": package.content_hash, "archive_hash": package.archive_hash, "schema_name": package.schema_name}


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value

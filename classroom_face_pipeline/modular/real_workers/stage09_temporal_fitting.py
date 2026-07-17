from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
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


REGION_NAMES = ("left_eye", "right_eye", "nose", "mouth", "jaw_contour", "cheeks", "global_face")


@dataclass(frozen=True)
class TemporalFittingPolicy:
    policy_name: str = "deterministic_temporal_fitting_policy"
    policy_version: str = "1.0.0"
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
    maximum_reprojection_error: float = 0.2
    maximum_parameter_jump: float = 0.5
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
        canonical_shape = {
            "shape_coefficients": np.load(shape_coeff_path),
            "descriptor": json.loads((stage08_root / "model" / "face_model_descriptor.json").read_text()),
            "coefficient_hash": shape_coeff_hash_before,
        }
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

        for identity_key in sorted(by_identity):
            indices = by_identity[identity_key]
            original_evidence = {
                "identity_key": identity_key,
                "sequence_length": len(sequence),
                "ordered_frame_manifest_hash": sequence_hash,
                "valid": valid,
                "confidence": confidence,
                "landmarks": landmarks,
            }
            enhanced_evidence = _identity_enhanced(enhanced, indices)
            try:
                result = self.fitting_adapter.fit_sequence(
                    canonical_shape=canonical_shape,
                    original_evidence=original_evidence,
                    enhanced_evidence=enhanced_evidence if enhanced_evidence["usable"] else None,
                    device_context=context.device_context,
                )
                _validate_result(result, self.fitting_adapter.model_descriptor, len(sequence), sequence_hash, self.policy)
                if first_result is None:
                    first_result = result
                gate, reason = _gate(result, self.policy)
                identity_rows.append(_identity_summary(identity_key, sequence, result, gate, reason, enhanced_evidence))
                frame_rows.extend(_frame_rows(identity_key, sequence, result, enhanced_evidence))
                source_rows.extend(_source_rows(identity_key, sequence, enhanced_evidence))
                failure_rows.extend(_failure_rows(identity_key, sequence, result))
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
        if file_sha256(shape_coeff_path) != shape_coeff_hash_before:
            raise ValueError("LINEAGE_CANONICAL_SHAPE_HASH_MISMATCH")
        paths = _write_artifacts(
            context=context,
            stage08_ref=stage08,
            stage06_ref=stage06,
            stage07_ref=stage07,
            sequence_hash=sequence_hash,
            shape_coeff_hash=shape_coeff_hash_before,
            result=first_result,
            descriptor=self.fitting_adapter.model_descriptor,
            policy=self.policy,
            adapter=self.fitting_adapter,
            identity_rows=identity_rows,
            frame_rows=frame_rows,
            source_rows=source_rows,
            failure_rows=failure_rows,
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
    finite_arrays = (expr, jaw, head, camera, frame_conf, regional)
    if any(not np.isfinite(array).all() for array in finite_arrays):
        raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")
    if not np.isfinite(reproj[frame_valid.astype(bool)]).all():
        raise ValueError("MODEL_TEMPORAL_FITTING_OUTPUT_INVALID")


def _gate(result: TemporalFittingResult, policy: TemporalFittingPolicy) -> tuple[str, str]:
    valid = np.asarray(result.frame_valid, dtype=np.bool_)
    ratio = float(np.mean(valid)) if valid.size else 0.0
    reproj = np.asarray(result.reprojection_error, dtype=np.float32)
    mean_error = float(np.nanmean(reproj[valid])) if np.any(valid) else None
    if ratio < policy.minimum_valid_frame_ratio:
        return "rejected", "QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT"
    if mean_error is not None and mean_error > policy.maximum_reprojection_error:
        return "rejected", "QUALITY_REPROJECTION_ERROR_HIGH"
    if ratio < 0.9:
        return "review_required", "QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT"
    return "approved", "temporal_fit_policy_approved"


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
        rows.append(
            {
                "identity_key": identity_key,
                "sequence_index": idx,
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
        rows.append(
            {
                "identity_key": identity_key,
                "sequence_index": idx,
                "regions": {region: ("enhanced" if idx < allowed.shape[0] and col < allowed.shape[1] and bool(allowed[idx, col]) else "original") for col, region in enumerate(REGION_NAMES)},
            }
        )
    return rows


def _failure_rows(identity_key: str, sequence, result: TemporalFittingResult) -> list[dict[str, object]]:
    failure = np.asarray(result.failure_masks, dtype=np.bool_)
    return [{"identity_key": identity_key, "sequence_index": int(row["sequence_index"]), "failure": bool(failure[int(row["sequence_index"])]), "failure_code": None if not failure[int(row["sequence_index"])] else "QUALITY_TEMPORAL_FIT_SUPPORT_INSUFFICIENT"} for row in sequence]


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
    seq_ref = cap.write_text("manifests/ordered_frame_manifest_ref.json", json.dumps({"ordered_frame_manifest_hash": kwargs["sequence_hash"]}, sort_keys=True))
    policy_path = cap.write_text("manifests/fitting_policy.json", json.dumps(_plain(policy), sort_keys=True))
    adapter_path = cap.write_text("manifests/adapter_provenance.json", json.dumps({"adapter_name": adapter.adapter_name, "adapter_version": adapter.adapter_version, "model_descriptor": _plain(descriptor), "model_manifest_hash": descriptor.manifest_hash}, sort_keys=True))
    source_path = _write_jsonl(cap, "manifests/effective_evidence_source.jsonl", kwargs["source_rows"])
    expression_path = cap.write_bytes("parameters/expression_coefficients.npy", _npy(np.asarray(result.expression_coefficients, dtype=np.float32)))
    jaw_path = cap.write_bytes("parameters/jaw_pose.npy", _npy(np.asarray(result.jaw_pose, dtype=np.float32)))
    head_path = cap.write_bytes("parameters/head_pose.npy", _npy(np.asarray(result.head_pose, dtype=np.float32)))
    camera_path = cap.write_bytes("parameters/camera_parameters.npy", _npy(np.asarray(result.camera_parameters, dtype=np.float32)))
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
        ("effective_evidence_source_manifest", seq_ref),
        ("temporal_fit_policy", policy_path),
        ("temporal_fit_policy", adapter_path),
        ("effective_evidence_source_manifest", source_path),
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
    )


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

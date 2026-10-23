from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.expression_refinement_adapter import (
    DeterministicExpressionRefinementAdapter,
    ExpressionRefinementAdapter,
    ExpressionRefinementModelDescriptor,
    ExpressionRefinementResult,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


REGION_NAMES = ("left_eye", "right_eye", "nose", "mouth", "jaw_contour", "cheeks", "global_face")


@dataclass(frozen=True)
class ExpressionRefinementPolicy:
    policy_name: str = "deterministic_expression_refinement_policy"
    policy_version: str = "1.0.0"
    minimum_valid_frame_ratio: float = 0.5
    maximum_rollback_ratio: float = 0.5
    maximum_mean_delta_magnitude: float = 0.05
    pose_convention_ref: str = "face_pose_camera_v1@1.0.0"


class RealStage10ExpressionRefinementWorker:
    worker_name = "real_stage10_expression_refinement"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        refinement_adapter: ExpressionRefinementAdapter | None = None,
        policy: ExpressionRefinementPolicy | None = None,
    ) -> None:
        self.refinement_adapter = refinement_adapter or DeterministicExpressionRefinementAdapter()
        if self.refinement_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or ExpressionRefinementPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage09, stage06, stage07 = _refs(context)
        roots = {
            package.stage_id: context.package_store.joinpath(*package.package_path.split("/"))
            for package in (stage09, stage06, *([stage07] if stage07 is not None else []))
        }
        stage09_root = roots["09_temporal_fitting"]
        stage06_root = roots["06_original_branch"]
        lineage09 = json.loads((stage09_root / "manifests" / "source_lineage.json").read_text())
        sequence_hash = str(lineage09["ordered_frame_manifest_hash"])
        sequence_summary = json.loads((stage06_root / "manifests" / "ordered_frame_manifest_summary.json").read_text())
        if sequence_hash != str(sequence_summary["ordered_frame_manifest_hash"]):
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
        if file_sha256(stage06_root / "manifests" / "ordered_frame_manifest.jsonl") != sequence_hash:
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
        sequence = _read_jsonl(stage06_root / "manifests" / "ordered_frame_manifest.jsonl")
        baseline_path = stage09_root / "parameters" / "expression_coefficients.npy"
        baseline_hash_before = file_sha256(baseline_path)
        expression = np.load(baseline_path)
        frame_valid = np.load(stage09_root / "confidence" / "frame_valid.npy")
        stage09_frame_sequence = _stage09_frame_sequence(stage09_root)
        fit_descriptor = json.loads((stage09_root / "manifests" / "adapter_provenance.json").read_text())["model_descriptor"]
        enhanced = _load_enhanced(stage07, roots.get("07_enhancement"), sequence_hash, len(sequence))
        by_identity: dict[str, list[int]] = {}
        for row in sequence:
            by_identity.setdefault(str(row["identity_key"]), []).append(int(row["sequence_index"]))

        first_result: ExpressionRefinementResult | None = None
        identity_rows: list[dict[str, object]] = []
        rollback_rows: list[dict[str, object]] = []
        source_rows: list[dict[str, object]] = []
        failed_identities: list[str] = []
        identity_results: dict[str, ExpressionRefinementResult] = {}
        combined_delta = np.zeros_like(expression)
        combined_effective = expression.copy()
        combined_regional = np.zeros((len(sequence), len(REGION_NAMES)), dtype=np.float32)
        combined_rollback = ~np.asarray(frame_valid, dtype=np.bool_)
        for identity_key in sorted(by_identity):
            indices = by_identity[identity_key]
            identity_sequence = [
                {**sequence[index], "global_sequence_index": index, "sequence_index": local_index}
                for local_index, index in enumerate(indices)
            ]
            identity_expression = expression[indices]
            identity_valid = frame_valid[indices]
            temporal_fit = {
                "identity_key": identity_key,
                "expression_coefficients": identity_expression,
                "frame_valid": identity_valid,
                "ordered_frame_manifest_hash": sequence_hash,
                "baseline_expression_hash": baseline_hash_before,
            }
            if len(stage09_frame_sequence) == len(sequence):
                temporal_fit["source_frame_indices"] = [
                    int(stage09_frame_sequence[index]["source_frame_index"]) for index in indices
                ]
            try:
                result = self.refinement_adapter.refine_sequence(
                    temporal_fit=temporal_fit,
                    original_evidence={"identity_key": identity_key, "sequence_length": len(identity_sequence)},
                    enhanced_evidence=_identity_enhanced(enhanced, indices),
                    device_context=context.device_context,
                )
                _validate_result(result, self.refinement_adapter.model_descriptor, fit_descriptor, identity_expression, identity_valid, sequence_hash, baseline_hash_before, self.policy)
                if first_result is None:
                    first_result = result
                identity_results[identity_key] = result
                combined_delta[indices] = np.asarray(result.refinement_delta)
                combined_effective[indices] = np.asarray(result.effective_refined_expression)
                combined_regional[indices] = np.asarray(result.regional_confidence)
                combined_rollback[indices] = np.asarray(result.rollback_mask)
                gate, reason = _gate(result, identity_valid, self.policy)
                identity_rows.append(_identity_summary(identity_key, result, identity_valid, gate, reason))
                rollback_rows.extend(_rollback_rows(identity_key, identity_sequence, result, identity_valid))
                source_rows.extend(_source_rows(identity_key, identity_sequence, {"allowed": np.asarray(enhanced["allowed"])[indices]}))
            except Exception as exc:
                failed_identities.append(identity_key)
                identity_rows.append({"identity_key": identity_key, "gate_recommendation": "rejected", "refinement_status": "rejected", "failure_reason": str(exc)})
        if first_result is None:
            raise ValueError("MODEL_EXPRESSION_REFINEMENT_OUTPUT_INVALID")
        combined_result = ExpressionRefinementResult(
            refinement_delta=combined_delta,
            effective_refined_expression=combined_effective,
            regional_confidence=combined_regional,
            rollback_mask=combined_rollback,
            rollback_evidence={"identity_count": len(identity_results)},
            refinement_metrics={
                "identity_count": len(identity_results),
                "failed_identity_count": len(failed_identities),
                "mean_delta_magnitude": float(np.mean(np.abs(combined_delta))),
                "rollback_ratio": float(np.mean(combined_rollback)),
            },
            model_manifest_hash=first_result.model_manifest_hash,
            ordered_frame_manifest_hash=sequence_hash,
            baseline_expression_hash=baseline_hash_before,
        )
        if file_sha256(baseline_path) != baseline_hash_before:
            raise ValueError("LINEAGE_TEMPORAL_EXPRESSION_HASH_MISMATCH")
        paths = _write_artifacts(
            context=context,
            stage09_ref=stage09,
            stage06_ref=stage06,
            stage07_ref=stage07,
            sequence_hash=sequence_hash,
            baseline_hash=baseline_hash_before,
            result=combined_result,
            identity_results=identity_results,
            descriptor=self.refinement_adapter.model_descriptor,
            policy=self.policy,
            adapter=self.refinement_adapter,
            identity_rows=identity_rows,
            rollback_rows=rollback_rows,
            source_rows=source_rows,
            failed_identities=failed_identities,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(_package_lineage(package) for package in (stage09, stage06, *([stage07] if stage07 is not None else []))),
            input_identity_hashes=tuple(package.content_hash for package in (stage09, stage06, *([stage07] if stage07 is not None else []))) + (sequence_hash, baseline_hash_before),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={"fixture_only": False, "publication_eligible": True, "sequence_length": len(sequence), "failed_identity_count": len(failed_identities)},
            semantic_manifest=semantic_manifest,
            output_schema_name="expression_refinement_package",
        )


def _refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"09_temporal_fitting", "06_original_branch"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["09_temporal_fitting"], refs["06_original_branch"], refs.get("07_enhancement")


def _stage09_frame_sequence(stage09_root: Path) -> list[dict[str, object]]:
    path = stage09_root / "manifests" / "frame_sequence_manifest.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    if not isinstance(frames, list):
        raise ValueError("CONTRACT_EXPRESSION_REFINEMENT_SEQUENCE_MISMATCH")
    return frames


def _load_enhanced(stage07, root: Path | None, sequence_hash: str, sequence_length: int) -> dict[str, object]:
    if stage07 is None or root is None:
        return {"status": "not_available", "usable": False, "allowed": np.zeros((sequence_length, len(REGION_NAMES)), dtype=np.bool_)}
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    if lineage.get("ordered_frame_manifest_hash") != sequence_hash:
        raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
    allowed = np.load(root / "masks" / "enhanced_region_allowed.npy")
    if allowed.shape[0] != sequence_length:
        raise ValueError("CONTRACT_EXPRESSION_REFINEMENT_SEQUENCE_MISMATCH")
    return {"status": "available_accepted" if np.any(allowed) else "rejected_unusable", "usable": bool(np.any(allowed)), "allowed": allowed}


def _identity_enhanced(enhanced: dict[str, object], indices: list[int]) -> dict[str, object] | None:
    allowed = np.asarray(enhanced["allowed"], dtype=np.bool_)[indices]
    if not bool(enhanced["usable"]) or not np.any(allowed):
        return None
    return {"status": enhanced["status"], "allowed": allowed}


def _validate_result(
    result: ExpressionRefinementResult,
    descriptor: ExpressionRefinementModelDescriptor,
    fit_descriptor: dict[str, object],
    baseline: np.ndarray,
    frame_valid: np.ndarray,
    sequence_hash: str,
    baseline_hash: str,
    policy: ExpressionRefinementPolicy,
) -> None:
    delta = np.asarray(result.refinement_delta)
    effective = np.asarray(result.effective_refined_expression)
    regional = np.asarray(result.regional_confidence)
    rollback = np.asarray(result.rollback_mask)
    if result.ordered_frame_manifest_hash != sequence_hash:
        raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
    if result.baseline_expression_hash != baseline_hash:
        raise ValueError("LINEAGE_TEMPORAL_EXPRESSION_HASH_MISMATCH")
    if result.model_manifest_hash != descriptor.manifest_hash:
        raise ValueError("MODEL_EXPRESSION_REFINEMENT_OUTPUT_INVALID")
    if descriptor.pose_convention_ref != policy.pose_convention_ref or fit_descriptor.get("pose_convention_ref") != policy.pose_convention_ref:
        raise ValueError("CONTRACT_POSE_CONVENTION_MISMATCH")
    if descriptor.expression_dimension != int(fit_descriptor["expression_dimension"]):
        raise ValueError("CONTRACT_REFINEMENT_EXPRESSION_DIMENSION_INVALID")
    if delta.shape != baseline.shape or effective.shape != baseline.shape:
        raise ValueError("CONTRACT_REFINEMENT_EXPRESSION_DIMENSION_INVALID")
    if regional.shape != (baseline.shape[0], len(REGION_NAMES)) or rollback.shape != (baseline.shape[0],):
        raise ValueError("CONTRACT_EXPRESSION_REFINEMENT_SEQUENCE_MISMATCH")
    if not np.isfinite(delta).all() or not np.isfinite(effective).all() or not np.isfinite(regional).all():
        raise ValueError("MODEL_EXPRESSION_REFINEMENT_OUTPUT_INVALID")
    if not np.allclose(effective[rollback.astype(bool)], baseline[rollback.astype(bool)]):
        raise ValueError("CONTRACT_ROLLBACK_MASK_INVALID")
    if np.any(rollback.astype(bool) & np.asarray(frame_valid, dtype=np.bool_)):
        return


def _gate(result: ExpressionRefinementResult, frame_valid: np.ndarray, policy: ExpressionRefinementPolicy) -> tuple[str, str]:
    valid_ratio = float(np.mean(np.asarray(frame_valid, dtype=np.bool_))) if frame_valid.size else 0.0
    rollback_ratio = float(np.mean(np.asarray(result.rollback_mask, dtype=np.bool_))) if np.asarray(result.rollback_mask).size else 0.0
    mean_delta = float(result.refinement_metrics.get("mean_delta_magnitude", 0.0))
    if valid_ratio < policy.minimum_valid_frame_ratio:
        return "rejected", "QUALITY_EXPRESSION_REFINEMENT_SUPPORT_INSUFFICIENT"
    if rollback_ratio > policy.maximum_rollback_ratio:
        return "review_required", "QUALITY_EXPRESSION_REFINEMENT_ROLLBACK_HIGH"
    if mean_delta > policy.maximum_mean_delta_magnitude:
        return "review_required", "QUALITY_EXPRESSION_REFINEMENT_DELTA_HIGH"
    return "approved", "expression_refinement_policy_approved"


def _identity_summary(identity_key: str, result: ExpressionRefinementResult, frame_valid: np.ndarray, gate: str, reason: str) -> dict[str, object]:
    rollback = np.asarray(result.rollback_mask, dtype=np.bool_)
    return {
        "identity_key": identity_key,
        "sequence_length": int(rollback.shape[0]),
        "valid_frame_count": int(np.count_nonzero(frame_valid)),
        "rollback_count": int(np.count_nonzero(rollback)),
        "mean_delta_magnitude": result.refinement_metrics.get("mean_delta_magnitude"),
        "refinement_status": gate,
        "gate_recommendation": gate,
        "reason_code": reason,
    }


def _rollback_rows(identity_key: str, sequence, result: ExpressionRefinementResult, frame_valid: np.ndarray) -> list[dict[str, object]]:
    rollback = np.asarray(result.rollback_mask, dtype=np.bool_)
    rows = []
    for row in sequence:
        idx = int(row["sequence_index"])
        rows.append({"identity_key": identity_key, "sequence_index": int(row.get("global_sequence_index", idx)), "rollback": bool(rollback[idx]), "baseline_frame_valid": bool(frame_valid[idx]), "reason_code": None if not rollback[idx] else "baseline_or_refinement_support_weak"})
    return rows


def _source_rows(identity_key: str, sequence, enhanced) -> list[dict[str, object]]:
    allowed = np.asarray(enhanced.get("allowed", np.zeros((len(sequence), len(REGION_NAMES)), dtype=np.bool_)))
    rows = []
    for row in sequence:
        idx = int(row["sequence_index"])
        rows.append({"identity_key": identity_key, "sequence_index": int(row.get("global_sequence_index", idx)), "regions": {region: ("enhanced" if idx < allowed.shape[0] and col < allowed.shape[1] and bool(allowed[idx, col]) else "original") for col, region in enumerate(REGION_NAMES)}})
    return rows


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result = kwargs["result"]
    descriptor = kwargs["descriptor"]
    policy = kwargs["policy"]
    adapter = kwargs["adapter"]
    lineage = cap.write_text("manifests/source_lineage.json", json.dumps({"stage09": _package_lineage(kwargs["stage09_ref"]), "stage06": _package_lineage(kwargs["stage06_ref"]), "stage07": None if kwargs["stage07_ref"] is None else _package_lineage(kwargs["stage07_ref"]), "ordered_frame_manifest_hash": kwargs["sequence_hash"], "stage09_expression_coefficients_hash": kwargs["baseline_hash"]}, sort_keys=True))
    seq_ref = cap.write_text("manifests/ordered_frame_manifest_ref.json", json.dumps({"ordered_frame_manifest_hash": kwargs["sequence_hash"]}, sort_keys=True))
    policy_path = cap.write_text("manifests/refinement_policy.json", json.dumps(_plain(policy), sort_keys=True))
    adapter_path = cap.write_text("manifests/adapter_provenance.json", json.dumps({"adapter_name": adapter.adapter_name, "adapter_version": adapter.adapter_version, "model_descriptor": _plain(descriptor), "model_manifest_hash": descriptor.manifest_hash}, sort_keys=True))
    source_path = _write_jsonl(cap, "manifests/effective_evidence_source.jsonl", kwargs["source_rows"])
    delta_path = cap.write_bytes("parameters/refinement_delta.npy", _npy(np.asarray(result.refinement_delta, dtype=np.float32)))
    effective_path = cap.write_bytes("parameters/effective_refined_expression.npy", _npy(np.asarray(result.effective_refined_expression, dtype=np.float32)))
    identity_parameter_paths: list[tuple[str, Path]] = []
    for identity_key, identity_result in sorted(kwargs["identity_results"].items()):
        identity_root = f"parameters/identities/{identity_key}"
        identity_parameter_paths.extend(
            (
                (
                    "refinement_delta",
                    cap.write_bytes(
                        f"{identity_root}/refinement_delta.npy",
                        _npy(np.asarray(identity_result.refinement_delta, dtype=np.float32)),
                    ),
                ),
                (
                    "effective_refined_expression",
                    cap.write_bytes(
                        f"{identity_root}/effective_refined_expression.npy",
                        _npy(np.asarray(identity_result.effective_refined_expression, dtype=np.float32)),
                    ),
                ),
            )
        )
    regional_path = cap.write_bytes("confidence/regional_confidence.npy", _npy(np.asarray(result.regional_confidence, dtype=np.float32)))
    rollback_path = cap.write_bytes("rollback/rollback_mask.npy", _npy(np.asarray(result.rollback_mask, dtype=np.bool_)))
    rollback_evidence_path = _write_jsonl(cap, "rollback/rollback_evidence.jsonl", kwargs["rollback_rows"])
    metrics_path = cap.write_text("metrics/refinement_metrics.json", json.dumps(_plain(result.refinement_metrics), sort_keys=True))
    identity_summary_path = _write_jsonl(cap, "metrics/identity_refinement_summary.jsonl", kwargs["identity_rows"])
    stage_summary_path = cap.write_text("metrics/stage_refinement_summary.json", json.dumps({"schema_name": "expression_refinement_package", "failed_identity_count": len(kwargs["failed_identities"]), "sequence_length": len(np.asarray(result.rollback_mask))}, sort_keys=True))
    package_path = cap.write_text("outputs/expression_refinement_package.json", json.dumps({"schema_name": "expression_refinement_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True, "baseline_expression_source": "stage09_immutable_reference"}, sort_keys=True))
    return (
        ("effective_evidence_source_manifest", lineage),
        ("effective_evidence_source_manifest", seq_ref),
        ("refinement_metrics", policy_path),
        ("refinement_metrics", adapter_path),
        ("effective_evidence_source_manifest", source_path),
        ("refinement_delta", delta_path),
        ("effective_refined_expression", effective_path),
        ("regional_confidence", regional_path),
        ("rollback_mask", rollback_path),
        ("rollback_evidence", rollback_evidence_path),
        ("refinement_metrics", metrics_path),
        ("refinement_metrics", identity_summary_path),
        ("refinement_metrics", stage_summary_path),
        ("expression_refinement_package", package_path),
    ) + tuple(identity_parameter_paths)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    media_type = "application/x-npy" if path.suffix == ".npy" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json")
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, media_type, file_sha256(path), path.stat().st_size, shape, dtype)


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

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.neutral_rig_adapter import (
    DeterministicNeutralRigAdapter,
    NeutralRigAdapter,
    NeutralRigModelDescriptor,
    NeutralRigResult,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


REGION_NAMES = ("left_eye", "right_eye", "nose", "mouth", "jaw_contour", "cheeks", "global_face")


@dataclass(frozen=True)
class NeutralRigPolicy:
    policy_name: str = "deterministic_neutral_rig_policy"
    policy_version: str = "1.0.0"
    minimum_neutral_confidence: float = 0.5
    review_neutral_confidence: float = 0.75
    maximum_regional_uncertainty: float = 0.5


class RealStage11NeutralRigWorker:
    worker_name = "real_stage11_neutral_rig"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, neutral_rig_adapter: NeutralRigAdapter | None = None, policy: NeutralRigPolicy | None = None) -> None:
        self.neutral_rig_adapter = neutral_rig_adapter or DeterministicNeutralRigAdapter()
        if self.neutral_rig_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or NeutralRigPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage08, stage09, stage10, stage05, stage06 = _refs(context)
        roots = {package.stage_id: context.package_store.joinpath(*package.package_path.split("/")) for package in (stage08, stage09, stage10, stage05, stage06)}
        stage08_root = roots["08_canonical_shape"]
        stage09_root = roots["09_temporal_fitting"]
        stage10_root = roots["10_expression_refinement"]
        stage06_root = roots["06_original_branch"]
        sequence_hash = json.loads((stage10_root / "manifests" / "source_lineage.json").read_text())["ordered_frame_manifest_hash"]
        if json.loads((stage09_root / "manifests" / "source_lineage.json").read_text())["ordered_frame_manifest_hash"] != sequence_hash:
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
        if json.loads((stage08_root / "manifests" / "sequence_manifest_ref.json").read_text())["ordered_frame_manifest_hash"] != sequence_hash:
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
        if file_sha256(stage06_root / "manifests" / "ordered_frame_manifest.jsonl") != sequence_hash:
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_MISMATCH")
        shape_path = stage08_root / "shape" / "shape_coefficients.npy"
        shape_hash_before = file_sha256(shape_path)
        refined_path = stage10_root / "parameters" / "effective_refined_expression.npy"
        refined_hash_before = file_sha256(refined_path)
        refined = np.load(refined_path)
        rollback = np.load(stage10_root / "rollback" / "rollback_mask.npy")
        temporal_expression_hash_before = file_sha256(stage09_root / "parameters" / "expression_coefficients.npy")
        if refined.shape[0] != rollback.shape[0]:
            raise ValueError("CONTRACT_NEUTRAL_RIG_SEQUENCE_MISMATCH")
        sequence = _read_jsonl(stage06_root / "manifests" / "ordered_frame_manifest.jsonl")
        by_identity: dict[str, list[int]] = {}
        for row in sequence:
            by_identity.setdefault(str(row["identity_key"]), []).append(int(row["sequence_index"]))
        first_result: NeutralRigResult | None = None
        identity_rows: list[dict[str, object]] = []
        failed_identities: list[str] = []
        identity_results: dict[str, NeutralRigResult] = {}
        identity_hashes: dict[str, dict[str, str]] = {}
        for identity_key in sorted(by_identity):
            indices = by_identity[identity_key]
            identity_shape_path = stage08_root / "shape" / "identities" / identity_key / "shape_coefficients.npy"
            identity_refined_path = stage10_root / "parameters" / "identities" / identity_key / "effective_refined_expression.npy"
            identity_temporal_path = stage09_root / "parameters" / "identities" / identity_key / "expression_coefficients.npy"
            if not all(path.is_file() for path in (identity_shape_path, identity_refined_path, identity_temporal_path)):
                failed_identities.append(identity_key)
                identity_rows.append({"identity_key": identity_key, "gate_recommendation": "rejected", "neutral_status": "rejected", "failure_reason": "DEPENDENCY_IDENTITY_ARTIFACT_MISSING"})
                continue
            identity_shape_hash = file_sha256(identity_shape_path)
            identity_refined_hash = file_sha256(identity_refined_path)
            identity_temporal_hash = file_sha256(identity_temporal_path)
            identity_refined = np.load(identity_refined_path)
            identity_rollback = rollback[indices]
            try:
                result = self.neutral_rig_adapter.build_neutral_rig(
                    canonical_shape={"shape_coefficients_hash": identity_shape_hash},
                    temporal_fit={"expression_coefficients_hash": identity_temporal_hash},
                    expression_refinement={
                        "identity_key": identity_key,
                        "effective_refined_expression": identity_refined,
                        "rollback_mask": identity_rollback,
                        "expression_source_hash": identity_refined_hash,
                        "ordered_frame_manifest_hash": sequence_hash,
                    },
                    original_evidence={"ordered_frame_manifest_hash": sequence_hash},
                    quality_selection={"stage_id": "05_quality_selection"},
                    device_context=context.device_context,
                )
                _validate_result(result, self.neutral_rig_adapter.model_descriptor, identity_refined, sequence_hash, identity_shape_hash, identity_refined_hash)
                if first_result is None:
                    first_result = result
                identity_results[identity_key] = result
                identity_hashes[identity_key] = {
                    "shape_hash": identity_shape_hash,
                    "temporal_expression_hash": identity_temporal_hash,
                    "refined_expression_hash": identity_refined_hash,
                }
                gate, reason = _gate(result, self.policy)
                identity_rows.append(_identity_summary(identity_key, result, gate, reason))
            except Exception as exc:
                failed_identities.append(identity_key)
                identity_rows.append({"identity_key": identity_key, "gate_recommendation": "rejected", "neutral_status": "rejected", "failure_reason": str(exc)})
        if first_result is None:
            raise ValueError("MODEL_NEUTRAL_RIG_OUTPUT_INVALID")
        if file_sha256(shape_path) != shape_hash_before or file_sha256(refined_path) != refined_hash_before or file_sha256(stage09_root / "parameters" / "expression_coefficients.npy") != temporal_expression_hash_before:
            raise ValueError("LINEAGE_IMMUTABLE_UPSTREAM_HASH_MISMATCH")
        paths = _write_artifacts(
            context=context,
            refs=(stage08, stage09, stage10, stage05, stage06),
            sequence_hash=sequence_hash,
            shape_hash=shape_hash_before,
            expression_hash=refined_hash_before,
            temporal_expression_hash=temporal_expression_hash_before,
            result=first_result,
            identity_results=identity_results,
            identity_hashes=identity_hashes,
            descriptor=self.neutral_rig_adapter.model_descriptor,
            policy=self.policy,
            adapter=self.neutral_rig_adapter,
            identity_rows=identity_rows,
            failed_identities=failed_identities,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(_package_lineage(package) for package in (stage08, stage09, stage10, stage05, stage06)),
            input_identity_hashes=tuple(package.content_hash for package in (stage08, stage09, stage10, stage05, stage06)) + (sequence_hash, shape_hash_before, refined_hash_before),
        )
        return FixtureWorkerResult(descriptors=descriptors, metrics={"fixture_only": False, "publication_eligible": True, "failed_identity_count": len(failed_identities)}, semantic_manifest=semantic_manifest, output_schema_name="neutral_rig_package")


def _refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"08_canonical_shape", "09_temporal_fitting", "10_expression_refinement", "05_quality_selection", "06_original_branch"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["08_canonical_shape"], refs["09_temporal_fitting"], refs["10_expression_refinement"], refs["05_quality_selection"], refs["06_original_branch"]


def _validate_result(result: NeutralRigResult, descriptor: NeutralRigModelDescriptor, refined: np.ndarray, sequence_hash: str, shape_hash: str, expression_hash: str) -> None:
    neutral_expression = np.asarray(result.neutral_expression)
    neutral_jaw = np.asarray(result.neutral_jaw_pose)
    uncertainty = np.asarray(result.regional_uncertainty)
    candidate_scores = np.asarray(result.candidate_scores)
    restriction = np.asarray(result.restriction_mask)
    if result.model_manifest_hash != descriptor.manifest_hash:
        raise ValueError("MODEL_NEUTRAL_RIG_OUTPUT_INVALID")
    if result.ordered_frame_manifest_hash != sequence_hash or result.shape_coefficients_hash != shape_hash or result.expression_source_hash != expression_hash:
        raise ValueError("LINEAGE_NEUTRAL_RIG_SOURCE_MISMATCH")
    if neutral_expression.shape != (descriptor.expression_dimension,) or neutral_jaw.shape != (3,):
        raise ValueError("CONTRACT_NEUTRAL_RIG_PARAMETER_INVALID")
    if uncertainty.shape != (len(REGION_NAMES),) or candidate_scores.shape != (refined.shape[0],) or restriction.shape != (refined.shape[0],):
        raise ValueError("CONTRACT_NEUTRAL_RIG_SEQUENCE_MISMATCH")
    if any(not np.isfinite(array).all() for array in (neutral_expression, neutral_jaw, uncertainty, candidate_scores)):
        raise ValueError("MODEL_NEUTRAL_RIG_OUTPUT_INVALID")


def _gate(result: NeutralRigResult, policy: NeutralRigPolicy) -> tuple[str, str]:
    confidence = float(result.validation_metrics.get("neutral_confidence", 0.0))
    uncertainty = float(np.max(np.asarray(result.regional_uncertainty)))
    if confidence < policy.minimum_neutral_confidence or uncertainty > policy.maximum_regional_uncertainty:
        return "rejected", "QUALITY_NEUTRAL_RIG_SUPPORT_INSUFFICIENT"
    if confidence < policy.review_neutral_confidence:
        return "review_required", "QUALITY_NEUTRAL_RIG_CONFIDENCE_WEAK"
    return "approved", "neutral_rig_policy_approved"


def _identity_summary(identity_key: str, result: NeutralRigResult, gate: str, reason: str) -> dict[str, object]:
    return {"identity_key": identity_key, "neutral_status": gate, "gate_recommendation": gate, "reason_code": reason, "neutral_confidence": result.validation_metrics.get("neutral_confidence"), "candidate_count": result.validation_metrics.get("candidate_count")}


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result = kwargs["result"]
    descriptor = kwargs["descriptor"]
    policy = kwargs["policy"]
    adapter = kwargs["adapter"]
    refs = kwargs["refs"]
    lineage = cap.write_text("manifests/source_lineage.json", json.dumps({"inputs": [_package_lineage(ref) for ref in refs], "ordered_frame_manifest_hash": kwargs["sequence_hash"], "stage08_shape_coefficients_hash": kwargs["shape_hash"], "stage09_expression_coefficients_hash": kwargs["temporal_expression_hash"], "stage10_effective_expression_hash": kwargs["expression_hash"]}, sort_keys=True))
    policy_path = cap.write_text("manifests/neutral_rig_policy.json", json.dumps(_plain(policy), sort_keys=True))
    adapter_path = cap.write_text("manifests/adapter_provenance.json", json.dumps({"adapter_name": adapter.adapter_name, "adapter_version": adapter.adapter_version, "model_descriptor": _plain(descriptor), "model_manifest_hash": descriptor.manifest_hash}, sort_keys=True))
    restriction_path = cap.write_bytes("manifests/restriction_mask.npy", _npy(np.asarray(result.restriction_mask, dtype=np.bool_)))
    fallback_path = cap.write_text("manifests/fallback_provenance.json", json.dumps(_plain(result.fallback_provenance), sort_keys=True))
    expr_path = cap.write_bytes("rig/neutral_expression.npy", _npy(np.asarray(result.neutral_expression, dtype=np.float32)))
    jaw_path = cap.write_bytes("rig/neutral_jaw_pose.npy", _npy(np.asarray(result.neutral_jaw_pose, dtype=np.float32)))
    candidate_path = cap.write_bytes("rig/neutral_candidate_scores.npy", _npy(np.asarray(result.candidate_scores, dtype=np.float32)))
    uncertainty_path = cap.write_bytes("uncertainty/regional_uncertainty.npy", _npy(np.asarray(result.regional_uncertainty, dtype=np.float32)))
    preview_mesh_path = cap.write_text("previews/neutral_preview_mesh.obj", "# deterministic governed neutral preview mesh\n")
    descriptor_path = cap.write_text("rig/neutral_rig_descriptor.json", json.dumps({"schema_name": "neutral_rig_package", "schema_version": "1.0.0", "shape_source": "stage08_immutable_reference", "expression_source": "stage10_effective_refined_expression"}, sort_keys=True))
    metrics_path = cap.write_text("metrics/neutral_validation_metrics.json", json.dumps(_plain(result.validation_metrics), sort_keys=True))
    identity_artifact_paths: list[tuple[str, Path]] = []
    for identity_key, identity_result in sorted(kwargs["identity_results"].items()):
        root = f"rig/identities/{identity_key}"
        identity_artifact_paths.extend(
            (
                (
                    "neutral_expression",
                    cap.write_bytes(
                        f"{root}/neutral_expression.npy",
                        _npy(np.asarray(identity_result.neutral_expression, dtype=np.float32)),
                    ),
                ),
                (
                    "neutral_jaw_pose",
                    cap.write_bytes(
                        f"{root}/neutral_jaw_pose.npy",
                        _npy(np.asarray(identity_result.neutral_jaw_pose, dtype=np.float32)),
                    ),
                ),
                (
                    "neutral_rig_descriptor",
                    cap.write_text(
                        f"{root}/rig_descriptor.json",
                        json.dumps(
                            {
                                "identity_key": identity_key,
                                **kwargs["identity_hashes"][identity_key],
                            },
                            sort_keys=True,
                        ),
                    ),
                ),
            )
        )
    identity_path = _write_jsonl(cap, "metrics/identity_neutral_rig_summary.jsonl", kwargs["identity_rows"])
    stage_path = cap.write_text("metrics/stage_neutral_rig_summary.json", json.dumps({"schema_name": "neutral_rig_package", "failed_identity_count": len(kwargs["failed_identities"])}, sort_keys=True))
    package_path = cap.write_text("outputs/neutral_rig_package.json", json.dumps({"schema_name": "neutral_rig_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True))
    return (
        ("fallback_provenance", lineage),
        ("neutral_rig_descriptor", policy_path),
        ("neutral_rig_descriptor", adapter_path),
        ("restriction_manifest", restriction_path),
        ("fallback_provenance", fallback_path),
        ("neutral_expression", expr_path),
        ("neutral_jaw_pose", jaw_path),
        ("neutral_candidate_manifest", candidate_path),
        ("regional_uncertainty", uncertainty_path),
        ("neutral_preview_mesh", preview_mesh_path),
        ("neutral_rig_descriptor", descriptor_path),
        ("neutral_validation_metrics", metrics_path),
        ("neutral_validation_metrics", identity_path),
        ("neutral_validation_metrics", stage_path),
        ("neutral_rig_package", package_path),
    ) + tuple(identity_artifact_paths)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    media_type = "application/x-npy" if path.suffix == ".npy" else ("text/plain" if path.suffix == ".obj" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json"))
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

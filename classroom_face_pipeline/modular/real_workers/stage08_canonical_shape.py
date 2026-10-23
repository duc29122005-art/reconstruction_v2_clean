from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.canonical_shape_adapter import (
    CanonicalShapeAdapter,
    DeterministicCanonicalShapeAdapter,
    ParametricFaceModelDescriptor,
    ShapeEstimationResult,
)
from classroom_face_pipeline.modular.foundation import canonical_hash, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


@dataclass(frozen=True)
class CanonicalShapePolicy:
    minimum_effective_frame_count: int = 2
    review_effective_frame_count: int = 3
    maximum_global_uncertainty: float = 0.75
    review_global_uncertainty: float = 0.5
    maximum_branch_coefficient_distance: float = 0.2
    coordinate_system_ref: str = "canonical_face_model_right_handed_y_up_v1@1.0.0"
    calibration_ref: str = "deterministic_shape_uncertainty_v1"


class RealStage08CanonicalShapeWorker:
    worker_name = "real_stage08_canonical_shape"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        shape_adapter: CanonicalShapeAdapter | None = None,
        policy: CanonicalShapePolicy | None = None,
    ) -> None:
        self.shape_adapter = shape_adapter or DeterministicCanonicalShapeAdapter()
        if self.shape_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or CanonicalShapePolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage05, stage06, stage07 = _refs(context)
        roots = {
            package.stage_id: context.package_store.joinpath(*package.package_path.split("/"))
            for package in (stage05, stage06, *( [stage07] if stage07 is not None else [] ))
        }
        stage05_root = roots["05_quality_selection"]
        stage06_root = roots["06_original_branch"]
        stage04_root = _stage04_root_from_stage06(context, stage06, stage06_root)
        selection_hash = json.loads((stage05_root / "manifests" / "reconstruction_selection_manifest.json").read_text())["selection_hash"]
        selection_path = stage05_root / "selections" / "reconstruction_selection.jsonl"
        if file_sha256(selection_path) != selection_hash:
            raise ValueError("LINEAGE_RECONSTRUCTION_SELECTION_HASH_MISMATCH")
        sequence = _read_jsonl(stage06_root / "manifests" / "ordered_frame_manifest.jsonl")
        sequence_summary = json.loads((stage06_root / "manifests" / "ordered_frame_manifest_summary.json").read_text())
        sequence_hash = str(sequence_summary["ordered_frame_manifest_hash"])
        if file_sha256(stage06_root / "manifests" / "ordered_frame_manifest.jsonl") != sequence_hash:
            raise ValueError("LINEAGE_ORDERED_FRAME_MANIFEST_HASH_MISMATCH")
        if any(row.get("reconstruction_selection_hash") != selection_hash for row in sequence):
            raise ValueError("LINEAGE_STAGE05_STAGE06_SELECTION_HASH_MISMATCH")
        landmarks_valid = np.load(stage06_root / "landmarks" / "landmark_valid.npy")
        confidence = np.load(stage06_root / "landmarks" / "landmark_confidence.npy")
        enhanced = _load_enhanced(stage07, roots.get("07_enhancement"), sequence_hash, len(sequence))
        by_identity: dict[str, list[int]] = {}
        for row in sequence:
            by_identity.setdefault(str(row["identity_key"]), []).append(int(row["sequence_index"]))

        descriptor = self.shape_adapter.model_descriptor
        original_results: dict[str, ShapeEstimationResult] = {}
        effective_results: dict[str, ShapeEstimationResult] = {}
        identity_rows: list[dict[str, object]] = []
        branch_rows: list[dict[str, object]] = []
        agreement_rows: list[dict[str, object]] = []
        source_rows: list[dict[str, object]] = []
        stage_failed_identities: list[str] = []

        for identity_key in sorted(by_identity):
            indices = by_identity[identity_key]
            original_evidence = {
                "identity_key": identity_key,
                "sequence_indices": indices,
                "frame_indices": [int(sequence[idx]["frame_index"]) for idx in indices],
                "face_crop_paths": [str(stage04_root / str(sequence[idx]["face_crop_ref"])) for idx in indices],
                "sequence_length": len(sequence),
                "valid": landmarks_valid[indices],
                "confidence": confidence[indices],
            }
            enhanced_evidence = _identity_enhanced(enhanced, indices)
            try:
                original = self.shape_adapter.estimate_shape(
                    original_evidence=original_evidence,
                    enhanced_evidence=None,
                    device_context=context.device_context,
                )
                _validate_result(original, descriptor, len(sequence), self.policy)
                enhanced_result = None
                if enhanced_evidence["usable"]:
                    enhanced_result = self.shape_adapter.estimate_shape(
                        original_evidence=original_evidence,
                        enhanced_evidence=enhanced_evidence,
                        device_context=context.device_context,
                    )
                    _validate_result(enhanced_result, descriptor, len(sequence), self.policy)
                effective = enhanced_result or original
                agreement = _agreement(original, enhanced_result)
                gate, reason = _gate(effective, agreement, self.policy)
                original_results[identity_key] = original
                effective_results[identity_key] = effective
                agreement_rows.append({"identity_key": identity_key, **agreement})
                branch_rows.append(
                    {
                        "identity_key": identity_key,
                        "original_branch_status": "available",
                        "enhanced_branch_status": enhanced_evidence["status"],
                        "effective_source": "enhanced" if enhanced_result is not None else "original",
                        "branch_selection_reason": reason if enhanced_result is None else "enhanced_accepted",
                    }
                )
                identity_rows.append(
                    {
                        "identity_key": identity_key,
                        "execution_status": "succeeded",
                        "gate_recommendation": gate,
                        "effective_frame_count": int(np.count_nonzero(np.asarray(effective.frame_weights))),
                        "global_shape_uncertainty": float(effective.uncertainty["global_shape_uncertainty"]),
                        "branch_selection_reason": reason,
                    }
                )
                source_rows.extend(_source_rows(identity_key, indices, enhanced_evidence, effective))
            except Exception as exc:
                stage_failed_identities.append(identity_key)
                identity_rows.append(
                    {
                        "identity_key": identity_key,
                        "execution_status": "succeeded",
                        "gate_recommendation": "rejected",
                        "failure_reason": str(exc),
                    }
                )
                branch_rows.append(
                    {
                        "identity_key": identity_key,
                        "original_branch_status": "failed_unavailable",
                        "enhanced_branch_status": enhanced_evidence["status"],
                        "effective_source": "not_available",
                        "branch_selection_reason": "identity_shape_estimation_failed",
                    }
                )
                agreement_rows.append({"identity_key": identity_key, "status": "not_available", "coefficient_l2": None, "conflict": False})

        if not effective_results:
            reasons = {
                str(row.get("identity_key")): str(row.get("failure_reason"))
                for row in identity_rows
                if row.get("failure_reason")
            }
            raise ValueError(f"MODEL_SHAPE_ESTIMATION_NO_VALID_IDENTITIES: {json.dumps(reasons, sort_keys=True)}")

        first_identity = sorted(effective_results)[0]
        first = effective_results[first_identity]
        paths = _write_artifacts(
            context=context,
            stage05_ref=stage05,
            stage06_ref=stage06,
            stage07_ref=stage07,
            descriptor=descriptor,
            original_results=original_results,
            effective_results=effective_results,
            first_result=first,
            identity_rows=identity_rows,
            branch_rows=branch_rows,
            agreement_rows=agreement_rows,
            source_rows=source_rows,
            sequence_hash=sequence_hash,
            selection_hash=selection_hash,
            policy=self.policy,
            adapter=self.shape_adapter,
            stage_failed_identities=stage_failed_identities,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path, descriptor) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(_package_lineage(package) for package in (stage05, stage06, *( [stage07] if stage07 is not None else [] ))),
            input_identity_hashes=tuple(
                package.content_hash for package in (stage05, stage06, *( [stage07] if stage07 is not None else [] ))
            )
            + (selection_hash, sequence_hash, descriptor.manifest_hash),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "identity_count": len(by_identity),
                "successful_identity_count": len(effective_results),
                "rejected_identity_count": sum(1 for row in identity_rows if row["gate_recommendation"] == "rejected"),
                "stage07_status": enhanced["status"],
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="canonical_shape_package",
        )


def _refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"05_quality_selection", "06_original_branch"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["05_quality_selection"], refs["06_original_branch"], refs.get("07_enhancement")


def _load_enhanced(stage07, root: Path | None, sequence_hash: str, sequence_length: int) -> dict[str, object]:
    if stage07 is None or root is None:
        return {"status": "not_available", "usable": False, "accepted_frame": np.zeros((sequence_length,), dtype=np.bool_)}
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    if lineage.get("ordered_frame_manifest_hash") != sequence_hash:
        raise ValueError("LINEAGE_STAGE07_SEQUENCE_MISMATCH")
    rows = _read_jsonl(root / "manifests" / "enhanced_frame_manifest.jsonl")
    if len(rows) != sequence_length or [int(row["sequence_index"]) for row in rows] != list(range(sequence_length)):
        raise ValueError("LINEAGE_STAGE07_SEQUENCE_MISMATCH")
    allowed = np.load(root / "masks" / "enhanced_region_allowed.npy")
    rejected = np.load(root / "masks" / "enhanced_region_rejected.npy")
    if allowed.shape[0] != sequence_length or rejected.shape[0] != sequence_length:
        raise ValueError("CONTRACT_ENHANCED_REGION_MASK_SEQUENCE_MISMATCH")
    accepted_frame = np.asarray([row["frame_status"] == "accepted" and bool(np.any(allowed[idx])) for idx, row in enumerate(rows)], dtype=np.bool_)
    if not bool(np.any(accepted_frame)):
        return {"status": "rejected_unusable", "usable": False, "accepted_frame": accepted_frame, "allowed": allowed, "rejected": rejected}
    status = "available_accepted" if bool(np.all(accepted_frame)) else "available_restricted"
    return {"status": status, "usable": True, "accepted_frame": accepted_frame, "allowed": allowed, "rejected": rejected}


def _identity_enhanced(enhanced: dict[str, object], indices: list[int]) -> dict[str, object]:
    accepted = np.asarray(enhanced["accepted_frame"], dtype=np.bool_)[indices]
    return {
        "status": enhanced["status"] if bool(np.any(accepted)) else ("rejected_unusable" if enhanced["status"] != "not_available" else "not_available"),
        "usable": bool(enhanced.get("usable")) and bool(np.any(accepted)),
        "accepted_frame": accepted,
    }


def _validate_result(result: ShapeEstimationResult, descriptor: ParametricFaceModelDescriptor, sequence_length: int, policy: CanonicalShapePolicy) -> None:
    coeff = np.asarray(result.shape_coefficients)
    vertices = np.asarray(result.base_vertices)
    faces = np.asarray(result.faces)
    weights = np.asarray(result.frame_weights)
    if coeff.shape != (descriptor.shape_dimension,):
        raise ValueError("CONTRACT_SHAPE_COEFFICIENT_DIMENSION_MISMATCH")
    if not np.isfinite(coeff).all() or not np.isfinite(vertices).all() or not np.isfinite(weights).all():
        raise ValueError("MODEL_SHAPE_OUTPUT_NON_FINITE")
    if vertices.shape != (descriptor.vertex_count, 3):
        raise ValueError("CONTRACT_VERTEX_COUNT_MISMATCH")
    if faces.shape != (descriptor.face_count, 3):
        raise ValueError("CONTRACT_FACE_COUNT_MISMATCH")
    if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= descriptor.vertex_count):
        raise ValueError("CONTRACT_FACE_INDEX_OUT_OF_BOUNDS")
    if weights.shape != (sequence_length,):
        raise ValueError("CONTRACT_FRAME_WEIGHT_SEQUENCE_MISMATCH")
    if np.any(weights < 0.0):
        raise ValueError("CONTRACT_FRAME_WEIGHT_NEGATIVE")
    total = float(weights.sum())
    if total > 0.0 and abs(total - 1.0) > 1e-5:
        raise ValueError("CONTRACT_FRAME_WEIGHT_NOT_NORMALIZED")
    topology_hash = _topology_hash(faces, descriptor)
    if topology_hash != descriptor.topology_hash:
        raise ValueError("CONTRACT_TOPOLOGY_HASH_MISMATCH")
    if descriptor.coordinate_system_ref != policy.coordinate_system_ref:
        raise ValueError("CONTRACT_MESH_COORDINATE_SYSTEM_MISMATCH")
    if result.model_manifest_hash != descriptor.manifest_hash:
        raise ValueError("CONTRACT_MODEL_MANIFEST_HASH_MISMATCH")


def _agreement(original: ShapeEstimationResult, enhanced: ShapeEstimationResult | None) -> dict[str, object]:
    if enhanced is None:
        return {"status": "not_available", "coefficient_l2": None, "conflict": False}
    distance = float(np.linalg.norm(np.asarray(original.shape_coefficients) - np.asarray(enhanced.shape_coefficients)))
    return {"status": "available", "coefficient_l2": round(distance, 6), "conflict": distance > 0.2}


def _gate(result: ShapeEstimationResult, agreement: dict[str, object], policy: CanonicalShapePolicy) -> tuple[str, str]:
    support = int(np.count_nonzero(np.asarray(result.frame_weights)))
    uncertainty = float(result.uncertainty["global_shape_uncertainty"])
    if support < policy.minimum_effective_frame_count or uncertainty > policy.maximum_global_uncertainty:
        return "rejected", "shape_support_or_uncertainty_policy_rejected"
    if support < policy.review_effective_frame_count or uncertainty > policy.review_global_uncertainty or agreement.get("conflict"):
        return "review_required", "shape_support_or_branch_agreement_review"
    return "approved", "shape_policy_approved"


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    context = kwargs["context"]
    cap = context.workspace_capability
    descriptor = kwargs["descriptor"]
    first = kwargs["first_result"]
    policy = kwargs["policy"]
    adapter = kwargs["adapter"]
    branch_rows = kwargs["branch_rows"]
    identity_rows = kwargs["identity_rows"]
    source_rows = kwargs["source_rows"]
    sequence_hash = kwargs["sequence_hash"]
    selection_hash = kwargs["selection_hash"]
    stage07_ref = kwargs["stage07_ref"]
    coefficient_uncertainty = np.asarray(first.uncertainty["per_coefficient_uncertainty"], dtype=np.float32)
    weights = np.asarray(first.frame_weights, dtype=np.float32)
    support = _support_summary(weights)
    model_descriptor = cap.write_text("model/face_model_descriptor.json", json.dumps(_plain(descriptor), sort_keys=True))
    model_provenance = cap.write_text(
        "model/model_provenance.json",
        json.dumps(
            {
                "adapter_name": adapter.adapter_name,
                "adapter_version": adapter.adapter_version,
                "model_manifest_hash": descriptor.manifest_hash,
                "license_resource_manifest": getattr(adapter, "license_resource_manifest", "deterministic_contract_resource_manifest@1.0.0"),
                "checkpoint_hash": getattr(adapter, "checkpoint_hash", None),
                "real_model_inference": bool(getattr(adapter, "real_model_inference", False)),
                "fixture_only": False,
            },
            sort_keys=True,
        ),
    )
    per_identity_paths: list[tuple[str, Path]] = []
    for identity_key, result in sorted(kwargs["effective_results"].items()):
        safe_identity = _safe_identity_key(identity_key)
        identity_root = f"shape/identities/{safe_identity}"
        per_identity_paths.append(
            ("canonical_shape_coefficients", cap.write_bytes(f"{identity_root}/shape_coefficients.npy", _npy(np.asarray(result.shape_coefficients, dtype=np.float32))))
        )
        per_identity_paths.append(
            ("canonical_base_mesh", cap.write_bytes(f"{identity_root}/canonical_vertices.npy", _npy(np.asarray(result.base_vertices, dtype=np.float32))))
        )
        per_identity_paths.append(
            ("canonical_base_mesh", cap.write_bytes(f"{identity_root}/topology_faces.npy", _npy(np.asarray(result.faces, dtype=np.int32))))
        )
        if result.mesh_obj is not None:
            per_identity_paths.append(("shape_only_mesh", cap.write_text(f"{identity_root}/canonical_mesh.obj", result.mesh_obj)))
        if result.preview_png is not None:
            per_identity_paths.append(("geometry_prior", cap.write_bytes(f"{identity_root}/preview_front.png", result.preview_png)))
        per_identity_paths.append(
            (
                "geometry_uncertainty",
                cap.write_text(
                    f"{identity_root}/canonical_shape_report.json",
                    json.dumps(
                        {
                            "identity_key": identity_key,
                            "shape_coefficients_hash": canonical_hash(np.asarray(result.shape_coefficients, dtype=np.float32).tolist()),
                            "canonical_vertices_shape": list(np.asarray(result.base_vertices).shape),
                            "topology_faces_shape": list(np.asarray(result.faces).shape),
                            "global_shape_uncertainty": float(result.uncertainty.get("global_shape_uncertainty", 0.0)),
                        },
                        sort_keys=True,
                    ),
                ),
            )
        )

    coeff_path = cap.write_bytes("shape/shape_coefficients.npy", _npy(np.asarray(first.shape_coefficients, dtype=np.float32)))
    vertices_path = cap.write_bytes("shape/canonical_vertices.npy", _npy(np.asarray(first.base_vertices, dtype=np.float32)))
    faces_path = cap.write_bytes("shape/topology_faces.npy", _npy(np.asarray(first.faces, dtype=np.int32)))
    mesh_path = None
    preview_path = None
    if first.mesh_obj is not None:
        mesh_path = cap.write_text("shape/canonical_mesh.obj", first.mesh_obj)
    if first.preview_png is not None:
        preview_path = cap.write_bytes("shape/preview_front.png", first.preview_png)
    weights_path = cap.write_bytes("shape/frame_aggregation_weights.npy", _npy(weights))
    coeff_unc_path = cap.write_bytes("uncertainty/coefficient_uncertainty.npy", _npy(coefficient_uncertainty))
    regional_unc = cap.write_text("uncertainty/regional_geometry_uncertainty.json", json.dumps(first.uncertainty["regional_geometry_uncertainty"], sort_keys=True))
    support_path = cap.write_text("uncertainty/support_summary.json", json.dumps(support, sort_keys=True))
    branch_status = cap.write_text("branches/branch_status.json", json.dumps({"identities": branch_rows}, sort_keys=True))
    agreement_path = cap.write_text(
        "branches/cross_branch_agreement.json",
        json.dumps({"identities": kwargs["agreement_rows"]}, sort_keys=True),
    )
    source_manifest = cap.write_text("branches/effective_source_manifest.json", json.dumps({"frames": source_rows}, sort_keys=True))
    lineage = cap.write_text(
        "manifests/source_lineage.json",
        json.dumps(
            {
                "stage05": _package_lineage(kwargs["stage05_ref"]),
                "stage06": _package_lineage(kwargs["stage06_ref"]),
                "stage07": None if stage07_ref is None else _package_lineage(stage07_ref),
                "reconstruction_selection_hash": selection_hash,
                "ordered_frame_manifest_hash": sequence_hash,
            },
            sort_keys=True,
        ),
    )
    sequence_ref = cap.write_text("manifests/sequence_manifest_ref.json", json.dumps({"ordered_frame_manifest_hash": sequence_hash}, sort_keys=True))
    policy_path = cap.write_text("manifests/shape_policy.json", json.dumps(_plain(policy), sort_keys=True))
    reproducibility_policy = cap.write_text(
        "manifests/reproducibility_policy.json",
        json.dumps(
            {
                "schema_name": "stage08_reproducibility_policy",
                "schema_version": "1.0.0",
                "execution_device": kwargs["context"].device_context.device,
                "bitwise_determinism_required": False,
                "topology_comparison": "exact",
                "shape_coefficients_comparison": {"method": "numpy_allclose", "rtol": 0.0001, "atol": 0.0001},
                "canonical_vertices_comparison": {"method": "numpy_allclose", "rtol": 0.00001, "atol": 0.000001},
                "primary_artifacts_quantized": False,
                "raw_artifact_checksums_preserved": True,
            },
            sort_keys=True,
        ),
    )
    identity_summary = cap.write_text("metrics/identity_shape_summary.json", json.dumps({"identities": identity_rows}, sort_keys=True))
    stage_summary = cap.write_text(
        "metrics/stage_shape_summary.json",
        json.dumps(
            {
                "schema_name": "canonical_shape_package",
                "identity_count": len(identity_rows),
                "successful_identity_count": len(kwargs["effective_results"]),
                "failed_identity_count": len(kwargs["stage_failed_identities"]),
                "stage_failed_identities": kwargs["stage_failed_identities"],
                "effective_frame_count": support["effective_frame_count"],
                "weight_entropy": support["weight_entropy"],
            },
            sort_keys=True,
        ),
    )
    package = cap.write_text(
        "outputs/canonical_shape_package.json",
        json.dumps(
            {
                "schema_name": "canonical_shape_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "semantic_boundary": "canonical_shape_only",
                "forbidden_semantics_absent": True,
            },
            sort_keys=True,
        ),
    )
    return (
        ("shape_model_provenance", model_descriptor),
        ("shape_model_provenance", model_provenance),
        *per_identity_paths,
        ("canonical_shape_coefficients", coeff_path),
        ("canonical_base_mesh", vertices_path),
        ("canonical_base_mesh", faces_path),
        *( (("shape_only_mesh", mesh_path),) if mesh_path is not None else () ),
        *( (("geometry_prior", preview_path),) if preview_path is not None else () ),
        ("frame_aggregation_weights", weights_path),
        ("geometry_uncertainty", coeff_unc_path),
        ("geometry_uncertainty", regional_unc),
        ("geometry_uncertainty", support_path),
        ("cross_branch_agreement", branch_status),
        ("cross_branch_agreement", agreement_path),
        ("shape_model_provenance", source_manifest),
        ("shape_model_provenance", lineage),
        ("shape_model_provenance", sequence_ref),
        ("geometry_prior", policy_path),
        ("geometry_prior", reproducibility_policy),
        ("geometry_uncertainty", identity_summary),
        ("geometry_uncertainty", stage_summary),
        ("canonical_shape_package", package),
    )


def _stage04_root_from_stage06(context: WorkerExecutionContext, stage06, stage06_root: Path) -> Path:
    lineage_path = stage06_root / "manifests" / "source_lineage.json"
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    stage04 = lineage.get("stage04")
    if not isinstance(stage04, dict):
        raise ValueError("LINEAGE_STAGE06_STAGE04_REF_MISSING")
    version = str(stage04.get("version", ""))
    if not version:
        raise ValueError("LINEAGE_STAGE06_STAGE04_VERSION_MISSING")
    return context.package_store / stage06.run_id / "04_context_crops" / version


def _topology_hash(faces: np.ndarray, descriptor: ParametricFaceModelDescriptor) -> str:
    if descriptor.model_name.startswith("deterministic"):
        return canonical_hash(
            {
                "faces": faces.astype(np.int32).tolist(),
                "vertex_ordering": "deterministic_shape_vertices_v1",
                "face_ordering": "deterministic_shape_faces_v1",
            }
        )
    return canonical_hash(
        {
            "faces": faces.astype(np.int32).tolist(),
            "vertex_ordering": "flame_vertices_from_deca_v1",
            "face_ordering": "flame_faces_from_deca_head_template_obj_v1",
        }
    )


def _source_rows(identity_key: str, indices: list[int], enhanced_evidence: dict[str, object], result: ShapeEstimationResult) -> list[dict[str, object]]:
    weights = np.asarray(result.frame_weights)
    accepted = np.asarray(enhanced_evidence.get("accepted_frame", np.zeros((len(indices),), dtype=np.bool_)))
    rows = []
    for local, sequence_index in enumerate(indices):
        rows.append(
            {
                "identity_key": identity_key,
                "sequence_index": sequence_index,
                "frame_weight": float(weights[sequence_index]),
                "enhanced_used": bool(local < len(accepted) and accepted[local]),
            }
        )
    return rows


def _support_summary(weights: np.ndarray) -> dict[str, object]:
    positive = weights[weights > 0]
    entropy = float(-np.sum(positive * np.log(np.maximum(positive, 1e-12)))) if positive.size else 0.0
    return {
        "effective_frame_count": int(np.count_nonzero(weights)),
        "weight_entropy": round(entropy, 6),
        "pose_support": "deterministic_sequence_proxy",
        "region_support": {region: "supported" for region in ("forehead", "eyes", "nose", "mouth", "jaw", "cheeks", "global_face")},
        "outlier_frames": [int(index) for index, value in enumerate(weights) if float(value) == 0.0],
        "support_count": int(np.count_nonzero(weights)),
        "calibration_ref": "deterministic_shape_uncertainty_v1",
    }


def _descriptor(root: Path, role: str, path: Path, descriptor: ParametricFaceModelDescriptor) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    return ArtifactDescriptor(
        relative_path=path.relative_to(root).as_posix(),
        semantic_role=role,
        media_type="application/x-npy" if path.suffix == ".npy" else "application/json",
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
        shape=shape,
        dtype=dtype,
        coordinate_system_ref=descriptor.coordinate_system_ref if role == "canonical_base_mesh" else None,
    )


def _npy(array) -> bytes:
    buffer = BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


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


def _safe_identity_key(identity_key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(identity_key))

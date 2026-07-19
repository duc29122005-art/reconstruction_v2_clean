from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.degradation_adapter import (
    DegradationAdapter,
    DegradationBatchResult,
    DeterministicDegradationAdapter,
)
from classroom_face_pipeline.modular.foundation import canonical_hash, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


@dataclass(frozen=True)
class ClassroomCameraProfile:
    profile_name: str = "deterministic_classroom_camera"
    profile_version: str = "1.0.0"
    target_resolution: tuple[int, int] | None = None
    blur_sigma_range: tuple[float, float] = (0.35, 0.95)
    noise_std_range: tuple[float, float] = (1.0, 5.0)
    jpeg_quality_range: tuple[int, int] = (52, 82)
    exposure_shift_range: tuple[float, float] = (-0.04, 0.04)
    color_temperature_shift_range: tuple[float, float] = (-0.03, 0.03)
    downscale_range: tuple[float, float] = (0.55, 0.85)

    @property
    def profile_hash(self) -> str:
        return canonical_hash(_plain(self))


@dataclass(frozen=True)
class DegradationPolicy:
    policy_name: str = "deterministic_classroom_degradation_policy"
    policy_version: str = "1.0.0"
    variants_per_composite: int = 2
    global_seed: int = 15015
    minimum_quality_score: float = 0.35
    review_quality_score: float = 0.7

    @property
    def policy_hash(self) -> str:
        return canonical_hash(_plain(self))


class RealStage15CameraDegradationWorker:
    worker_name = "real_stage15_camera_degradation"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        degradation_adapter: DegradationAdapter | None = None,
        camera_profile: ClassroomCameraProfile | None = None,
        policy: DegradationPolicy | None = None,
    ) -> None:
        self.degradation_adapter = degradation_adapter or DeterministicDegradationAdapter()
        if self.degradation_adapter.fixture_only:
            self.fixture_only = True
        self.camera_profile = camera_profile or ClassroomCameraProfile()
        self.policy = policy or DegradationPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        (stage14,) = _refs(context)
        stage14_root = context.package_store.joinpath(*stage14.package_path.split("/"))
        composite_hash_before = _tree_hash(stage14_root / "composites")
        composite_records = _composite_records(stage14_root)
        result = self.degradation_adapter.degrade(
            composite_records=composite_records,
            camera_profile=self.camera_profile,
            policy=self.policy,
            device_context=context.device_context,
        )
        _validate_result(result, expected_count=len(composite_records) * self.policy.variants_per_composite)
        gate, reason = _gate(result, self.policy)
        if _tree_hash(stage14_root / "composites") != composite_hash_before:
            raise ValueError("LINEAGE_STAGE14_COMPOSITE_HASH_MISMATCH")
        paths = _write_artifacts(
            context=context,
            stage14=stage14,
            result=result,
            composite_records=composite_records,
            camera_profile=self.camera_profile,
            policy=self.policy,
            adapter=self.degradation_adapter,
            gate=gate,
            reason=reason,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(_package_lineage(stage14),),
            input_identity_hashes=(stage14.content_hash, self.camera_profile.profile_hash, self.policy.policy_hash),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "publication_eligible": True,
                "variant_count": len(result.variants),
                "gate_recommendation": gate,
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="domain_degradation_package",
        )


def _refs(context: WorkerExecutionContext):
    refs = {p.stage_id: p for p in context.resolved_input.upstream_packages}
    missing = {"14_compositing"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return (refs["14_compositing"],)


def _composite_records(stage14_root: Path) -> list[dict[str, object]]:
    rows = _read_jsonl(stage14_root / "manifests" / "composite_manifest.jsonl")
    records = []
    for row in rows:
        ref = str(row["composite_ref"])
        image_path = stage14_root / ref
        rgb = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if rgb is None:
            raise ValueError("CONTRACT_DEGRADATION_COMPOSITE_REFERENCE_INVALID")
        semantic_base_key = f"identity_0001_{row['emotion']}_{row['view']}_{row['mode']}"
        records.append(
            {
                "render_id": row["render_id"],
                "emotion": row["emotion"],
                "view": row["view"],
                "mode": row["mode"],
                "composite_ref": ref,
                "composite_rgb": rgb,
                "semantic_base_key": semantic_base_key,
                "source_hash": file_sha256(image_path),
                "source_hash_int": int(file_sha256(image_path)[7:23], 16),
            }
        )
    return records


def _validate_result(result: DegradationBatchResult, expected_count: int) -> None:
    if len(result.variants) != expected_count:
        raise ValueError("CONTRACT_DEGRADATION_VARIANT_COUNT_INVALID")
    keys = [variant.variant_key for variant in result.variants]
    if len(keys) != len(set(keys)):
        raise ValueError("CONTRACT_DEGRADATION_VARIANT_KEY_NOT_UNIQUE")
    for variant in result.variants:
        rgb = np.asarray(variant.degraded_rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.isfinite(rgb).all():
            raise ValueError("MODEL_CAMERA_DEGRADATION_OUTPUT_INVALID")
        if not variant.operations:
            raise ValueError("CONTRACT_DEGRADATION_OPERATION_GRAPH_MISSING")


def _gate(result: DegradationBatchResult, policy: DegradationPolicy) -> tuple[str, str]:
    minimum = min(float(variant.metrics.get("quality_score", 0.0)) for variant in result.variants)
    if minimum < policy.minimum_quality_score:
        return "rejected", "QUALITY_DEGRADATION_RESULT_LOW"
    if minimum < policy.review_quality_score:
        return "review_required", "QUALITY_DEGRADATION_RESULT_REVIEW"
    return "approved", "degradation_policy_approved"


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result: DegradationBatchResult = kwargs["result"]
    records_by_ref = {record["composite_ref"]: record for record in kwargs["composite_records"]}
    paths: list[tuple[str, Path]] = []
    paths.append(("degradation_metrics", cap.write_text("manifests/source_lineage.json", json.dumps({"inputs": [_package_lineage(kwargs["stage14"])]}, sort_keys=True))))
    paths.append(("camera_profile_manifest", cap.write_text("manifests/camera_profile_manifest.json", json.dumps(_plain(kwargs["camera_profile"]) | {"profile_hash": kwargs["camera_profile"].profile_hash}, sort_keys=True))))
    paths.append(("degradation_metrics", cap.write_text("manifests/degradation_policy.json", json.dumps(_plain(kwargs["policy"]) | {"policy_hash": kwargs["policy"].policy_hash}, sort_keys=True))))
    paths.append(("degradation_metrics", cap.write_text("manifests/adapter_provenance.json", json.dumps({"adapter_name": kwargs["adapter"].adapter_name, "adapter_version": kwargs["adapter"].adapter_version, "adapter_manifest_hash": result.adapter_manifest_hash}, sort_keys=True))))
    variant_rows = []
    graph_rows = []
    metric_rows = []
    for variant in result.variants:
        record = records_by_ref[variant.source_composite_ref]
        rel = f"identity_0001/{variant.semantic_base_key}_variant_{variant.variant_index:03d}.png"
        paths.append(("camera_degraded_rgb", cap.write_bytes(f"degraded/{rel}", _png(np.asarray(variant.degraded_rgb, dtype=np.uint8)))))
        row = {
            "variant_key": variant.variant_key,
            "semantic_base_key": variant.semantic_base_key,
            "variant_index": variant.variant_index,
            "seed": variant.seed,
            "source_composite_ref": variant.source_composite_ref,
            "degraded_ref": f"degraded/{rel}",
            "emotion": record["emotion"],
            "view": record["view"],
            "source_composite_hash": record["source_hash"],
            "camera_profile_hash": kwargs["camera_profile"].profile_hash,
            "policy_hash": kwargs["policy"].policy_hash,
        }
        variant_rows.append(row)
        graph_rows.append(row | {"operations": variant.operations})
        metric_rows.append({"variant_key": variant.variant_key, **variant.metrics})
    paths.append(("degradation_variant_manifest", _write_jsonl(cap, "manifests/degradation_variant_manifest.jsonl", variant_rows)))
    paths.append(("degradation_operation_graph", _write_jsonl(cap, "manifests/degradation_operation_graph.jsonl", graph_rows)))
    paths.append(("degradation_metrics", _write_jsonl(cap, "metrics/degradation_metrics.jsonl", metric_rows)))
    paths.append(("degradation_metrics", _write_jsonl(cap, "metrics/identity_degradation_summary.jsonl", [{"identity_key": "identity_0001", "variant_count": len(result.variants), "gate_recommendation": kwargs["gate"]}])))
    paths.append(("degradation_metrics", cap.write_text("metrics/stage_degradation_summary.json", json.dumps({"schema_name": "domain_degradation_package", "variant_count": len(result.variants), "gate_recommendation": kwargs["gate"], "reason_code": kwargs["reason"]}, sort_keys=True))))
    paths.append(("domain_degradation_package", cap.write_text("outputs/domain_degradation_package.json", json.dumps({"schema_name": "domain_degradation_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True))))
    return tuple(paths)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    media_type = "image/png" if path.suffix == ".png" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json")
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, media_type, file_sha256(path), path.stat().st_size)


def _tree_hash(root: Path) -> str:
    return canonical_hash(tuple((path.relative_to(root).as_posix(), file_sha256(path)) for path in sorted(root.rglob("*")) if path.is_file()))


def _png(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise ValueError("MODEL_CAMERA_DEGRADATION_OUTPUT_INVALID")
    return encoded.tobytes()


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

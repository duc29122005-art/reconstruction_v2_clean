from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.render_adapter import (
    ControlledRenderAdapter,
    DeterministicControlledRenderAdapter,
    RenderBatchResult,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


@dataclass(frozen=True)
class ControlledRenderPolicy:
    policy_name: str = "deterministic_controlled_render_policy"
    policy_version: str = "1.0.0"
    required_emotions: tuple[str, ...] = ("neutral", "happy", "sad")
    required_views: tuple[str, ...] = ("front", "right_15", "left_15", "up_15", "down_15")
    pose_convention_ref: str = "face_pose_camera_v1@1.0.0"
    minimum_render_quality: float = 0.5
    review_render_quality: float = 0.75


class RealStage13ControlledRenderWorker:
    worker_name = "real_stage13_controlled_render"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, render_adapter: ControlledRenderAdapter | None = None, policy: ControlledRenderPolicy | None = None) -> None:
        self.render_adapter = render_adapter or DeterministicControlledRenderAdapter()
        if self.render_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or ControlledRenderPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage11, stage12, stage09 = _refs(context)
        roots = {package.stage_id: context.package_store.joinpath(*package.package_path.split("/")) for package in (stage11, stage12, stage09)}
        pose_descriptor = json.loads((roots["09_temporal_fitting"] / "manifests" / "adapter_provenance.json").read_text())["model_descriptor"]
        if pose_descriptor.get("pose_convention_ref") != self.policy.pose_convention_ref:
            raise ValueError("CONTRACT_POSE_CONVENTION_MISMATCH")
        rig_hash = file_sha256(roots["11_neutral_rig"] / "rig" / "neutral_expression.npy")
        preset_hash = file_sha256(roots["12_emotion_presets"] / "presets" / "happy_preset.json")
        result = self.render_adapter.render_exact_canonical_set(
            neutral_rig={"neutral_rig_hash": rig_hash},
            emotion_presets={"emotion_preset_hash": preset_hash},
            pose_convention_ref=self.policy.pose_convention_ref,
            device_context=context.device_context,
        )
        _validate_result(result, self.policy)
        gate, reason = _gate(result, self.policy)
        paths = _write_artifacts(context=context, refs=(stage11, stage12, stage09), result=result, policy=self.policy, adapter=self.render_adapter, gate=gate, reason=reason, rig_hash=rig_hash, preset_hash=preset_hash)
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(_package_lineage(package) for package in (stage11, stage12, stage09)),
            input_identity_hashes=(stage11.content_hash, stage12.content_hash, stage09.content_hash, rig_hash, preset_hash),
        )
        return FixtureWorkerResult(descriptors=descriptors, metrics={"fixture_only": False, "publication_eligible": True, "render_count": len(result.frames), "gate_recommendation": gate}, semantic_manifest=semantic_manifest, output_schema_name="controlled_render_package")


def _refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    missing = {"11_neutral_rig", "12_emotion_presets", "09_temporal_fitting"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["11_neutral_rig"], refs["12_emotion_presets"], refs["09_temporal_fitting"]


def _validate_result(result: RenderBatchResult, policy: ControlledRenderPolicy) -> None:
    if result.pose_convention_ref != policy.pose_convention_ref:
        raise ValueError("CONTRACT_POSE_CONVENTION_MISMATCH")
    pairs = {(frame.emotion, frame.view) for frame in result.frames}
    required = {(emotion, view) for emotion in policy.required_emotions for view in policy.required_views}
    if pairs != required:
        raise ValueError("CONTRACT_CONTROLLED_RENDER_SET_INCOMPLETE")
    for frame in result.frames:
        rgb = np.asarray(frame.rgb)
        alpha = np.asarray(frame.alpha)
        depth = np.asarray(frame.depth)
        normal = np.asarray(frame.normal)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or alpha.shape != rgb.shape[:2] or depth.shape != rgb.shape[:2] or normal.shape != rgb.shape:
            raise ValueError("CONTRACT_CONTROLLED_RENDER_TENSOR_INVALID")
        if any(not np.isfinite(array).all() for array in (rgb, alpha, depth, normal, np.asarray(frame.projected_landmarks), np.asarray(frame.visibility))):
            raise ValueError("MODEL_CONTROLLED_RENDER_OUTPUT_INVALID")
        if frame.requested_pose == frame.measured_pose:
            raise ValueError("CONTRACT_RENDER_POSE_VALIDATION_INVALID")


def _gate(result: RenderBatchResult, policy: ControlledRenderPolicy) -> tuple[str, str]:
    min_quality = min(float(frame.quality_score) for frame in result.frames)
    if min_quality < policy.minimum_render_quality:
        return "rejected", "QUALITY_CONTROLLED_RENDER_LOW"
    if min_quality < policy.review_render_quality:
        return "review_required", "QUALITY_CONTROLLED_RENDER_REVIEW"
    return "approved", "controlled_render_policy_approved"


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result: RenderBatchResult = kwargs["result"]
    policy = kwargs["policy"]
    adapter = kwargs["adapter"]
    gate = kwargs["gate"]
    reason = kwargs["reason"]
    paths: list[tuple[str, Path]] = []
    paths.append(("render_metrics", cap.write_text("manifests/source_lineage.json", json.dumps({"inputs": [_package_lineage(ref) for ref in kwargs["refs"]], "neutral_rig_hash": kwargs["rig_hash"], "emotion_preset_hash": kwargs["preset_hash"]}, sort_keys=True))))
    paths.append(("render_metrics", cap.write_text("manifests/render_policy.json", json.dumps(_plain(policy), sort_keys=True))))
    pose_rows = []
    metric_rows = []
    for frame in result.frames:
        stem = f"{frame.emotion}_{frame.view}"
        paths.append(("clean_render_rgb", cap.write_bytes(f"renders/exact/{frame.emotion}/{frame.view}/rgb.png", _png(np.asarray(frame.rgb, dtype=np.uint8)))))
        paths.append(("clean_render_alpha", cap.write_bytes(f"renders/exact/{frame.emotion}/{frame.view}/alpha.png", _png(np.asarray(frame.alpha, dtype=np.uint8)))))
        paths.append(("clean_render_depth", cap.write_bytes(f"renders/exact/{frame.emotion}/{frame.view}/depth.npy", _npy(np.asarray(frame.depth, dtype=np.float32)))))
        paths.append(("clean_render_normal", cap.write_bytes(f"renders/exact/{frame.emotion}/{frame.view}/normal.npy", _npy(np.asarray(frame.normal, dtype=np.float32)))))
        paths.append(("projected_landmarks", cap.write_bytes(f"validation/{stem}_projected_landmarks.npy", _npy(np.asarray(frame.projected_landmarks, dtype=np.float32)))))
        paths.append(("render_visibility", cap.write_bytes(f"validation/{stem}_visibility.npy", _npy(np.asarray(frame.visibility, dtype=np.float32)))))
        paths.append(("self_occlusion_mask", cap.write_bytes(f"validation/{stem}_self_occlusion_mask.npy", _npy(np.asarray(frame.self_occlusion_mask, dtype=np.bool_)))))
        pose_error = {key: float(frame.measured_pose[key] - frame.requested_pose[key]) for key in frame.requested_pose}
        pose_rows.append({"emotion": frame.emotion, "view": frame.view, "requested_pose": frame.requested_pose, "renderer_pose": frame.renderer_pose, "measured_pose": frame.measured_pose, "pose_error": pose_error})
        metric_rows.append({"emotion": frame.emotion, "view": frame.view, "quality_score": frame.quality_score})
    paths.append(("render_pose_manifest", _write_jsonl(cap, "manifests/render_pose_manifest.jsonl", pose_rows)))
    paths.append(("render_metrics", _write_jsonl(cap, "metrics/render_metrics.jsonl", metric_rows)))
    paths.append(("render_metrics", cap.write_text("metrics/stage_render_summary.json", json.dumps({"schema_name": "controlled_render_package", "render_count": len(result.frames), "gate_recommendation": gate, "reason_code": reason, "pose_convention_ref": result.pose_convention_ref}, sort_keys=True))))
    paths.append(("controlled_render_package", cap.write_text("outputs/controlled_render_package.json", json.dumps({"schema_name": "controlled_render_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True))))
    return tuple(paths)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    media_type = "image/png" if path.suffix == ".png" else ("application/x-npy" if path.suffix == ".npy" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json"))
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, media_type, file_sha256(path), path.stat().st_size, shape, dtype)


def _png(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise ValueError("MODEL_CONTROLLED_RENDER_OUTPUT_INVALID")
    return encoded.tobytes()


def _npy(array) -> bytes:
    buffer = BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(_plain(row), sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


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

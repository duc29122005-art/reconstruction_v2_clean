from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters.context_composite_adapter import (
    ContextCompositeAdapter,
    ContextCompositeResult,
    DeterministicContextCompositeAdapter,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


@dataclass(frozen=True)
class ContextCompositePolicy:
    policy_name: str = "deterministic_context_composite_policy"
    policy_version: str = "1.0.0"
    pose_convention_ref: str = "face_pose_camera_v1@1.0.0"
    minimum_boundary_quality: float = 0.5
    review_boundary_quality: float = 0.75
    allow_face_only_fallback: bool = True
    allow_transparent_fallback: bool = True


class RealStage14ContextCompositeWorker:
    worker_name = "real_stage14_context_composite"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, composite_adapter: ContextCompositeAdapter | None = None, policy: ContextCompositePolicy | None = None) -> None:
        self.composite_adapter = composite_adapter or DeterministicContextCompositeAdapter()
        if self.composite_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or ContextCompositePolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage13, stage04, stage05, stage09 = _refs(context)
        roots = {p.stage_id: context.package_store.joinpath(*p.package_path.split("/")) for p in (stage13, stage04, stage05, stage09)}
        pose_descriptor = json.loads((roots["09_temporal_fitting"] / "manifests" / "adapter_provenance.json").read_text())["model_descriptor"]
        if pose_descriptor.get("pose_convention_ref") != self.policy.pose_convention_ref:
            raise ValueError("CONTRACT_POSE_CONVENTION_MISMATCH")
        context_selection = roots["05_quality_selection"] / "selections" / "context_selection.jsonl"
        context_hash = file_sha256(context_selection)
        expected_hash = json.loads((roots["05_quality_selection"] / "manifests" / "context_selection_manifest.json").read_text())["selection_hash"]
        if context_hash != expected_hash:
            raise ValueError("LINEAGE_CONTEXT_SELECTION_HASH_MISMATCH")
        render_hash_before = _tree_hash(roots["13_rendering"] / "renders" / "exact")
        pose_rows = _read_jsonl(roots["13_rendering"] / "manifests" / "render_pose_manifest.jsonl")
        render_records = _render_records(roots["13_rendering"], pose_rows)
        candidates = _context_candidates(roots["04_context_crops"], roots["05_quality_selection"])
        selected = [_select_candidate(record, candidates) for record in render_records]
        result = self.composite_adapter.composite(render_records=render_records, context_candidates=[item for item in selected if item is not None], policy=self.policy, device_context=context.device_context)
        _validate_result(result, len(render_records))
        gate, reason = _gate(result, self.policy)
        if _tree_hash(roots["13_rendering"] / "renders" / "exact") != render_hash_before:
            raise ValueError("LINEAGE_STAGE13_RENDER_HASH_MISMATCH")
        paths = _write_artifacts(context=context, refs=(stage13, stage04, stage05, stage09), result=result, render_records=render_records, selected=selected, context_hash=context_hash, policy=self.policy, adapter=self.composite_adapter, gate=gate, reason=reason)
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(_package_lineage(p) for p in (stage13, stage04, stage05, stage09)),
            input_identity_hashes=(stage13.content_hash, stage04.content_hash, stage05.content_hash, stage09.content_hash, context_hash),
        )
        return FixtureWorkerResult(descriptors=descriptors, metrics={"fixture_only": False, "publication_eligible": True, "composite_count": len(result.frames), "gate_recommendation": gate}, semantic_manifest=semantic_manifest, output_schema_name="context_composite_package")


def _refs(context: WorkerExecutionContext):
    refs = {p.stage_id: p for p in context.resolved_input.upstream_packages}
    missing = {"13_rendering", "04_context_crops", "05_quality_selection", "09_temporal_fitting"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return refs["13_rendering"], refs["04_context_crops"], refs["05_quality_selection"], refs["09_temporal_fitting"]


def _render_records(root: Path, pose_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    records = []
    for row in pose_rows:
        emotion = str(row["emotion"])
        view = str(row["view"])
        base = root / "renders" / "exact" / emotion / view
        rgb = cv2.imread(str(base / "rgb.png"), cv2.IMREAD_COLOR)
        alpha = cv2.imread(str(base / "alpha.png"), cv2.IMREAD_GRAYSCALE)
        if rgb is None or alpha is None:
            raise ValueError("CONTRACT_CONTEXT_COMPOSITE_RENDER_REFERENCE_INVALID")
        records.append({"render_id": f"identity_0001_{emotion}_{view}", "emotion": emotion, "view": view, "render_rgb": rgb, "render_alpha": alpha, "target_render_pose": row["requested_pose"]})
    return records


def _context_candidates(stage04_root: Path, stage05_root: Path) -> list[dict[str, object]]:
    crop_rows = {row["crop_id"]: row for row in _read_jsonl(stage04_root / "manifests" / "crop_manifest.jsonl")}
    candidates = []
    for row in _read_jsonl(stage05_root / "selections" / "context_selection.jsonl"):
        crop = crop_rows.get(row["crop_id"])
        if not crop:
            continue
        image = cv2.imread(str(stage04_root / str(crop["context_crop_ref"])), cv2.IMREAD_COLOR)
        if image is None:
            continue
        pose = row.get("selection_pose_estimate", {"yaw_degrees": 0.0, "pitch_degrees": 0.0, "roll_degrees": 0.0})
        candidates.append({"crop_id": row["crop_id"], "frame_index": int(row["frame_index"]), "context_quality_score": float(row.get("context_score", 0.0)), "context_rgb": image, "source_context_pose": pose, "stage04_crop_ref": crop["context_crop_ref"]})
    return candidates


def _select_candidate(render_record: dict[str, object], candidates: list[dict[str, object]]) -> dict[str, object] | None:
    if not candidates:
        return None
    target = render_record["target_render_pose"]
    scored = []
    for c in candidates:
        source = c["source_context_pose"]
        distance = abs(float(target["yaw_degrees"]) - float(source.get("yaw_degrees", 0.0))) + abs(float(target["pitch_degrees"]) - float(source.get("pitch_degrees", 0.0)))
        scored.append((distance, -float(c["context_quality_score"]), int(c["frame_index"]), str(c["crop_id"]), c))
    return sorted(scored, key=lambda item: item[:4])[0][4] | {"pose_distance": sorted(scored, key=lambda item: item[:4])[0][0]}


def _validate_result(result: ContextCompositeResult, expected_count: int) -> None:
    if len(result.frames) != expected_count:
        raise ValueError("CONTRACT_CONTEXT_COMPOSITE_ROW_COUNT_INVALID")
    for frame in result.frames:
        rgb = np.asarray(frame.composite_rgb)
        alpha = np.asarray(frame.composite_alpha)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or alpha.shape != rgb.shape[:2]:
            raise ValueError("MODEL_CONTEXT_COMPOSITE_OUTPUT_INVALID")
        if frame.mode not in {"nearest_pose", "small_warp", "face_only_fallback", "transparent_fallback", "rejected"}:
            raise ValueError("CONTRACT_CONTEXT_COMPOSITE_MODE_INVALID")


def _gate(result: ContextCompositeResult, policy: ContextCompositePolicy) -> tuple[str, str]:
    minimum = min(float(frame.boundary_quality) for frame in result.frames)
    if minimum < policy.minimum_boundary_quality:
        return "rejected", "QUALITY_CONTEXT_COMPOSITE_LOW"
    if minimum < policy.review_boundary_quality:
        return "review_required", "QUALITY_CONTEXT_COMPOSITE_REVIEW"
    return "approved", "context_composite_policy_approved"


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result: ContextCompositeResult = kwargs["result"]
    selected = kwargs["selected"]
    render_records = kwargs["render_records"]
    paths: list[tuple[str, Path]] = []
    paths.append(("context_composite_metrics", cap.write_text("manifests/source_lineage.json", json.dumps({"inputs": [_package_lineage(p) for p in kwargs["refs"]], "context_selection_hash": kwargs["context_hash"]}, sort_keys=True))))
    paths.append(("context_composite_metrics", cap.write_text("manifests/composite_policy.json", json.dumps(_plain(kwargs["policy"]), sort_keys=True))))
    composite_rows = []
    candidate_rows = []
    fallback_rows = []
    boundary_rows = []
    color_rows = []
    for frame, record, candidate in zip(result.frames, render_records, selected):
        rel = f"identity_0001/{frame.emotion}_{frame.view}.png"
        paths.append(("context_composite_rgb", cap.write_bytes(f"composites/{rel}", _png(np.asarray(frame.composite_rgb, dtype=np.uint8)))))
        paths.append(("context_composite_alpha", cap.write_bytes(f"masks/identity_0001/composite_alpha/{frame.emotion}_{frame.view}.png", _png(np.asarray(frame.composite_alpha, dtype=np.uint8)))))
        paths.append(("composite_mask", cap.write_bytes(f"masks/identity_0001/blend_mask/{frame.emotion}_{frame.view}.png", _png(np.asarray(frame.blend_mask, dtype=np.uint8)))))
        paths.append(("composite_mask", cap.write_bytes(f"masks/identity_0001/context_validity/{frame.emotion}_{frame.view}.png", _png(np.asarray(frame.context_validity, dtype=np.uint8)))))
        composite_rows.append({"render_id": frame.render_id, "emotion": frame.emotion, "view": frame.view, "mode": frame.mode, "composite_ref": f"composites/{rel}"})
        candidate_rows.append({"render_id": frame.render_id, "selected_context_crop_id": None if candidate is None else candidate["crop_id"], "candidate_count": len([x for x in selected if x is not None]), "selection_mode": frame.mode, "pose_distance": None if candidate is None else candidate.get("pose_distance"), "context_quality_score": None if candidate is None else candidate.get("context_quality_score"), "target_render_pose": record["target_render_pose"], "source_context_pose": None if candidate is None else candidate.get("source_context_pose"), "pose_convention_ref": "face_pose_camera_v1@1.0.0", "tie_break_reason": "lowest_pose_distance"})
        fallback_rows.append({"render_id": frame.render_id, "mode": frame.mode, "fallback": frame.mode in {"face_only_fallback", "transparent_fallback"}})
        boundary_rows.append({"render_id": frame.render_id, "blend_boundary_quality": frame.boundary_quality})
        color_rows.append({"render_id": frame.render_id, "color_match_score": frame.color_match_score})
    paths.append(("context_source_manifest", _write_jsonl(cap, "manifests/context_source_manifest.jsonl", candidate_rows)))
    paths.append(("nearest_pose_candidate_manifest", _write_jsonl(cap, "manifests/nearest_pose_candidate_manifest.jsonl", candidate_rows)))
    paths.append(("context_source_manifest", _write_jsonl(cap, "manifests/composite_manifest.jsonl", composite_rows)))
    paths.append(("context_fallback_manifest", _write_jsonl(cap, "manifests/fallback_manifest.jsonl", fallback_rows)))
    paths.append(("context_warp_parameters", cap.write_text("manifests/warp_parameters.json", json.dumps({"mode": "deterministic"}, sort_keys=True))))
    paths.append(("blend_boundary_metrics", _write_jsonl(cap, "metrics/boundary_quality_metrics.jsonl", boundary_rows)))
    paths.append(("color_match_metrics", _write_jsonl(cap, "metrics/color_match_metrics.jsonl", color_rows)))
    paths.append(("context_composite_metrics", cap.write_text("metrics/stage_composite_summary.json", json.dumps({"schema_name": "context_composite_package", "composite_count": len(result.frames), "gate_recommendation": kwargs["gate"], "reason_code": kwargs["reason"]}, sort_keys=True))))
    paths.append(("context_composite_metrics", _write_jsonl(cap, "metrics/identity_composite_summary.jsonl", [{"identity_key": "identity_0001", "composite_count": len(result.frames), "gate_recommendation": kwargs["gate"]}])))
    paths.append(("context_composite_package", cap.write_text("outputs/context_composite_package.json", json.dumps({"schema_name": "context_composite_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True))))
    return tuple(paths)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    media_type = "image/png" if path.suffix == ".png" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json")
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, media_type, file_sha256(path), path.stat().st_size)


def _tree_hash(root: Path) -> str:
    return str(hash(tuple((path.relative_to(root).as_posix(), file_sha256(path)) for path in sorted(root.rglob("*")) if path.is_file())))


def _png(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise ValueError("MODEL_CONTEXT_COMPOSITE_OUTPUT_INVALID")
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

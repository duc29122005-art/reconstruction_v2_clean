from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import cv2

from classroom_face_pipeline.modular.foundation import canonical_hash, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext
from classroom_face_pipeline.modular.selection import (
    ContextSelectionPolicy,
    ReconstructionSelectionPolicy,
    SelectionCandidate,
    estimate_selection_pose,
    measure_quality,
    score_candidate,
    select_context,
    select_reconstruction,
)


class RealStage05QualitySelectionWorker:
    worker_name = "real_stage05_quality_selection"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        reconstruction_policy: ReconstructionSelectionPolicy | None = None,
        context_policy: ContextSelectionPolicy | None = None,
    ) -> None:
        self.reconstruction_policy = reconstruction_policy or ReconstructionSelectionPolicy()
        self.context_policy = context_policy or ContextSelectionPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage04 = _single_stage04_ref(context)
        stage04_root = context.package_store.joinpath(*stage04.package_path.split("/"))
        crop_records = _read_jsonl(stage04_root / "manifests" / "crop_manifest.jsonl")
        candidates = tuple(_candidate_from_crop(stage04_root, row, self.reconstruction_policy, self.context_policy) for row in crop_records)
        candidates = tuple(sorted(candidates, key=lambda item: (item.identity_key, item.frame_index, item.crop_id)))
        by_identity: dict[str, list[SelectionCandidate]] = {}
        for candidate in candidates:
            by_identity.setdefault(candidate.identity_key, []).append(candidate)

        reconstruction_rows: list[dict[str, object]] = []
        context_rows: list[dict[str, object]] = []
        identity_summary: list[dict[str, object]] = []
        for identity_key in sorted(by_identity):
            group = tuple(by_identity[identity_key])
            rec = select_reconstruction(group, self.reconstruction_policy)
            ctx = select_context(group, self.context_policy)
            reconstruction_rows.extend(rec)
            context_rows.extend(ctx)
            identity_summary.append(_identity_status(identity_key, rec, ctx, self.reconstruction_policy, self.context_policy))

        paths = _write_selection_artifacts(
            context=context,
            stage04_ref=stage04,
            candidates=candidates,
            reconstruction_rows=tuple(reconstruction_rows),
            context_rows=tuple(context_rows),
            identity_summary=identity_summary,
            reconstruction_policy=self.reconstruction_policy,
            context_policy=self.context_policy,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(_package_lineage(stage04),),
            input_identity_hashes=(stage04.content_hash,),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "candidate_count": len(candidates),
                "reconstruction_selected_count": len(reconstruction_rows),
                "context_selected_count": len(context_rows),
                "approved_identity_count": sum(1 for row in identity_summary if row["gate_recommendation"] == "approved"),
                "review_required_identity_count": sum(1 for row in identity_summary if row["gate_recommendation"] == "review_required"),
                "rejected_identity_count": sum(1 for row in identity_summary if row["gate_recommendation"] == "rejected"),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="quality_selection_package",
        )


def _single_stage04_ref(context: WorkerExecutionContext):
    refs = [package for package in context.resolved_input.upstream_packages if package.stage_id == "04_context_crops"]
    if len(refs) != 1:
        raise ValueError("DEPENDENCY_NOT_AVAILABLE: 04_context_crops")
    return refs[0]


def _candidate_from_crop(
    root: Path,
    row: dict[str, object],
    reconstruction_policy: ReconstructionSelectionPolicy,
    context_policy: ContextSelectionPolicy,
) -> SelectionCandidate:
    face = cv2.imread(str(root / str(row["face_crop_ref"])))
    context = cv2.imread(str(root / str(row["context_crop_ref"])))
    face_mask = cv2.imread(str(root / str(row["face_mask_ref"])), cv2.IMREAD_GRAYSCALE)
    context_mask = cv2.imread(str(root / str(row["context_mask_ref"])), cv2.IMREAD_GRAYSCALE)
    if face is None or context is None or face_mask is None or context_mask is None:
        raise ValueError("CONTRACT_UNKNOWN_CROP_REFERENCE")
    quality = measure_quality(
        face_image=face,
        context_image=context,
        face_mask=face_mask,
        context_mask=context_mask,
        source_face_width=float(row["source_face_width"]),
        source_face_height=float(row["source_face_height"]),
        crop_valid=bool(row["crop_valid"]),
    )
    pose = estimate_selection_pose(row.get("landmarks_5_xy"))
    rejection_reasons = []
    reconstruction_eligible = True
    if quality.face_sharpness < reconstruction_policy.minimum_face_sharpness:
        reconstruction_eligible = False
        rejection_reasons.append("QUALITY_FACE_SHARPNESS_LOW")
    if quality.landmark_stability < reconstruction_policy.minimum_landmark_stability:
        reconstruction_eligible = False
        rejection_reasons.append("QUALITY_LANDMARK_STABILITY_LOW")
    if quality.valid_pixel_ratio < reconstruction_policy.minimum_valid_pixel_ratio:
        reconstruction_eligible = False
        rejection_reasons.append("QUALITY_VALID_PIXEL_SUPPORT_LOW")
    if quality.face_padding_ratio > reconstruction_policy.maximum_face_padding_ratio:
        reconstruction_eligible = False
        rejection_reasons.append("QUALITY_FACE_PADDING_EXCESSIVE")
    context_eligible = True
    if 1.0 - quality.context_padding_ratio < context_policy.minimum_context_valid_ratio:
        context_eligible = False
        rejection_reasons.append("QUALITY_CONTEXT_SUPPORT_INSUFFICIENT")
    if quality.context_padding_ratio > context_policy.maximum_context_padding_ratio:
        context_eligible = False
        rejection_reasons.append("QUALITY_CONTEXT_PADDING_EXCESSIVE")
    candidate = SelectionCandidate(
        identity_key=str(row["identity_key"]),
        tracklet_id=str(row["tracklet_id"]),
        detection_id=str(row["detection_id"]),
        crop_id=str(row["crop_id"]),
        frame_index=int(row["frame_index"]),
        frame_checksum=str(row["frame_checksum"]),
        face_crop_ref=str(row["face_crop_ref"]),
        context_crop_ref=str(row["context_crop_ref"]),
        transform_ref=str(row["face_transform_ref"]),
        quality=quality,
        pose=pose,
        reconstruction_score=0.0,
        context_score=0.0,
        reconstruction_eligible=reconstruction_eligible,
        context_eligible=context_eligible,
        rejection_reasons=tuple(sorted(set(rejection_reasons))),
    )
    return SelectionCandidate(
        **{
            **asdict(candidate),
            "quality": quality,
            "pose": pose,
            "reconstruction_score": score_candidate(candidate, reconstruction_policy),
            "context_score": score_candidate(candidate, context_policy),
        }
    )


def _write_selection_artifacts(
    *,
    context: WorkerExecutionContext,
    stage04_ref,
    candidates: tuple[SelectionCandidate, ...],
    reconstruction_rows: tuple[dict[str, object], ...],
    context_rows: tuple[dict[str, object], ...],
    identity_summary: list[dict[str, object]],
    reconstruction_policy: ReconstructionSelectionPolicy,
    context_policy: ContextSelectionPolicy,
) -> tuple[tuple[str, Path], ...]:
    cap = context.workspace_capability
    candidate_quality = _write_jsonl(cap, "quality/candidate_quality.jsonl", [_candidate_quality_row(item) for item in candidates])
    pose_estimates = _write_jsonl(cap, "quality/pose_estimates.jsonl", [_pose_row(item) for item in candidates])
    reconstruction_path = _write_jsonl(cap, "selections/reconstruction_selection.jsonl", list(reconstruction_rows))
    context_path = _write_jsonl(cap, "selections/context_selection.jsonl", list(context_rows))
    reconstruction_hash = file_sha256(reconstruction_path)
    context_hash = file_sha256(context_path)
    candidate_manifest = cap.write_text(
        "manifests/candidate_manifest.json",
        json.dumps({"candidate_count": len(candidates)}, sort_keys=True),
    )
    reconstruction_manifest = cap.write_text(
        "manifests/reconstruction_selection_manifest.json",
        json.dumps(
            {
                "selector_name": "reconstruction_selection",
                "selection_hash": reconstruction_hash,
                "selected_count": len(reconstruction_rows),
                "policy_hash": reconstruction_policy.policy_hash,
            },
            sort_keys=True,
        ),
    )
    context_manifest = cap.write_text(
        "manifests/context_selection_manifest.json",
        json.dumps(
            {
                "selector_name": "context_selection",
                "selection_hash": context_hash,
                "selected_count": len(context_rows),
                "policy_hash": context_policy.policy_hash,
            },
            sort_keys=True,
        ),
    )
    policy_manifest = cap.write_text(
        "manifests/policy_manifest.json",
        json.dumps(
            {
                "reconstruction_policy": _plain(reconstruction_policy),
                "context_policy": _plain(context_policy),
            },
            sort_keys=True,
        ),
    )
    lineage = cap.write_text(
        "manifests/source_lineage.json",
        json.dumps({"stage04": _package_lineage(stage04_ref)}, sort_keys=True),
    )
    identity_summary_path = _write_jsonl(cap, "metrics/identity_selection_summary.jsonl", identity_summary)
    coverage = _coverage_summary(reconstruction_rows, context_rows)
    coverage_path = cap.write_text("metrics/coverage_summary.json", json.dumps(coverage, sort_keys=True))
    stage_summary = cap.write_text(
        "metrics/stage_selection_summary.json",
        json.dumps(
            {
                "candidate_count": len(candidates),
                "reconstruction_selected_count": len(reconstruction_rows),
                "context_selected_count": len(context_rows),
                "reconstruction_selection_hash": reconstruction_hash,
                "context_selection_hash": context_hash,
            },
            sort_keys=True,
        ),
    )
    summary = cap.write_text(
        "outputs/quality_selection_package.json",
        json.dumps(
            {
                "schema_name": "quality_selection_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "reconstruction_selection_hash": reconstruction_hash,
                "context_selection_hash": context_hash,
            },
            sort_keys=True,
        ),
    )
    return (
        ("selection_quality_metrics", candidate_quality),
        ("selection_pose_estimate", pose_estimates),
        ("reconstruction_selection", reconstruction_path),
        ("context_selection", context_path),
        ("selection_policy_manifest", candidate_manifest),
        ("reconstruction_selection", reconstruction_manifest),
        ("context_selection", context_manifest),
        ("selection_policy_manifest", policy_manifest),
        ("source_lineage", lineage),
        ("selection_coverage_summary", identity_summary_path),
        ("selection_coverage_summary", coverage_path),
        ("selection_quality_metrics", stage_summary),
        ("quality_selection_package", summary),
    )


def _candidate_quality_row(candidate: SelectionCandidate) -> dict[str, object]:
    return {
        "identity_key": candidate.identity_key,
        "tracklet_id": candidate.tracklet_id,
        "detection_id": candidate.detection_id,
        "crop_id": candidate.crop_id,
        "frame_index": candidate.frame_index,
        "frame_checksum": candidate.frame_checksum,
        "face_crop_ref": candidate.face_crop_ref,
        "context_crop_ref": candidate.context_crop_ref,
        "transform_ref": candidate.transform_ref,
        "quality": _plain(candidate.quality),
        "reconstruction_score": round(candidate.reconstruction_score, 6),
        "context_score": round(candidate.context_score, 6),
        "reconstruction_eligible": candidate.reconstruction_eligible,
        "context_eligible": candidate.context_eligible,
        "rejection_reasons": candidate.rejection_reasons,
    }


def _pose_row(candidate: SelectionCandidate) -> dict[str, object]:
    return {
        "crop_id": candidate.crop_id,
        "frame_index": candidate.frame_index,
        "identity_key": candidate.identity_key,
        "selection_pose_estimate": _plain(candidate.pose),
    }


def _identity_status(
    identity_key: str,
    reconstruction_rows: tuple[dict[str, object], ...],
    context_rows: tuple[dict[str, object], ...],
    reconstruction_policy: ReconstructionSelectionPolicy,
    context_policy: ContextSelectionPolicy,
) -> dict[str, object]:
    reconstruction_status = "sufficient" if len(reconstruction_rows) >= reconstruction_policy.minimum_selected_frames else "insufficient"
    context_status = "sufficient" if len(context_rows) >= context_policy.minimum_selected_frames else "partial"
    if reconstruction_status == "insufficient":
        gate = "rejected"
    elif context_status != "sufficient":
        gate = "review_required"
    else:
        gate = "approved"
    return {
        "identity_key": identity_key,
        "reconstruction_selection": {
            "status": reconstruction_status,
            "selected_count": len(reconstruction_rows),
            "coverage": sorted({row["coverage_bucket"] for row in reconstruction_rows}),
        },
        "context_selection": {
            "status": context_status,
            "selected_count": len(context_rows),
            "coverage": sorted({row["target_context_bucket"] for row in context_rows}),
        },
        "gate_recommendation": gate,
    }


def _coverage_summary(reconstruction_rows, context_rows) -> dict[str, object]:
    return {
        "reconstruction_buckets": sorted({row["coverage_bucket"] for row in reconstruction_rows}),
        "context_buckets": sorted({row["target_context_bucket"] for row in context_rows}),
    }


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(_plain(row), sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    return ArtifactDescriptor(
        relative_path=path.relative_to(root).as_posix(),
        semantic_role=role,
        media_type="application/x-jsonlines" if path.suffix == ".jsonl" else "application/json",
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
    )


def _package_lineage(package) -> dict[str, str]:
    return {
        "stage_id": package.stage_id,
        "version": package.version,
        "content_hash": package.content_hash,
        "archive_hash": package.archive_hash,
        "schema_name": package.schema_name,
    }


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value

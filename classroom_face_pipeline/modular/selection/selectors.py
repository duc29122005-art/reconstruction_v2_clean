from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.selection.policies import ContextSelectionPolicy, ReconstructionSelectionPolicy
from classroom_face_pipeline.modular.selection.pose import coverage_bucket
from classroom_face_pipeline.modular.selection.quality import QualityMetricSet


@dataclass(frozen=True)
class SelectionCandidate:
    identity_key: str
    tracklet_id: str
    detection_id: str
    crop_id: str
    frame_index: int
    frame_checksum: str
    face_crop_ref: str
    context_crop_ref: str
    transform_ref: str
    quality: QualityMetricSet
    pose: object
    reconstruction_score: float
    context_score: float
    reconstruction_eligible: bool
    context_eligible: bool
    rejection_reasons: tuple[str, ...]


def score_candidate(candidate: SelectionCandidate, policy: ReconstructionSelectionPolicy | ContextSelectionPolicy) -> float:
    q = candidate.quality
    if isinstance(policy, ReconstructionSelectionPolicy):
        return (
            q.face_sharpness * policy.sharpness_weight
            + q.landmark_stability * policy.landmark_weight
            + q.exposure_score * policy.exposure_weight
            + q.occlusion_score * policy.occlusion_weight
            + q.face_source_size_score * policy.source_size_weight
            + (1.0 if coverage_bucket(candidate.pose) != "other" else 0.0) * policy.pose_coverage_weight
        )
    completeness = _context_completeness(q)
    return (
        q.context_sharpness * policy.context_sharpness_weight
        + completeness * policy.completeness_weight
        + (1.0 - q.context_padding_ratio) * policy.padding_weight
        + (1.0 if coverage_bucket(candidate.pose) in {"front", "left", "right"} else 0.5) * policy.pose_match_weight
        + (1.0 - q.context_padding_ratio) * policy.background_support_weight
    )


def select_reconstruction(candidates: tuple[SelectionCandidate, ...], policy: ReconstructionSelectionPolicy) -> tuple[dict[str, object], ...]:
    eligible = [item for item in candidates if item.reconstruction_eligible]
    return _select_ranked(eligible, policy.maximum_selected_frames, "reconstruction")


def select_context(candidates: tuple[SelectionCandidate, ...], policy: ContextSelectionPolicy) -> tuple[dict[str, object], ...]:
    eligible = [item for item in candidates if item.context_eligible]
    return _select_ranked(eligible, policy.maximum_selected_frames, "context")


def _select_ranked(candidates: list[SelectionCandidate], maximum: int, selection_type: str) -> tuple[dict[str, object], ...]:
    selected: list[SelectionCandidate] = []
    for bucket in ("front", "left", "right", "up", "down"):
        bucket_items = [item for item in candidates if coverage_bucket(item.pose) == bucket and item not in selected]
        if bucket_items:
            selected.append(_sort_candidates(bucket_items, selection_type)[0])
        if len(selected) >= maximum:
            break
    remaining = [item for item in candidates if item not in selected]
    selected.extend(_sort_candidates(remaining, selection_type)[: max(0, maximum - len(selected))])
    rows = []
    for rank, item in enumerate(selected, start=1):
        bucket = coverage_bucket(item.pose)
        if selection_type == "reconstruction":
            rows.append(
                {
                    "identity_key": item.identity_key,
                    "rank": rank,
                    "crop_id": item.crop_id,
                    "frame_index": item.frame_index,
                    "frame_checksum": item.frame_checksum,
                    "face_crop_ref": item.face_crop_ref,
                    "transform_ref": item.transform_ref,
                    "selection_score": round(item.reconstruction_score, 6),
                    "coverage_bucket": bucket,
                    "coverage_contribution": 1.0 if bucket != "other" else 0.0,
                    "selection_reasons": ("HIGH_FACE_QUALITY", f"POSE_BUCKET_{bucket.upper()}"),
                }
            )
        else:
            rows.append(
                {
                    "identity_key": item.identity_key,
                    "rank": rank,
                    "crop_id": item.crop_id,
                    "frame_index": item.frame_index,
                    "frame_checksum": item.frame_checksum,
                    "context_crop_ref": item.context_crop_ref,
                    "transform_ref": item.transform_ref,
                    "selection_score": round(item.context_score, 6),
                    "target_context_bucket": bucket,
                    "completeness_score": round(_context_completeness(item.quality), 6),
                    "selection_reasons": ("HIGH_CONTEXT_SUPPORT", f"POSE_BUCKET_{bucket.upper()}"),
                }
            )
    return tuple(rows)


def _sort_candidates(candidates: list[SelectionCandidate], selection_type: str) -> list[SelectionCandidate]:
    score_attr = "reconstruction_score" if selection_type == "reconstruction" else "context_score"
    return sorted(
        candidates,
        key=lambda item: (
            -getattr(item, score_attr),
            -item.quality.face_sharpness,
            -item.quality.landmark_stability,
            item.quality.face_padding_ratio if selection_type == "reconstruction" else item.quality.context_padding_ratio,
            item.frame_index,
            item.crop_id,
        ),
    )


def _context_completeness(q: QualityMetricSet) -> float:
    values = [q.hair_support_score, q.ear_support_score, q.neck_support_score, q.shoulder_support_score]
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else 0.0


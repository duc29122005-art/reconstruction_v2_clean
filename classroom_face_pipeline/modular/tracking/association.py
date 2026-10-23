from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.tracking.policies import TrackingPolicy


@dataclass(frozen=True)
class DetectionObservation:
    detection_id: str
    frame_index: int
    timestamp_seconds: float
    bbox_xyxy: tuple[float, float, float, float]
    landmarks_5_xy: tuple[tuple[float, float], ...]
    detection_score: float
    embedding: tuple[float, ...] | None
    embedding_valid: bool
    frame_checksum: str


@dataclass(frozen=True)
class TrackObservation:
    detection_id: str
    frame_index: int
    association_cost: float
    motion_cost: float
    appearance_cost: float | None
    landmark_cost: float | None
    association_confidence: float


@dataclass(frozen=True)
class Tracklet:
    tracklet_id: str
    observations: tuple[TrackObservation, ...]
    start_frame: int
    end_frame: int
    median_center_x: float
    median_center_y: float
    median_width: float
    median_height: float
    status: str
    aggregate_embedding: tuple[float, ...] | None
    aggregate_embedding_valid: bool
    id_switch_risk: float
    split_evidence: tuple[str, ...]
    merge_candidates: tuple[str, ...]


@dataclass(frozen=True)
class AssociationEvidence:
    tracklet_id: str
    detection_id: str
    frame_index: int
    total_cost: float
    motion_cost: float
    iou_cost: float
    landmark_cost: float | None
    appearance_cost: float | None
    decision: str


@dataclass
class _ActiveTrack:
    tracklet_id: str
    first_detection_id: str
    detections: list[DetectionObservation]
    observations: list[TrackObservation]
    split_evidence: list[str]
    id_switch_risk: float = 0.0

    @property
    def last_detection(self) -> DetectionObservation:
        return self.detections[-1]


def parse_detection_rows(rows: Iterable[dict[str, object]]) -> tuple[DetectionObservation, ...]:
    observations = []
    seen: set[str] = set()
    for row in rows:
        detection_id = str(row["detection_id"])
        if detection_id in seen:
            raise ValueError("CONTRACT_DUPLICATE_DETECTION_ID")
        seen.add(detection_id)
        bbox = tuple(float(value) for value in row["bbox_xyxy"])
        landmarks = tuple(tuple(float(value) for value in point) for point in row["landmarks_5_xy"])
        if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("MODEL_TRACKING_OUTPUT_INVALID: bbox")
        if len(landmarks) != 5:
            raise ValueError("MODEL_TRACKING_OUTPUT_INVALID: landmarks")
        embedding = row.get("embedding")
        observations.append(
            DetectionObservation(
                detection_id=detection_id,
                frame_index=int(row["frame_index"]),
                timestamp_seconds=float(row["timestamp_seconds"]),
                bbox_xyxy=bbox,  # type: ignore[arg-type]
                landmarks_5_xy=landmarks,  # type: ignore[arg-type]
                detection_score=float(row["detection_score"]),
                embedding=tuple(float(value) for value in embedding) if embedding else None,
                embedding_valid=bool(row.get("embedding_valid", False)),
                frame_checksum=str(row["frame_checksum"]),
            )
        )
    return tuple(sorted(observations, key=lambda item: (item.frame_index, item.detection_id)))


def associate_detections(
    detections: Iterable[DetectionObservation],
    *,
    stage02_package_hash: str,
    policy: TrackingPolicy,
) -> tuple[tuple[Tracklet, ...], tuple[AssociationEvidence, ...], dict[str, DetectionObservation]]:
    ordered = sorted(detections, key=lambda item: (item.frame_index, item.detection_id))
    detections_by_id = {item.detection_id: item for item in ordered}
    active: list[_ActiveTrack] = []
    completed: list[_ActiveTrack] = []
    evidence: list[AssociationEvidence] = []

    for frame_index in sorted({item.frame_index for item in ordered}):
        frame_detections = [item for item in ordered if item.frame_index == frame_index]
        current_timestamp = min(item.timestamp_seconds for item in frame_detections)
        _terminate_expired(active, completed, frame_index, current_timestamp, policy)
        matched_tracks: set[str] = set()
        matched_detections: set[str] = set()
        candidates = []
        for track in active:
            if track.tracklet_id in matched_tracks:
                continue
            for detection in frame_detections:
                if detection.detection_id in matched_detections:
                    continue
                cost = association_cost(track.last_detection, detection, policy)
                if cost["total_cost"] <= policy.maximum_association_cost:
                    candidates.append((track, detection, cost))
        candidates.sort(
            key=lambda item: (
                item[2]["total_cost"],
                item[2]["motion_cost"],
                -item[1].detection_score,
                item[0].tracklet_id,
                item[1].detection_id,
            )
        )
        for track, detection, cost in candidates:
            if track.tracklet_id in matched_tracks or detection.detection_id in matched_detections:
                continue
            matched_tracks.add(track.tracklet_id)
            matched_detections.add(detection.detection_id)
            confidence = max(0.0, 1.0 - cost["total_cost"])
            track.detections.append(detection)
            if cost["total_cost"] >= policy.split_threshold:
                track.split_evidence.append(f"high_association_cost:{detection.detection_id}")
                track.id_switch_risk = max(track.id_switch_risk, min(1.0, cost["total_cost"]))
            track.observations.append(
                TrackObservation(
                    detection_id=detection.detection_id,
                    frame_index=detection.frame_index,
                    association_cost=round(cost["total_cost"], 6),
                    motion_cost=round(cost["motion_cost"], 6),
                    appearance_cost=_round_optional(cost["appearance_cost"]),
                    landmark_cost=_round_optional(cost["landmark_cost"]),
                    association_confidence=round(confidence, 6),
                )
            )
            evidence.append(
                AssociationEvidence(
                    tracklet_id=track.tracklet_id,
                    detection_id=detection.detection_id,
                    frame_index=detection.frame_index,
                    total_cost=round(cost["total_cost"], 6),
                    motion_cost=round(cost["motion_cost"], 6),
                    iou_cost=round(cost["iou_cost"], 6),
                    landmark_cost=_round_optional(cost["landmark_cost"]),
                    appearance_cost=_round_optional(cost["appearance_cost"]),
                    decision="matched",
                )
            )
        for detection in frame_detections:
            if detection.detection_id in matched_detections:
                continue
            tracklet_id = _tracklet_id(stage02_package_hash, detection.detection_id, policy)
            active.append(
                _ActiveTrack(
                    tracklet_id=tracklet_id,
                    first_detection_id=detection.detection_id,
                    detections=[detection],
                    observations=[
                        TrackObservation(
                            detection_id=detection.detection_id,
                            frame_index=detection.frame_index,
                            association_cost=0.0,
                            motion_cost=0.0,
                            appearance_cost=None,
                            landmark_cost=None,
                            association_confidence=1.0,
                        )
                    ],
                    split_evidence=(),
                )
            )
            active[-1].split_evidence = []
            evidence.append(
                AssociationEvidence(
                    tracklet_id=tracklet_id,
                    detection_id=detection.detection_id,
                    frame_index=detection.frame_index,
                    total_cost=0.0,
                    motion_cost=0.0,
                    iou_cost=0.0,
                    landmark_cost=None,
                    appearance_cost=None,
                    decision="new_tracklet",
                )
            )
    completed.extend(active)
    tracklets = tuple(_freeze_track(track, policy) for track in sorted(completed, key=lambda item: item.tracklet_id))
    return tracklets, tuple(evidence), detections_by_id


def association_cost(
    previous: DetectionObservation,
    current: DetectionObservation,
    policy: TrackingPolicy,
) -> dict[str, float | None]:
    iou = bbox_iou(previous.bbox_xyxy, current.bbox_xyxy)
    iou_cost = 1.0 - iou
    center_cost = center_distance_ratio(previous.bbox_xyxy, current.bbox_xyxy)
    scale_cost = scale_change_ratio(previous.bbox_xyxy, current.bbox_xyxy)
    motion_cost = min(1.0, 0.7 * center_cost + 0.3 * scale_cost)
    landmark = landmark_cost(previous.landmarks_5_xy, current.landmarks_5_xy, previous.bbox_xyxy)
    appearance = None
    if previous.embedding_valid and current.embedding_valid and previous.embedding and current.embedding:
        appearance = cosine_distance(previous.embedding, current.embedding)
    weighted = [
        (policy.motion_weight, motion_cost),
        (policy.iou_weight, iou_cost),
        (policy.landmark_weight, landmark),
    ]
    if appearance is not None:
        weighted.append((policy.appearance_weight, appearance))
    denominator = sum(weight for weight, _ in weighted)
    total = sum(weight * value for weight, value in weighted) / denominator if denominator else 1.0
    if iou < policy.minimum_iou:
        total = max(total, policy.maximum_association_cost + 0.01)
    if center_cost > policy.maximum_center_distance_ratio:
        total = max(total, policy.maximum_association_cost + 0.01)
    if scale_cost > policy.maximum_scale_change_ratio:
        total = max(total, policy.maximum_association_cost + 0.01)
    return {
        "total_cost": float(min(1.0, total)),
        "motion_cost": float(motion_cost),
        "iou_cost": float(iou_cost),
        "landmark_cost": float(landmark),
        "appearance_cost": float(appearance) if appearance is not None else None,
    }


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom else 0.0


def center_distance_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay = ((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0)
    bx, by = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
    scale = max(1.0, ((a[2] - a[0]) + (a[3] - a[1]) + (b[2] - b[0]) + (b[3] - b[1])) / 4.0)
    return math.hypot(ax - bx, ay - by) / scale


def scale_change_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    return max(abs(aw - bw) / aw, abs(ah - bh) / ah)


def landmark_cost(
    previous: tuple[tuple[float, float], ...],
    current: tuple[tuple[float, float], ...],
    previous_bbox: tuple[float, float, float, float],
) -> float:
    scale = max(1.0, previous_bbox[2] - previous_bbox[0], previous_bbox[3] - previous_bbox[1])
    distances = [math.hypot(a[0] - b[0], a[1] - b[1]) / scale for a, b in zip(previous, current)]
    return min(1.0, sum(distances) / len(distances)) if distances else 1.0


def cosine_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return (1.0 - similarity) / 2.0


def _terminate_expired(
    active: list[_ActiveTrack],
    completed: list[_ActiveTrack],
    current_frame: int,
    current_timestamp_seconds: float,
    policy: TrackingPolicy,
) -> None:
    expired = [
        track
        for track in active
        if _track_expired(track, current_frame, current_timestamp_seconds, policy)
    ]
    for track in expired:
        active.remove(track)
        completed.append(track)


def _track_expired(
    track: _ActiveTrack,
    current_frame: int,
    current_timestamp_seconds: float,
    policy: TrackingPolicy,
) -> bool:
    time_gap = current_timestamp_seconds - track.last_detection.timestamp_seconds
    if time_gap >= 0.0 and time_gap <= policy.max_time_gap_seconds:
        return False
    return current_frame - track.last_detection.frame_index > policy.max_frame_gap + 1


def _freeze_track(track: _ActiveTrack, policy: TrackingPolicy) -> Tracklet:
    status = "confirmed" if len(track.observations) >= policy.minimum_track_length else "insufficient_support"
    centers_x = [float((item.bbox_xyxy[0] + item.bbox_xyxy[2]) / 2.0) for item in track.detections]
    centers_y = [float((item.bbox_xyxy[1] + item.bbox_xyxy[3]) / 2.0) for item in track.detections]
    widths = [float(item.bbox_xyxy[2] - item.bbox_xyxy[0]) for item in track.detections]
    heights = [float(item.bbox_xyxy[3] - item.bbox_xyxy[1]) for item in track.detections]
    return Tracklet(
        tracklet_id=track.tracklet_id,
        observations=tuple(sorted(track.observations, key=lambda item: (item.frame_index, item.detection_id))),
        start_frame=min(item.frame_index for item in track.observations),
        end_frame=max(item.frame_index for item in track.observations),
        median_center_x=float(_median(centers_x)),
        median_center_y=float(_median(centers_y)),
        median_width=float(_median(widths)),
        median_height=float(_median(heights)),
        status=status,
        aggregate_embedding=None,
        aggregate_embedding_valid=False,
        id_switch_risk=round(track.id_switch_risk, 6),
        split_evidence=tuple(track.split_evidence),
        merge_candidates=(),
    )


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def with_aggregate_embedding(
    tracklet: Tracklet,
    embedding: tuple[float, ...] | None,
    valid: bool,
) -> Tracklet:
    return replace(tracklet, aggregate_embedding=embedding, aggregate_embedding_valid=valid)


def with_merge_candidates(tracklet: Tracklet, candidates: tuple[str, ...]) -> Tracklet:
    return replace(tracklet, merge_candidates=candidates)


def _tracklet_id(stage02_package_hash: str, first_detection_id: str, policy: TrackingPolicy) -> str:
    digest = canonical_hash(
        {
            "stage02_package_hash": stage02_package_hash,
            "first_detection_id": first_detection_id,
            "tracking_policy_hash": policy.policy_hash,
        }
    ).split(":", 1)[1]
    return f"track_{digest[:16]}"


def _round_optional(value: float | None) -> float | None:
    return round(value, 6) if value is not None else None


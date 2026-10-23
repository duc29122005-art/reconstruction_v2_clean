from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class TrackingPolicy:
    policy_name: str = "baseline_tracking_policy"
    policy_version: str = "1.0.0"
    max_frame_gap: int = 2
    max_time_gap_seconds: float = 1.0
    minimum_iou: float = 0.0
    maximum_center_distance_ratio: float = 1.0
    maximum_scale_change_ratio: float = 1.0
    motion_weight: float = 0.35
    iou_weight: float = 0.25
    landmark_weight: float = 0.20
    appearance_weight: float = 0.20
    maximum_association_cost: float = 0.65
    minimum_track_length: int = 2
    minimum_identity_detections: int = 1
    spatial_identity_merge_center_ratio: float = 0.85
    spatial_identity_merge_scale_ratio: float = 0.45
    merge_threshold: float = 0.15
    split_threshold: float = 0.75
    identity_grouping_threshold: float = 0.35
    embedding_outlier_distance: float = 0.55

    @property
    def policy_hash(self) -> str:
        return canonical_hash(self)


from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class OriginalEvidencePolicy:
    policy_name: str = "baseline_original_evidence"
    policy_version: str = "1.0.0"
    minimum_sequence_frames: int = 1
    minimum_valid_landmark_ratio: float = 0.50
    minimum_temporal_pair_ratio: float = 0.0
    maximum_frame_gap: int = 12
    maximum_time_gap_seconds: float = 5.0
    maximum_forward_backward_error: float = 2.0
    minimum_landmark_confidence: float = 0.50
    maximum_out_of_crop_tolerance_pixels: float = 2.0
    minimum_eye_region_support: float = 0.50
    minimum_brow_region_support: float = 0.25
    minimum_mouth_region_support: float = 0.50
    minimum_contour_region_support: float = 0.25
    transform_round_trip_tolerance: float = 1e-4

    @property
    def policy_hash(self) -> str:
        return canonical_hash(self)


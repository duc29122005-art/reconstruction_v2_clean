from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class TemporalEnhancementPolicy:
    policy_name: str = "baseline_temporal_enhancement"
    policy_version: str = "1.0.0"
    minimum_frame_confidence: float = 0.50
    maximum_global_landmark_drift: float = 0.08
    maximum_region_landmark_drift: float = 0.10
    maximum_temporal_flicker: float = 0.12
    minimum_visibility_consistency: float = 0.50
    critical_regions: tuple[str, ...] = ("left_eye", "right_eye", "mouth")
    minimum_accepted_frame_ratio: float = 0.50
    minimum_accepted_region_ratio: float = 0.50
    allow_partial_frame_acceptance: bool = True
    allow_original_fallback: bool = True

    @property
    def policy_hash(self) -> str:
        return canonical_hash(self)


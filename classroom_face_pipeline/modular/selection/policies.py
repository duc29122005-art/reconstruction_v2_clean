from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class ReconstructionSelectionPolicy:
    policy_name: str = "baseline_reconstruction_selection"
    policy_version: str = "1.0.0"
    maximum_selected_frames: int = 12
    minimum_selected_frames: int = 1
    minimum_face_sharpness: float = 0.0
    minimum_landmark_stability: float = 0.1
    minimum_valid_pixel_ratio: float = 0.25
    maximum_face_padding_ratio: float = 0.75
    sharpness_weight: float = 0.30
    landmark_weight: float = 0.15
    exposure_weight: float = 0.15
    occlusion_weight: float = 0.10
    source_size_weight: float = 0.15
    pose_coverage_weight: float = 0.10
    temporal_diversity_weight: float = 0.05

    @property
    def policy_hash(self) -> str:
        return canonical_hash(self)


@dataclass(frozen=True)
class ContextSelectionPolicy:
    policy_name: str = "baseline_context_selection"
    policy_version: str = "1.0.0"
    maximum_selected_frames: int = 12
    minimum_selected_frames: int = 1
    minimum_context_valid_ratio: float = 0.0
    maximum_context_padding_ratio: float = 1.0
    context_sharpness_weight: float = 0.20
    completeness_weight: float = 0.35
    padding_weight: float = 0.20
    pose_match_weight: float = 0.10
    background_support_weight: float = 0.10
    temporal_diversity_weight: float = 0.05

    @property
    def policy_hash(self) -> str:
        return canonical_hash(self)

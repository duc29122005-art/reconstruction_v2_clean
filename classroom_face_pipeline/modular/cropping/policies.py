from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash


@dataclass(frozen=True)
class CropPolicy:
    policy_name: str = "baseline_crop_context_policy"
    policy_version: str = "1.0.0"
    face_output_size: tuple[int, int] = (224, 224)
    context_output_size: tuple[int, int] = (320, 320)
    face_bbox_expansion: float = 1.35
    context_bbox_expansion_x: float = 3.0
    context_bbox_expansion_top: float = 2.4
    context_bbox_expansion_bottom: float = 3.2
    interpolation: str = "linear"
    border_mode: str = "constant"
    border_value: tuple[int, int, int] = (0, 0, 0)
    minimum_source_face_size: float = 12.0
    maximum_out_of_frame_ratio: float = 0.75
    transform_round_trip_tolerance: float = 1e-5

    @property
    def policy_hash(self) -> str:
        return canonical_hash(self)


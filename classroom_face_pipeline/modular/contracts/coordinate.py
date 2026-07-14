from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from .errors import CoordinatePolicyError


@dataclass(frozen=True)
class CoordinateDescriptor:
    descriptor_name: str
    descriptor_version: str
    properties: Mapping[str, object]


@dataclass(frozen=True)
class TransformChainDescriptor:
    chain_name: str
    source_descriptor: str
    target_descriptor: str
    matrix: tuple[tuple[float, ...], ...]
    inverse_chain_ref: str | None = None


class CoordinateDescriptorRegistry:
    def __init__(self) -> None:
        self._descriptors: dict[tuple[str, str], CoordinateDescriptor] = {}

    def register(self, descriptor: CoordinateDescriptor) -> None:
        self._descriptors[(descriptor.descriptor_name, descriptor.descriptor_version)] = descriptor

    def require(self, descriptor_name: str, descriptor_version: str) -> CoordinateDescriptor:
        try:
            return self._descriptors[(descriptor_name, descriptor_version)]
        except KeyError as exc:
            raise CoordinatePolicyError(
                f"Unknown coordinate descriptor: {descriptor_name}@{descriptor_version}"
            ) from exc

    @classmethod
    def with_defaults(cls) -> "CoordinateDescriptorRegistry":
        registry = cls()
        for name in (
            "video_pixel_v1",
            "face_crop_pixel_v1",
            "context_crop_pixel_v1",
            "flame_model_space_v1",
            "render_image_space_v1",
        ):
            registry.register(
                CoordinateDescriptor(
                    descriptor_name=name,
                    descriptor_version="1.0.0",
                    properties={
                        "origin": "top_left" if name.endswith("pixel_v1") else "model_origin",
                        "units": "pixels" if name.endswith("pixel_v1") else "model_units",
                    },
                )
            )
        registry.register(
            CoordinateDescriptor(
                descriptor_name="face_pose_camera_v1",
                descriptor_version="1.0.0",
                properties={
                    "handedness": "right_handed",
                    "units": "degrees",
                    "rotation_order": "YXZ",
                    "yaw_positive": "subject_turns_right",
                    "pitch_positive": "subject_looks_up",
                    "roll_positive": "clockwise_from_camera_view",
                    "camera_forward_axis": "-Z",
                    "rotation_subject": "head_rotation",
                },
            )
        )
        return registry


def validate_transform_chain(
    chain: TransformChainDescriptor,
    *,
    registry: CoordinateDescriptorRegistry,
    inverse: TransformChainDescriptor | None = None,
    tolerance: float = 1e-6,
) -> None:
    registry.require(chain.source_descriptor, "1.0.0")
    registry.require(chain.target_descriptor, "1.0.0")
    if len(chain.matrix) != 3 or any(len(row) != 3 for row in chain.matrix):
        raise CoordinatePolicyError("Transform chain matrix must be 3x3")
    if inverse is not None:
        product = _matmul(chain.matrix, inverse.matrix)
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        for row_index in range(3):
            for col_index in range(3):
                if math.fabs(product[row_index][col_index] - identity[row_index][col_index]) > tolerance:
                    raise CoordinatePolicyError("Transform inverse consistency failed")


def _matmul(
    left: tuple[tuple[float, ...], ...],
    right: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(sum(left[row][idx] * right[idx][col] for idx in range(3)) for col in range(3))
        for row in range(3)
    )


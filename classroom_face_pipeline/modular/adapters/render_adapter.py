from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class RenderFrame:
    emotion: str
    view: str
    requested_pose: dict[str, float]
    renderer_pose: dict[str, float]
    measured_pose: dict[str, float]
    rgb: object
    alpha: object
    depth: object
    normal: object
    projected_landmarks: object
    visibility: object
    self_occlusion_mask: object
    quality_score: float


@dataclass(frozen=True)
class RenderBatchResult:
    frames: tuple[RenderFrame, ...]
    pose_convention_ref: str
    renderer_manifest_hash: str


class ControlledRenderAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    renderer_manifest_hash: str

    def render_exact_canonical_set(
        self,
        *,
        neutral_rig: object,
        emotion_presets: object,
        pose_convention_ref: str,
        device_context: DeviceContext,
    ) -> RenderBatchResult: ...


class DeterministicControlledRenderAdapter:
    adapter_name = "deterministic_controlled_render_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, image_size: int = 64, quality_score: float = 0.95, fail: bool = False) -> None:
        self.image_size = image_size
        self.quality_score = quality_score
        self.fail = fail
        self.renderer_manifest_hash = canonical_hash({"adapter": self.adapter_name, "version": self.adapter_version, "image_size": image_size})

    def render_exact_canonical_set(
        self,
        *,
        neutral_rig: object,
        emotion_presets: object,
        pose_convention_ref: str,
        device_context: DeviceContext,
    ) -> RenderBatchResult:
        if self.fail:
            raise RuntimeError("MODEL_CONTROLLED_RENDER_LOAD_FAILED")
        targets = {
            "front": (0.0, 0.0),
            "right_15": (15.0, 0.0),
            "left_15": (-15.0, 0.0),
            "up_15": (0.0, 15.0),
            "down_15": (0.0, -15.0),
        }
        frames: list[RenderFrame] = []
        for emotion_index, emotion in enumerate(("neutral", "happy", "sad")):
            for view_index, (view, (yaw, pitch)) in enumerate(targets.items()):
                requested = {"yaw_degrees": yaw, "pitch_degrees": pitch, "roll_degrees": 0.0}
                renderer_pose = {"yaw_degrees": yaw, "pitch_degrees": pitch, "roll_degrees": 0.0}
                measured = {"yaw_degrees": yaw + 0.05, "pitch_degrees": pitch - 0.05, "roll_degrees": 0.0}
                rgb = _rgb_image(self.image_size, emotion_index, view_index)
                alpha = np.full((self.image_size, self.image_size), 255, dtype=np.uint8)
                depth = np.full((self.image_size, self.image_size), 0.5 + view_index * 0.01, dtype=np.float32)
                normal = np.dstack(
                    [
                        np.full((self.image_size, self.image_size), 0.5, dtype=np.float32),
                        np.full((self.image_size, self.image_size), 0.5, dtype=np.float32),
                        np.full((self.image_size, self.image_size), 1.0, dtype=np.float32),
                    ]
                )
                frames.append(
                    RenderFrame(
                        emotion=emotion,
                        view=view,
                        requested_pose=requested,
                        renderer_pose=renderer_pose,
                        measured_pose=measured,
                        rgb=rgb,
                        alpha=alpha,
                        depth=depth,
                        normal=normal,
                        projected_landmarks=np.asarray([[16.0, 20.0], [48.0, 20.0], [32.0, 32.0], [22.0, 46.0], [42.0, 46.0]], dtype=np.float32),
                        visibility=np.ones((5,), dtype=np.float32),
                        self_occlusion_mask=np.zeros((self.image_size, self.image_size), dtype=np.bool_),
                        quality_score=self.quality_score,
                    )
                )
        return RenderBatchResult(frames=tuple(frames), pose_convention_ref=pose_convention_ref, renderer_manifest_hash=self.renderer_manifest_hash)


def _rgb_image(size: int, emotion_index: int, view_index: int) -> np.ndarray:
    y, x = np.indices((size, size))
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[..., 0] = (x * 3 + 40 + emotion_index * 50) % 255
    image[..., 1] = (y * 3 + 60 + view_index * 30) % 255
    image[..., 2] = 120 + emotion_index * 30
    return image

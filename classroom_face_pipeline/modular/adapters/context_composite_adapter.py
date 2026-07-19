from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class ContextCompositeFrame:
    render_id: str
    emotion: str
    view: str
    mode: str
    composite_rgb: object
    composite_alpha: object
    blend_mask: object
    context_validity: object
    warp_parameters: object
    boundary_quality: float
    color_match_score: float


@dataclass(frozen=True)
class ContextCompositeResult:
    frames: tuple[ContextCompositeFrame, ...]
    adapter_manifest_hash: str


class ContextCompositeAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    adapter_manifest_hash: str

    def composite(
        self,
        *,
        render_records: object,
        context_candidates: object,
        policy: object,
        device_context: DeviceContext,
    ) -> ContextCompositeResult: ...


class DeterministicContextCompositeAdapter:
    adapter_name = "deterministic_context_composite_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, force_mode: str | None = None, quality_score: float = 0.9, fail: bool = False) -> None:
        self.force_mode = force_mode
        self.quality_score = quality_score
        self.fail = fail
        self.adapter_manifest_hash = canonical_hash({"adapter": self.adapter_name, "version": self.adapter_version, "force_mode": force_mode})

    def composite(
        self,
        *,
        render_records: object,
        context_candidates: object,
        policy: object,
        device_context: DeviceContext,
    ) -> ContextCompositeResult:
        if self.fail:
            raise RuntimeError("MODEL_CONTEXT_COMPOSITE_LOAD_FAILED")
        candidates = list(context_candidates)  # type: ignore[arg-type]
        frames = []
        for record in render_records:  # type: ignore[assignment]
            mode = self.force_mode or ("nearest_pose" if candidates else "transparent_fallback")
            render_rgb = np.asarray(record["render_rgb"], dtype=np.uint8)
            render_alpha = np.asarray(record["render_alpha"], dtype=np.uint8)
            context_rgb = None if not candidates else np.asarray(candidates[0]["context_rgb"], dtype=np.uint8)
            context_validity = np.zeros(render_alpha.shape, dtype=np.uint8)
            if mode in {"nearest_pose", "small_warp"} and context_rgb is not None:
                context_rgb = cv2.resize(context_rgb, (render_rgb.shape[1], render_rgb.shape[0]), interpolation=cv2.INTER_AREA)
                context_validity[:, :] = 255
                composite = ((render_rgb.astype(np.float32) * 0.72) + (context_rgb.astype(np.float32) * 0.28)).clip(0, 255).astype(np.uint8)
                blend = np.full(render_alpha.shape, 180, dtype=np.uint8)
            elif mode == "face_only_fallback":
                composite = render_rgb
                blend = render_alpha
            else:
                composite = render_rgb
                blend = np.zeros(render_alpha.shape, dtype=np.uint8)
            frames.append(
                ContextCompositeFrame(
                    render_id=str(record["render_id"]),
                    emotion=str(record["emotion"]),
                    view=str(record["view"]),
                    mode=mode,
                    composite_rgb=composite,
                    composite_alpha=render_alpha if mode != "transparent_fallback" else np.zeros(render_alpha.shape, dtype=np.uint8),
                    blend_mask=blend,
                    context_validity=context_validity,
                    warp_parameters={"mode": mode, "scale": 1.0, "translation_xy": [0.0, 0.0]},
                    boundary_quality=self.quality_score,
                    color_match_score=self.quality_score,
                )
            )
        return ContextCompositeResult(frames=tuple(frames), adapter_manifest_hash=self.adapter_manifest_hash)

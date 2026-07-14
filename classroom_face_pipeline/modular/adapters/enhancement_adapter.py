from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class TemporalEnhancementBatchResult:
    enhanced_frames: tuple[np.ndarray | None, ...]
    frame_available: np.ndarray
    confidence: np.ndarray
    adapter_name: str
    adapter_version: str
    model_manifest_hash: str
    device: str
    precision: str


class TemporalEnhancementAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    model_manifest_hash: str

    def enhance_sequence(self, frames: Sequence[object], *, sequence_manifest: object, device_context) -> TemporalEnhancementBatchResult:
        ...


class DeterministicTemporalEnhancementAdapter:
    adapter_name = "deterministic_temporal_enhancement_adapter"
    adapter_version = "1.0.0"
    fixture_only = False
    model_manifest_hash = "sha256:" + "7" * 64

    def __init__(self, *, unavailable_indices: tuple[int, ...] = (), drift_pixels: float = 0.0) -> None:
        self.unavailable_indices = set(unavailable_indices)
        self.drift_pixels = drift_pixels

    def enhance_sequence(self, frames: Sequence[object], *, sequence_manifest: object, device_context) -> TemporalEnhancementBatchResult:
        enhanced: list[np.ndarray | None] = []
        available = np.ones((len(frames),), dtype=np.bool_)
        confidence = np.full((len(frames),), 0.90, dtype=np.float32)
        for idx, frame in enumerate(frames):
            if idx in self.unavailable_indices:
                enhanced.append(None)
                available[idx] = False
                confidence[idx] = 0.0
                continue
            out = cv2.GaussianBlur(frame, (3, 3), 0)
            enhanced.append(out)
        return TemporalEnhancementBatchResult(
            enhanced_frames=tuple(enhanced),
            frame_available=available,
            confidence=confidence,
            adapter_name=self.adapter_name,
            adapter_version=self.adapter_version,
            model_manifest_hash=self.model_manifest_hash,
            device=device_context.device,
            precision=device_context.precision,
        )


def validate_enhancement_batch(result: TemporalEnhancementBatchResult, *, adapter: TemporalEnhancementAdapter, frame_count: int, frame_shape: tuple[int, int, int]) -> None:
    if result.model_manifest_hash != adapter.model_manifest_hash:
        raise ValueError("MODEL_ENHANCEMENT_MANIFEST_HASH_MISMATCH")
    if len(result.enhanced_frames) != frame_count or result.frame_available.shape != (frame_count,) or result.confidence.shape != (frame_count,):
        raise ValueError("CONTRACT_ENHANCED_SEQUENCE_LENGTH_MISMATCH")
    if np.any(result.confidence < 0.0) or np.any(result.confidence > 1.0):
        raise ValueError("MODEL_ENHANCEMENT_OUTPUT_INVALID")
    for idx, frame in enumerate(result.enhanced_frames):
        if not bool(result.frame_available[idx]):
            if frame is not None:
                raise ValueError("MODEL_ENHANCEMENT_OUTPUT_INVALID")
            continue
        if frame is None or frame.shape != frame_shape or not np.all(np.isfinite(frame)):
            raise ValueError("CONTRACT_ENHANCED_FRAME_SHAPE_INVALID")


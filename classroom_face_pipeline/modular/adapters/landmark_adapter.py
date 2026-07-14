from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class LandmarkBatchResult:
    points: np.ndarray
    confidences: np.ndarray
    model_manifest_hash: str
    adapter_name: str
    adapter_version: str


class OriginalLandmarkAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    landmark_schema: str
    landmark_count: int
    model_manifest_hash: str

    def estimate_batch(self, face_crops: Sequence[object], *, device_context) -> LandmarkBatchResult:
        ...


class DeterministicOriginalLandmarkAdapter:
    adapter_name = "deterministic_original_landmark_adapter"
    adapter_version = "1.0.0"
    fixture_only = False
    landmark_schema = "face_landmarks_5_v1"
    landmark_count = 5
    model_manifest_hash = "sha256:" + "6" * 64

    def __init__(self, *, fail_indices: tuple[int, ...] = ()) -> None:
        self.fail_indices = set(fail_indices)

    def estimate_batch(self, face_crops: Sequence[object], *, device_context) -> LandmarkBatchResult:
        points = np.zeros((len(face_crops), self.landmark_count, 2), dtype=np.float32)
        confidences = np.zeros((len(face_crops), self.landmark_count), dtype=np.float32)
        for idx, crop in enumerate(face_crops):
            h, w = crop.shape[:2]
            template = np.asarray(
                [
                    [0.32 * w, 0.38 * h],
                    [0.68 * w, 0.38 * h],
                    [0.50 * w, 0.52 * h],
                    [0.38 * w, 0.70 * h],
                    [0.62 * w, 0.70 * h],
                ],
                dtype=np.float32,
            )
            points[idx] = template
            confidences[idx] = 0.0 if idx in self.fail_indices else 0.90
        return LandmarkBatchResult(
            points=points,
            confidences=confidences,
            model_manifest_hash=self.model_manifest_hash,
            adapter_name=self.adapter_name,
            adapter_version=self.adapter_version,
        )


def validate_landmark_batch(result: LandmarkBatchResult, *, adapter: OriginalLandmarkAdapter, frame_count: int) -> None:
    if result.model_manifest_hash != adapter.model_manifest_hash:
        raise ValueError("MODEL_LANDMARK_MANIFEST_HASH_MISMATCH")
    if result.points.shape != (frame_count, adapter.landmark_count, 2):
        raise ValueError("CONTRACT_LANDMARK_TENSOR_SHAPE_INVALID")
    if result.confidences.shape != (frame_count, adapter.landmark_count):
        raise ValueError("CONTRACT_LANDMARK_TENSOR_SHAPE_INVALID")
    if not np.all(np.isfinite(result.points)) or not np.all(np.isfinite(result.confidences)):
        raise ValueError("MODEL_LANDMARK_OUTPUT_INVALID")
    if np.any(result.confidences < 0.0) or np.any(result.confidences > 1.0):
        raise ValueError("MODEL_LANDMARK_OUTPUT_INVALID")


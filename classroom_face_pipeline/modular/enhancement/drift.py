from __future__ import annotations

import numpy as np

from classroom_face_pipeline.modular.evidence.regions import REGION_INDICES_5
from classroom_face_pipeline.modular.enhancement.policies import TemporalEnhancementPolicy


def landmark_drift(original: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    if original.shape != enhanced.shape:
        raise ValueError("CONTRACT_ENHANCED_SEQUENCE_LENGTH_MISMATCH")
    diag = max(1.0, float(np.linalg.norm([224.0, 224.0])))
    return np.linalg.norm(enhanced - original, axis=2).astype(np.float32) / diag


def assess_regions(
    drift: np.ndarray,
    confidence: np.ndarray,
    frame_available: np.ndarray,
    policy: TemporalEnhancementPolicy,
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray, np.ndarray]:
    region_names = tuple(REGION_INDICES_5)
    allowed = np.zeros((drift.shape[0], len(region_names)), dtype=np.bool_)
    restricted = np.zeros_like(allowed)
    rejected = np.zeros_like(allowed)
    rows: list[dict[str, object]] = []
    for seq in range(drift.shape[0]):
        for region_idx, region in enumerate(region_names):
            indices = REGION_INDICES_5[region]
            support = len(indices)
            region_drift = float(np.mean(drift[seq, list(indices)])) if support else None
            conf = float(np.mean(confidence[seq, list(indices)])) if support else 0.0
            visibility = max(0.0, 1.0 - (region_drift or 1.0))
            if not bool(frame_available[seq]):
                status = "unavailable"
                reasons = ("MODEL_ENHANCEMENT_OUTPUT_INVALID",)
            elif conf < policy.minimum_frame_confidence:
                status = "restricted"
                reasons = ("QUALITY_ENHANCEMENT_SUPPORT_INSUFFICIENT",)
            elif region_drift is not None and region_drift > policy.maximum_region_landmark_drift:
                status = "rejected"
                reasons = ("QUALITY_ENHANCED_LANDMARK_DRIFT_HIGH",)
            else:
                status = "accepted"
                reasons = ()
            allowed[seq, region_idx] = status == "accepted"
            restricted[seq, region_idx] = status == "restricted"
            rejected[seq, region_idx] = status == "rejected"
            rows.append(
                {
                    "sequence_index": seq,
                    "region_name": region,
                    "support_count": support,
                    "landmark_drift": None if region_drift is None else round(region_drift, 6),
                    "temporal_drift": 0.0,
                    "appearance_drift": None,
                    "visibility_consistency": round(visibility, 6),
                    "combined_drift_score": None if region_drift is None else round(region_drift, 6),
                    "confidence": round(conf, 6),
                    "status": status,
                    "reason_codes": reasons,
                    "effective_source": "enhanced" if status == "accepted" else ("original" if status in {"restricted", "rejected"} else "unavailable"),
                }
            )
    return rows, allowed, restricted, rejected


def temporal_flicker(enhanced: np.ndarray) -> np.ndarray:
    if enhanced.shape[0] <= 1:
        return np.zeros((0,), dtype=np.float32)
    return np.mean(np.abs(np.diff(enhanced.astype(np.float32), axis=0)), axis=(1, 2, 3)).astype(np.float32) / 255.0


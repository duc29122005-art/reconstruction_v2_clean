from __future__ import annotations

import math

from classroom_face_pipeline.modular.tracking.association import DetectionObservation
from classroom_face_pipeline.modular.tracking.policies import TrackingPolicy


def aggregate_embedding(
    detections: tuple[DetectionObservation, ...],
    policy: TrackingPolicy,
) -> tuple[tuple[float, ...] | None, bool, dict[str, float | int | str]]:
    valid = [_normalize(item.embedding) for item in detections if item.embedding_valid and item.embedding]
    valid = [item for item in valid if item is not None]
    if not valid:
        return None, False, {
            "valid_embedding_count": 0,
            "total_observation_count": len(detections),
            "support_ratio": 0.0,
            "aggregation_method": "none",
            "dispersion": 1.0,
        }
    center = _normalize(tuple(sum(vector[i] for vector in valid) for i in range(len(valid[0]))))
    kept = [
        vector
        for vector in valid
        if center is not None and cosine_distance(vector, center) <= policy.embedding_outlier_distance
    ]
    if not kept:
        kept = valid[:1]
    mean = _normalize(tuple(sum(vector[i] for vector in kept) / len(kept) for i in range(len(kept[0]))))
    dispersion = (
        sum(cosine_distance(vector, mean) for vector in kept) / len(kept)
        if mean is not None
        else 1.0
    )
    return mean, mean is not None, {
        "valid_embedding_count": len(valid),
        "used_embedding_count": len(kept),
        "total_observation_count": len(detections),
        "support_ratio": len(valid) / max(1, len(detections)),
        "aggregation_method": "l2_normalized_trimmed_mean",
        "dispersion": round(float(dispersion), 6),
    }


def cosine_distance(a: tuple[float, ...], b: tuple[float, ...] | None) -> float:
    if b is None:
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    similarity = max(-1.0, min(1.0, dot))
    return (1.0 - similarity) / 2.0


def _normalize(vector: tuple[float, ...] | None) -> tuple[float, ...] | None:
    if vector is None:
        return None
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return None
    return tuple(value / norm for value in vector)

